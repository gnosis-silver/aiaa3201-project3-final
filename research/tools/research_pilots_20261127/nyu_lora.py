"""Train one sparse-label LoRA adapter per NYUv2 development fold and score held-out scenes."""

from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import warnings

import h5py
import numpy as np
import torch

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, array_digest, calibration
from nyu import CHECKPOINT, MANIFEST, REPOSITORY
from nyu_label_budget import CACHE, CACHE_RECEIPT, CURVE_SPEC
from depth_curve import fit_curve, fit_scale
from nyu_lora_adapter import install, load_base, predict, restore_adapter, save_adapter
from nyu_lora_scores import SPEC, STAGE, write_scores


OUT = ROOT / "outputs/part3/research-pilots-20261127"
OUTER_MODELS = OLD / "calibration-risk-003/outer_models.json"


def rgb(data, image_id):
    return data["images"][image_id].transpose(2, 1, 0)


def prior_output(bound, folder, name):
    receipt = document(folder / "run.json")
    key = (folder / name).relative_to(ROOT).as_posix()
    assert receipt["status"] == "completed" and bound[key] == receipt["output_sha256"][key]


def reconstruct_points(ids, predictions, truth, data, cache, count):
    """Recover the original sampled pixel locations and match the full ledger."""
    rng = np.random.default_rng(dev_core.SEED + 1)
    output = np.empty(predictions.shape, dtype=np.int32)
    for index, image_id in enumerate(ids):
        measured = data["depths"][image_id].T.astype(np.float32)[CI].ravel()
        old = np.load(cache[image_id], allow_pickle=False)[CI].ravel()
        valid = np.flatnonzero(dev_core.valid_gt(measured))
        pick = valid[rng.choice(len(valid), count, replace=len(valid) < count)]
        np.testing.assert_array_equal(measured[pick], truth[index])
        np.testing.assert_array_equal(old[pick], predictions[index])
        output[index] = pick
    return output


def base_digest(model, settings):
    excluded = {settings["layer"] + "." + k for k in ("down", "up")}
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        if key not in excluded:
            digest.update(key.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def train_loss(model, item, use_gradients):
    image, xy, measured = item
    predicted, _ = predict(model, image, gradients=use_gradients)
    chosen = predicted[CI].reshape(-1).index_select(0, xy).clamp(.001, 10.)
    return ((chosen - measured).abs() / measured).mean()


def train_fold(model, adapter, data, fold, trial, cfg, folder, baseline):
    seed = cfg["train_seed"] + fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    adapter.reset(seed)
    params = (adapter.down, adapter.up)
    for p in params:
        p.grad = None
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["initial_gradient_scale"], growth_interval=10000)
    width = cfg["images_per_update"]
    assert len(data) % width == 0 and model.training is False
    image, _, _ = data[0]
    start, camera = predict(model, image)
    training_view, camera_train = predict(model, image, gradients=True)
    torch.testing.assert_close(training_view, start, rtol=0, atol=0)
    torch.testing.assert_close(camera_train, camera, rtol=0, atol=0)
    np.testing.assert_allclose(start.detach().cpu().numpy(), baseline, rtol=0, atol=cfg["baseline_prediction_tolerance_m"])
    del training_view
    initial = float(np.mean([train_loss(model, item, False).item() for item in data]))
    updates, log = 0, []
    torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(data)).reshape(-1, width)
        losses, norms = [], []
        for indices in order:
            optimizer.zero_grad(set_to_none=True)
            for index in indices:
                loss = train_loss(model, data[index], True)
                value = loss.detach().item()
                assert np.isfinite(value)
                losses.append(value)
                scaler.scale(loss / width).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            norms.append(norm.item())
            updates += 1
        log.append(dict(fold=fold, trial=trial, epoch=epoch + 1, updates=updates,
                        mean_batch_absrel=float(np.mean(losses)), max_gradient_norm=max(norms),
                        gradient_scale=scaler.get_scale(), image_order_sha256=array_digest(order)))
        if epoch in (0, cfg["epochs"] - 1):
            print(f"fold {fold} {trial} epoch {epoch+1}: mean batch AbsRel {np.mean(losses):.6f}", flush=True)
    final = float(np.mean([train_loss(model, item, False).item() for item in data]))
    assert all(torch.isfinite(p).all() and p.detach().abs().any() for p in params)
    peak = int(torch.cuda.max_memory_allocated())
    suffix = f"fold-{fold}" if trial == "main" else f"fold-{fold}-repeat"
    path = folder / f"adapter-{suffix}.safetensors"
    save_adapter(path, adapter)
    optimizer.zero_grad(set_to_none=True)
    # Reopen the exported weights before evaluating.
    adapter.reset(seed)
    restore_adapter(path, adapter)
    replay = float(np.mean([train_loss(model, item, False).item() for item in data]))
    np.testing.assert_allclose(replay, final, rtol=0, atol=1e-12)
    return log, dict(fold=fold, trial=trial, updates=updates, images=len(data),
                     train_absrel_before=initial, train_absrel_after=final, loaded_train_absrel=replay,
                     peak_bytes=peak, seconds=perf_counter() - began, file=path.name)


def fit_output(raw, goal, curve_spec, prior):
    fitted_curve, information = fit_curve(raw.astype(float), goal.astype(float), **curve_spec)
    assert information["success"] and information["feasible"], information
    scale = fit_scale(raw.astype(float), goal.astype(float))
    difference = max(abs(scale - prior["scale"]), np.max(np.abs(np.asarray(fitted_curve["values"]) - prior["curve"])))
    assert difference <= 1e-8, difference
    return dict(scale=dict(kind="scale", scale=scale), curve=fitted_curve,
                prior_fit_max_diff=float(difference), training_points=int(raw.size))


def evaluate_fold(model, adapter, data, indexes, ids, samples, old, reference, cfg, fold):
    values = defaultdict(list)
    exact_raw = 0
    maximum_delta = 0.
    for index in indexes:
        image_id = int(ids[index])
        image = rgb(data, image_id)
        cache = np.load(old[image_id], allow_pickle=False)
        # Same forward with and without the adapter, including camera estimate.
        adapter.enabled = False
        raw, camera = predict(model, image)
        adapter.enabled = True
        learned, updated_camera = predict(model, image)
        torch.testing.assert_close(updated_camera, camera, rtol=0, atol=0)
        raw_array = raw.cpu().numpy()
        learned_array = learned.cpu().numpy()
        assert np.isfinite(learned_array).all() and (learned_array > 0).all()
        delta = float(np.max(np.abs(raw_array - cache)))
        maximum_delta = max(maximum_delta, delta)
        exact_raw += int(delta == 0.)
        assert delta <= cfg["baseline_prediction_tolerance_m"], (image_id, delta)
        strict = calibration.apply(cache, reference, image if reference.get("requires_rgb") else None)
        for key, array in (("strict003", strict), ("lora", learned_array)):
            values[key].append(array[CI].ravel()[samples[index]])
    return {k: np.stack(v) for k, v in values.items()}, dict(fold=fold, images=len(indexes), raw_exact=exact_raw,
                      cameras_exact=len(indexes), maximum_raw_prediction_delta_m=maximum_delta)


def repeat_fold(model, adapter, data, indexes, ids, samples, labels, first, cfg, fold, folder):
    repeated = []
    for index in indexes:
        adapted, _ = predict(model, rgb(data, ids[index]))
        repeated.append(adapted.cpu().numpy()[CI].ravel()[samples[index]])
    repeated = np.stack(repeated)
    original = first.astype(np.float64)
    before = np.abs(np.clip(original,.001,10.) / labels - 1).mean(axis=1)
    after = np.abs(np.clip(repeated.astype(float),.001,10.) / labels - 1).mean(axis=1)
    score_gap = float(np.abs(after-before).max())
    assert score_gap <= cfg["repeat_score_tolerance_absrel"], score_gap
    return repeated, dict(fold=fold, compared_images=len(indexes),
                         max_sample_prediction_delta_m=float(np.abs(repeated-first).max()),
                         max_image_absrel_delta=score_gap, exact_sample_predictions=int(np.sum(np.all(repeated == first,axis=1))),
                         adapter_files_identical=(folder / f"adapter-fold-{fold}.safetensors").read_bytes() ==
                                                 (folder / f"adapter-fold-{fold}-repeat.safetensors").read_bytes())


def main():
    cfg = document(SPEC)[STAGE]
    labels = OUT / f"nyu-label-budget-{cfg['label_attempt']:03d}"
    selection_path, fits_path = (labels / k for k in ("selections.json", "fits.json"))
    development = document(OLD_INPUTS)
    ids = np.array(development["development_ids"], dtype=np.int32)
    assert len(ids) == len(set(ids)) == 795
    dev_core.legacy.assert_development(ids)
    cache = {i: DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in ids}
    splits = dev_core.legacy.SPLITS
    model_manifest = document(MANIFEST)
    checkpoints = [CHECKPOINT / k for k in ("model.safetensors", "config.json")]
    frozen = document(FORMAL / "FROZEN_PLAN.json")
    prior_sources = [CACHE, CACHE_RECEIPT, OUTER_MODELS, OLD_INPUTS, CURVE_SPEC, selection_path, fits_path, labels / "run.json",
                     MANIFEST, DATA, splits, *checkpoints, *cache.values()]
    code = [Path(sys.modules[module].__file__) for module in ("protocol", "depth_curve", "calibration_models",
                                                            "nyu_lora_adapter", "nyu_lora_scores")]
    upstream = ["models/unidepthv2/unidepthv2.py", "models/unidepthv2/decoder.py"]
    code.extend(REPOSITORY / "unidepth" / p for p in upstream)
    with run(STAGE, Path(__file__), prior_sources, code, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")["input_sha256"]
        def bound(path):
            return receipt[path.relative_to(ROOT).as_posix()]
        assert bound(DATA) == development["data_sha256"] and bound(splits) == development["split_sha256"]
        assert all(bound(path) == development["prediction_sha256"][str(i)] for i, path in cache.items())
        assert bound(CACHE) == document(CACHE_RECEIPT)["source_samples_sha256"]
        assert frozen["primary_method"] == "strict003"
        assert all(bound(path) == frozen["inputs"][k]["sha256"] for path,k in zip(checkpoints,("checkpoint","checkpoint_config"),strict=True))
        assert model_manifest["checkpoint_sha256"] == frozen["inputs"]["checkpoint"]["sha256"]
        for name in ("selections.json", "fits.json"):
            prior_output(receipt, labels, name)
        with np.load(CACHE, allow_pickle=False) as a:
            raw, target, fold_data = (a[k] for k in ("p", "g", "fold"))
            np.testing.assert_array_equal(a["ids"], ids)
        folds = np.asarray([development["fold_by_id"][str(i)] for i in ids])
        groups = np.asarray([development["group_by_id"][str(i)] for i in ids])
        np.testing.assert_array_equal(folds, fold_data)
        assert raw.shape == target.shape == (len(ids), cfg["scoring_points_per_image"])
        assert len(set(groups)) == 249 and set(folds) == set(range(5))
        folds_by_group = {scene: set(folds[groups == scene]) for scene in set(groups)}
        assert all(len(values) == 1 for values in folds_by_group.values())
        curriculum = {r["fold"]: r["one_per_scene"] for r in document(selection_path)
                      if r["draw"] == cfg["label_draw"] and r["budget"] == cfg["training_images_per_fold"]}
        archive = {r["fold"]: r for r in document(fits_path) if r["draw"] == cfg["label_draw"]
                   and r["budget"] == cfg["training_images_per_fold"] and r["allocation"] == "one_per_scene"}
        assert curriculum.keys() == archive.keys() == set(range(5))
        pos = {i: j for j, i in enumerate(ids)}
        references = document(OUTER_MODELS)
        curve_spec = document(CURVE_SPEC)["camera-overlap"]["curve"]
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        warnings.filterwarnings("once", message=".*resolution_level.*using default bounds.*")
        model = load_base(REPOSITORY, CHECKPOINT, model_manifest["repository_commit"], model_manifest["checkpoint_sha256"])
        adapter = install(model, cfg)
        base_before = base_digest(model, cfg)
        train_labels, trace, fitted, training_results, identity, plan = defaultdict(list), [], {}, [], [], []
        with h5py.File(DATA, "r") as data:
            coordinates = reconstruct_points(ids, raw, target, data, cache, cfg["scoring_points_per_image"])
            print(f"Recovered and matched the existing scoring coordinates on {len(coordinates)} development images.", flush=True)
            for fold in range(5):
                training = [pos[i] for i in curriculum[fold]]
                held = np.flatnonzero(folds == fold)
                assert len(held) == 159 and len(training) == len(set(groups[training])) == cfg["training_images_per_fold"]
                assert set(groups[training]).isdisjoint(groups[held]) and np.all(folds[training] != fold)
                px = cfg["training_points_per_image"]
                u, v, xy = (a[training,:px] for a in (raw, target, coordinates))
                train = [(rgb(data, ids[j]), torch.from_numpy(coords.astype("int64")).cuda(),
                          torch.from_numpy(goals.astype("float32")).cuda())
                         for j, coords, goals in zip(training, xy, v, strict=True)]
                labels_info = dict(ids=ids[training], flat_indices=xy, raw=u.astype(np.float32), truth=v.astype(np.float32))
                for key,value in labels_info.items():
                    train_labels[key].append(value)
                plan.append(dict(fold=fold, train_ids=ids[training], train_scenes=groups[training].tolist(), held_ids=ids[held],
                                 held_scenes=groups[held].tolist(), near_labels=int((v < 2).sum()),
                                 medium_labels=int(((v >= 2) & (v < 4)).sum()),
                                 four_to_six_labels=int(((v >= 4) & (v < 6)).sum()), six_plus_labels=int((v >= 6).sum())))
                fitted[str(fold)] = fit_output(u, v, curve_spec, archive[fold])
                baseline = np.load(cache[ids[training[0]]], allow_pickle=False)
                logs, stat = train_fold(model, adapter, train, fold, "main", cfg, folder, baseline)
                trace.extend(logs)
                training_results.append(stat)
                arrays, checked = evaluate_fold(model, adapter, data, held, ids, coordinates, cache,
                                               references[str(fold)]["risk_strict"], cfg, fold)
                identity.append(checked)
                if fold == cfg["repeat_fold"]:
                    logs, stat = train_fold(model, adapter, train, fold, "repeat", cfg, folder, baseline)
                    trace.extend(logs)
                    training_results.append(stat)
                    arrays["lora_repeat"], repeated = repeat_fold(model, adapter, data, held, ids, coordinates,
                                                                   target[held], arrays["lora"], cfg, fold, folder)
                np.savez_compressed(folder / f"evaluation-fold-{fold}.npz", ids=ids[held], raw=raw[held].astype(np.float32),
                                    truth=target[held].astype(np.float32), **arrays)
                print(f"Fold {fold}: {len(held)} held-out images and unchanged automatic intrinsics.", flush=True)
            del train
        assert base_before == base_digest(model, cfg)
        np.savez_compressed(folder / "training-labels.npz", **{k: np.stack(v) for k, v in train_labels.items()})
        dev_core.dump(folder / "label-plan.json", plan)
        dev_core.dump(folder / "output-fits.json", fitted)
        dev_core.csvout(folder / "training-epochs.csv", trace)
        dev_core.dump(folder / "training-evidence.json", dict(trainable_parameters=sum(p.numel() for p in (adapter.down,adapter.up)),
                      layer=cfg["layer"], rank=cfg["rank"], base_digest=base_before, model_commit=model_manifest["repository_commit"],
                      checkpoint_sha256=bound(checkpoints[0]), torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                      camera_identity=identity, training=training_results, repetition=repeated,
                      scoring_coordinates_checked=len(coordinates), frozen_weights_unchanged=True))
        write_scores(folder, folder, cfg)


if __name__ == "__main__":
    main()
