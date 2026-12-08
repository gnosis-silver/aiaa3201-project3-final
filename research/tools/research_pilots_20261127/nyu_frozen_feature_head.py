"""Compare a frozen spatial-feature correction head with a matched-label low-dimensional head."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD_INPUTS, array_digest
from depth_curve import sample_apply
from nyu import CHECKPOINT, MANIFEST, REPOSITORY
from nyu_label_budget import CACHE, CACHE_RECEIPT, CURVE_SPEC
from nyu_lora import OUT as LORA_OUT, reconstruct_points, rgb
from nyu_lora_adapter import load_base, predict


STAGE = "nyu-frozen-feature-head"
SPEC = Path(__file__).with_name("nyu_frozen_feature_head_spec.json")
LABEL_RUN = ROOT / "outputs/part3/research-pilots-20261127/nyu-label-budget-001"
LORA_RUN = LORA_OUT / "nyu-lora-001"
MODEL_LAYERS = ("pixel_encoder.blocks.8", "pixel_encoder.blocks.11")
METHODS = ("raw", "few_scale", "few_curve", "strict003", "lora", "frozen_feature_head", "rgb_depth_head")


class CorrectionHead(nn.Module):
    def __init__(self, input_size, hidden_width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_size, hidden_width), nn.GELU(), nn.Linear(hidden_width, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def flat_coordinates(flat_indices, image_shape):
    crop_height, crop_width = image_shape
    crop_y, crop_x = CI[0].start, CI[1].start
    local_y = flat_indices // crop_width
    local_x = flat_indices % crop_width
    return local_y + crop_y, local_x + crop_x


def sample_encoder_features(maps, flat_indices, image_shape):
    y, x = flat_coordinates(np.asarray(flat_indices, dtype=np.int64), image_shape)
    height, width = 480, 640
    grid = np.stack((2 * (x + .5) / width - 1, 2 * (y + .5) / height - 1), axis=-1)
    grid_tensor = torch.from_numpy(grid.astype(np.float32)).cuda()[None, :, None, :]
    sampled = []
    for feature_map in maps:
        values = F.grid_sample(feature_map.permute(0, 3, 1, 2).float(), grid_tensor,
                               mode="bilinear", padding_mode="border", align_corners=False)
        sampled.append(values[0, :, :, 0].T.contiguous())
    return torch.cat(sampled, dim=1).cpu().numpy().astype(np.float16)


def low_dimensional_features(image, raw_depth, flat_indices, image_shape):
    y, x = flat_coordinates(np.asarray(flat_indices, dtype=np.int64), image_shape)
    height, width = raw_depth.shape
    padded = np.pad(raw_depth, 1, mode="edge")
    neighborhood = [padded[y + dy + 1, x + dx + 1] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    colors = image[y, x].astype(np.float32) / 255.
    coordinates = np.column_stack((2 * x / (width - 1) - 1, 2 * y / (height - 1) - 1)).astype(np.float32)
    depths = np.column_stack(neighborhood).astype(np.float32) / 10.
    result = np.column_stack((colors, coordinates, depths)).astype(np.float32)
    assert result.shape == (len(flat_indices), 14) and np.isfinite(result).all()
    return result


def capture_encoder(model, image):
    captured = []

    def collect(_module, _inputs, output):
        features = output[0]
        captured[:] = [features[index].detach() for index in document(SPEC)[STAGE]["encoder_blocks"]]

    hook = model.pixel_encoder.register_forward_hook(collect)
    try:
        prediction, _ = predict(model, image)
    finally:
        hook.remove()
    assert len(captured) == 2 and all(tensor.ndim == 4 and tensor.shape[-1] == 384 for tensor in captured)
    return prediction.cpu().numpy(), captured


def normalize_fit(values):
    flat = values.reshape(-1, values.shape[-1]).astype(np.float32)
    mean = flat.mean(axis=0)
    scale = np.maximum(flat.std(axis=0), 1e-5)
    return mean, scale


def standardize(values, mean, scale):
    return ((values.astype(np.float32) - mean) / scale).astype(np.float32)


def train_head(values, raw, truth, fold, kind, cfg):
    torch.manual_seed(cfg["train_seed"] + fold * 10 + (kind == "rgb_depth"))
    torch.cuda.manual_seed_all(cfg["train_seed"] + fold * 10 + (kind == "rgb_depth"))
    mean, scale = normalize_fit(values)
    inputs = standardize(values, mean, scale)
    model = CorrectionHead(values.shape[-1], cfg["hidden_width"]).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.)
    rng = np.random.default_rng(cfg["train_seed"] + fold * 10 + (kind == "rgb_depth"))
    width = cfg["images_per_update"]
    logs = []
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(values)).reshape(-1, width)
        epoch_losses, gradient_norms = [], []
        for indices in order:
            optimizer.zero_grad(set_to_none=True)
            per_image = []
            for index in indices:
                x = torch.from_numpy(inputs[index]).cuda()
                base = torch.from_numpy(raw[index]).cuda()
                target = torch.from_numpy(truth[index]).cuda()
                delta = model(x).clamp(-.7, .7)
                prediction = (base * torch.exp(delta)).clamp(.001, 10.)
                per_image.append(torch.mean(torch.abs(prediction / target - 1.)))
            loss = torch.stack(per_image).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in fold {fold}, {kind}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            gradient_norms.append(float(norm))
        logs.append(dict(fold=fold, method=kind, epoch=epoch + 1, mean_batch_absrel=float(np.mean(epoch_losses)),
                         max_gradient_norm=max(gradient_norms)))
    model.eval()
    return model, mean, scale, logs


def predict_head(model, values, raw, mean, scale):
    x = torch.from_numpy(standardize(values, mean, scale)).cuda()
    base = torch.from_numpy(raw.astype(np.float32)).cuda()
    with torch.inference_mode():
        prediction = (base * torch.exp(model(x).clamp(-.7, .7))).clamp(.001, 10.)
    result = prediction.cpu().numpy().astype(np.float32)
    assert np.isfinite(result).all() and (result > 0).all()
    return result


def score_rows(plan, output_fits, evaluations, cfg):
    rows = []
    for fold_data in plan:
        fold = fold_data["fold"]
        packet = evaluations[fold]
        ids, truth = packet["ids"], packet["truth"].astype(np.float64)
        for index, image_id in enumerate(ids):
            scene = fold_data["held_scenes"][index]
            base = packet["raw"][index].astype(np.float64)
            fitted = output_fits[str(fold)]
            predictions = {
                "raw": base,
                "few_scale": sample_apply(base[None, :], fitted["scale"])[0],
                "few_curve": sample_apply(base[None, :], fitted["curve"])[0],
                "strict003": packet["strict003"][index],
                "lora": packet["lora"][index],
                "frozen_feature_head": packet["frozen_feature_head"][index],
                "rgb_depth_head": packet["rgb_depth_head"][index],
            }
            for method, values in predictions.items():
                z = np.clip(np.asarray(values, dtype=np.float64), .001, 10.)
                for band, mask in (("all", np.ones(len(truth[index]), bool)),
                                   ("under_2", truth[index] < 2),
                                   ("2_to_4", (truth[index] >= 2) & (truth[index] < 4)),
                                   ("4_to_6", (truth[index] >= 4) & (truth[index] < 6)),
                                   ("6_plus", truth[index] >= 6)):
                    if not mask.any():
                        continue
                    ratio = z[mask] / truth[index, mask]
                    rows.append(dict(fold=fold, id=int(image_id), scene=scene, method=method, band=band,
                                     pixels=int(mask.sum()), absrel=float(np.mean(np.abs(ratio - 1))),
                                     signed=float(np.mean(ratio - 1)), rmse=float(np.sqrt(np.mean((z[mask] - truth[index, mask]) ** 2))),
                                     delta1=float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25))))
    return rows


def summarize(rows, cfg):
    scene_rows = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scene"], row["band"], row["method"]].append(row)
    for (scene, band, method), members in sorted(grouped.items()):
        scene_rows.append(dict(scene=scene, band=band, method=method, images=len(members),
                               **{metric: float(np.mean([r[metric] for r in members]))
                                  for metric in ("absrel", "signed", "rmse", "delta1")}))
    baseline = {(r["scene"], r["band"]): r["absrel"] for r in scene_rows if r["method"] == "raw"}
    summaries, paired = [], []
    for band in ("all", "under_2", "2_to_4", "4_to_6", "6_plus"):
        for method in METHODS:
            members = [r for r in scene_rows if r["band"] == band and r["method"] == method]
            item = dict(method=method, band=band, scenes=len(members), images=sum(r["images"] for r in members),
                        **{metric: float(np.mean([r[metric] for r in members]))
                           for metric in ("absrel", "signed", "rmse", "delta1")})
            if band == "all":
                image_lookup = {(r["id"], r["method"]): r["absrel"] for r in rows if r["band"] == "all"}
                changes = np.array([image_lookup[image_id, method] - image_lookup[image_id, "raw"]
                                    for image_id in {r["id"] for r in rows if r["band"] == "all"}])
                item.update(better_images=int((changes < 0).sum()), worse_images=int((changes > 0).sum()),
                            large_regression_images=int((changes > cfg["major_regression_absrel"]).sum()))
            summaries.append(item)
        if band != "all":
            continue
        scene_names = sorted(scene for scene, item_band in baseline if item_band == band)
        for method in METHODS[1:]:
            deltas = np.array([next(r["absrel"] for r in scene_rows
                                    if (r["scene"], r["band"], r["method"]) == (scene, band, method)) - baseline[scene, band]
                               for scene in scene_names])
            rng = np.random.default_rng(cfg["bootstrap_seed"] + METHODS.index(method))
            draw = rng.integers(0, len(deltas), (cfg["bootstrap_repetitions"], len(deltas)))
            low, high = np.quantile(deltas[draw].mean(axis=1), (.025, .975))
            paired.append(dict(baseline="raw", method=method, scenes=len(deltas), mean_change=float(deltas.mean()),
                               ci95_low=float(low), ci95_high=float(high), better_scenes=int((deltas < 0).sum()),
                               worse_scenes=int((deltas > 0).sum())))
    return scene_rows, summaries, paired


def main():
    cfg = document(SPEC)[STAGE]
    development = document(OLD_INPUTS)
    ids = np.asarray(development["development_ids"], dtype=np.int32)
    assert len(ids) == len(set(ids)) == 795
    dev_core.legacy.assert_development(ids)
    cache = {int(image_id): DEVELOPMENT / "raw_predictions" / f"{int(image_id):04d}.npy" for image_id in ids}
    labels_path = LORA_RUN / "training-labels.npz"
    prior_files = [LABEL_RUN / name for name in ("selections.json", "fits.json", "run.json")]
    prior_files += [LORA_RUN / name for name in ("run.json", "label-plan.json", "output-fits.json", "training-labels.npz")]
    prior_files += [LORA_RUN / f"evaluation-fold-{fold}.npz" for fold in range(5)]
    checkpoints = [CHECKPOINT / name for name in ("model.safetensors", "config.json")]
    source_files = [Path(__file__), Path(__file__).with_name("pilot_io.py"), SPEC,
                    Path(predict.__code__.co_filename), Path(reconstruct_points.__code__.co_filename),
                    REPOSITORY / "unidepth/models/unidepthv2/unidepthv2.py",
                    REPOSITORY / "unidepth/models/unidepthv2/decoder.py"]
    inputs = [DATA, CACHE, CACHE_RECEIPT, OLD_INPUTS, CURVE_SPEC, MANIFEST, *checkpoints,
              LABEL_RUN / "run.json", labels_path, *prior_files, *cache.values()]

    with run(STAGE, Path(__file__), inputs, source_files, SPEC) as (out, cfg):
        assert torch.cuda.is_available()
        receipt = document(out / "run.json")["input_sha256"]
        bound = lambda path: receipt[path.relative_to(ROOT).as_posix()]
        assert bound(CACHE) == document(CACHE_RECEIPT)["source_samples_sha256"]
        assert bound(CHECKPOINT / "model.safetensors") == document(MANIFEST)["checkpoint_sha256"]
        label_plan = document(LORA_RUN / "label-plan.json")
        with np.load(labels_path, allow_pickle=False) as packet:
            train_ids, train_indices, train_raw, train_truth = (packet[name] for name in
                                                                 ("ids", "flat_indices", "raw", "truth"))
        assert train_ids.shape == (5, 24) and train_indices.shape == train_raw.shape == train_truth.shape == (5, 24, 1024)
        assert len({scene for fold in label_plan for scene in fold["held_scenes"]}) == 249
        with np.load(CACHE, allow_pickle=False) as packet:
            score_raw, score_truth, cache_ids, cache_folds = (packet[name] for name in ("p", "g", "ids", "fold"))
        np.testing.assert_array_equal(cache_ids, ids)
        with h5py.File(DATA, "r") as data:
            coordinates = reconstruct_points(ids, score_raw, score_truth, data, cache,
                                             cfg["scoring_points_per_image"])
        # Re-open the dataset for model inference and keep every held-out sample on the fixed score mask.
        # Store each fold's held-out features separately. This keeps the run reproducible
        # without retaining a second copy of all 795 images after scoring.
        eval_features = {}
        eval_low = {}
        feature_paths = []
        for fold in range(5):
            count = int(np.sum(cache_folds == fold))
            feature_paths.extend((out / f"evaluation-features-fold-{fold}.npy",
                                  out / f"evaluation-low-dimensional-fold-{fold}.npy"))
            eval_features[fold] = np.lib.format.open_memmap(
                out / f"evaluation-features-fold-{fold}.npy", mode="w+", dtype=np.float16,
                shape=(count, cfg["scoring_points_per_image"], 768))
            eval_low[fold] = np.lib.format.open_memmap(
                out / f"evaluation-low-dimensional-fold-{fold}.npy", mode="w+", dtype=np.float32,
                shape=(count, cfg["scoring_points_per_image"], 14))
        train_features = np.lib.format.open_memmap(out / "training-features.npy", mode="w+", dtype=np.float16,
                                                    shape=(5, 24, cfg["training_points_per_image"], 768))
        train_low = np.lib.format.open_memmap(out / "training-low-dimensional.npy", mode="w+", dtype=np.float32,
                                               shape=(5, 24, cfg["training_points_per_image"], 14))
        feature_paths.extend((out / "training-features.npy", out / "training-low-dimensional.npy"))
        position = {int(image_id): index for index, image_id in enumerate(ids)}
        held_position = {(fold, int(image_id)): slot for fold in range(5)
                         for slot, image_id in enumerate(label_plan[fold]["held_ids"])}
        train_positions = defaultdict(list)
        for fold in range(5):
            for slot, image_id in enumerate(train_ids[fold]):
                train_positions[int(image_id)].append((fold, slot))
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = load_base(REPOSITORY, CHECKPOINT, document(MANIFEST)["repository_commit"],
                          document(MANIFEST)["checkpoint_sha256"])
        max_prediction_delta = 0.0
        with h5py.File(DATA, "r") as data:
            for index, image_id in enumerate(ids):
                image_id = int(image_id)
                image = rgb(data, image_id)
                prediction, maps = capture_encoder(model, image)
                baseline = np.load(cache[image_id], allow_pickle=False)
                delta = float(np.max(np.abs(prediction - baseline)))
                max_prediction_delta = max(max_prediction_delta, delta)
                if delta > cfg["baseline_prediction_tolerance_m"]:
                    raise AssertionError(f"Replayed base prediction differs for image {image_id}: {delta}")
                feature = sample_encoder_features(maps, coordinates[index], baseline[CI].shape)
                fold = int(cache_folds[index])
                slot = held_position[(fold, image_id)]
                eval_features[fold][slot] = feature
                eval_low[fold][slot] = low_dimensional_features(image, baseline, coordinates[index], baseline[CI].shape)
                for fold, slot in train_positions[image_id]:
                    train_features[fold, slot] = sample_encoder_features(maps, train_indices[fold, slot], baseline[CI].shape)
                    train_low[fold, slot] = low_dimensional_features(image, baseline, train_indices[fold, slot], baseline[CI].shape)
                if index % 50 == 0 or index == len(ids) - 1:
                    print(f"Extracted frozen features for {index + 1}/{len(ids)} development images", flush=True)
        for array in (*eval_features.values(), *eval_low.values(), train_features, train_low):
            array.flush()
        del model
        torch.cuda.empty_cache()

        evaluations, training_log, training_plan = {}, [], []
        output_fits = document(LORA_RUN / "output-fits.json")
        for fold in range(5):
            previous = np.load(LORA_RUN / f"evaluation-fold-{fold}.npz", allow_pickle=False)
            assert len(previous["ids"]) == 159 and np.array_equal(previous["ids"], label_plan[fold]["held_ids"])
            train_raw_fold = train_raw[fold].astype(np.float32)
            train_truth_fold = train_truth[fold].astype(np.float32)
            feature_model, feature_mean, feature_scale, logs = train_head(train_features[fold], train_raw_fold,
                                                                           train_truth_fold, fold, "frozen_feature",
                                                                           cfg)
            training_log.extend(logs)
            low_model, low_mean, low_scale, logs = train_head(train_low[fold], train_raw_fold, train_truth_fold,
                                                               fold, "rgb_depth", cfg)
            training_log.extend(logs)
            held_positions = np.flatnonzero(cache_folds == fold)
            assert len(held_positions) == 159
            feature_predictions, low_predictions = [], []
            for slot, image_id in enumerate(previous["ids"]):
                index = position[int(image_id)]
                raw = previous["raw"][slot].astype(np.float32)
                feature_predictions.append(predict_head(feature_model, eval_features[fold][slot], raw, feature_mean, feature_scale))
                low_predictions.append(predict_head(low_model, eval_low[fold][slot], raw, low_mean, low_scale))
            feature_prediction = np.stack(feature_predictions)
            low_prediction = np.stack(low_predictions)
            evaluations[fold] = dict(ids=previous["ids"], truth=previous["truth"], raw=previous["raw"],
                                     strict003=previous["strict003"], lora=previous["lora"],
                                     frozen_feature_head=feature_prediction, rgb_depth_head=low_prediction)
            np.savez_compressed(out / f"evaluation-fold-{fold}.npz", **evaluations[fold])
            for name, net, mean, scale in (("feature", feature_model, feature_mean, feature_scale),
                                            ("rgb-depth", low_model, low_mean, low_scale)):
                save_file({key: value.detach().cpu().contiguous() for key, value in net.state_dict().items()},
                          str(out / f"{name}-head-fold-{fold}.safetensors"))
                np.savez_compressed(out / f"{name}-normalization-fold-{fold}.npz", mean=mean, scale=scale)
            training_plan.append(dict(fold=fold, train_ids=train_ids[fold].tolist(), held_ids=previous["ids"].tolist(),
                                      train_images=len(train_ids[fold]), labels_per_image=cfg["training_points_per_image"],
                                      train_labels=int(train_truth_fold.size), held_images=len(previous["ids"]),
                                      held_score_points=int(previous["truth"].size), feature_input=768, low_dim_input=14,
                                      feature_parameters=sum(p.numel() for p in feature_model.parameters()),
                                      low_dim_parameters=sum(p.numel() for p in low_model.parameters())))
            print(f"Trained both correction heads for fold {fold}; scored {len(previous['ids'])} held-out images", flush=True)
        for array in (*eval_features.values(), *eval_low.values(), train_features, train_low):
            array.flush()
        del eval_features, eval_low, train_features, train_low
        del feature_model, low_model
        # Keep the flushed memmaps as a replayable audit artifact. Windows may
        # retain a file handle until the interpreter exits.

        rows = score_rows(label_plan, output_fits, evaluations, cfg)
        scene_rows, summaries, paired = summarize(rows, cfg)
        dev_core.csvout(out / "per-image.csv", rows)
        dev_core.csvout(out / "by-scene.csv", scene_rows)
        dev_core.csvout(out / "training-epochs.csv", training_log)
        dev_core.dump(out / "fold-plan.json", training_plan)
        dev_core.dump(out / "training-evidence.json", dict(
            base_model_commit=document(MANIFEST)["repository_commit"],
            checkpoint_sha256=bound(CHECKPOINT / "model.safetensors"),
            encoder_blocks=list(cfg["encoder_blocks"]), frozen_encoder=True,
            fold_details=training_plan, low_dimensional_inputs=["RGB", "pixel coordinates", "3x3 raw-depth neighborhood"],
            point_map_alignment="Each feature map is sampled in normalized original-image coordinates. The encoder hook is read before the depth decoder.",
            prediction_identity_tolerance_m=cfg["baseline_prediction_tolerance_m"],
            max_prediction_delta_m=max_prediction_delta))
        dev_core.dump(out / "result.json", dict(
            holdout_images=sum(len(item["held_ids"]) for item in label_plan),
            holdout_scenes=len({scene for item in label_plan for scene in item["held_scenes"]}),
            train_label_images_per_fold=cfg["training_images_per_fold"],
            train_measurements_per_image=cfg["training_points_per_image"],
            heldout_points_per_image=cfg["scoring_points_per_image"],
            summaries=summaries, paired_scene_bootstrap_vs_raw=paired,
            test_scope="Only the frozen 795-image development split was read. The 654-image test split was not opened.",
            interpretation="Compare both learned heads with one another and with the existing same-label fits and LoRA. A change is retained only when paired scene results and harm counts support it."))


if __name__ == "__main__":
    main()
