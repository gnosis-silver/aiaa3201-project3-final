"""Select a previously computed disparity from sparse input-only votes."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from protocol import dev_core, document, event, fingerprints
from stereo_audit import load_arrays
from stereo_experiment import DATASET, family

RADIUS = 24
MIN_VOTES = 6
MIN_CELLS = 2
METHODS = ("pointwise", "whole", "near_whole", "surface")
FILLS = ("current", "simple", "residual")


def hole_graph(holes, rgb=None, disparity=None):
    pixel_index = np.zeros(holes.shape, dtype=np.int32)
    pixel_index[holes] = np.arange(holes.sum(), dtype=np.int32)
    if rgb is not None:
        rgb = cv2.blur(rgb, (3, 3)).astype(np.int16)
    ends = []
    for dim in (0, 1):
        first = [slice(None), slice(None)]
        second = first.copy()
        first[dim], second[dim] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        adjacent = holes[first] & holes[second]
        if rgb is not None:
            adjacent &= np.max(np.abs(rgb[first]-rgb[second]), axis=2) <= 28
            adjacent &= np.abs(disparity[first]-disparity[second]) <= 1.5
        ends.append((pixel_index[first][adjacent], pixel_index[second][adjacent]))
    a = np.concatenate([pair[0] for pair in ends])
    b = np.concatenate([pair[1] for pair in ends])
    size = int(holes.sum())
    return coo_matrix((np.ones(len(a)), (a, b)), shape=(size, size)).tocsr()


def graph_distance(graph, has_vote, holes, limit=np.inf):
    distance = np.full(holes.shape, np.inf, dtype=np.float32)
    sources = np.flatnonzero(has_vote[holes])
    if len(sources):
        distance[holes] = dijkstra(graph, directed=False, indices=sources, unweighted=True,
                                   min_only=True, limit=limit).astype(np.float32)
    return distance


def grouped_votes(groups, support, match, fills):
    group_ids = groups[support]
    size = int(groups.max())+1
    counts = np.bincount(group_ids, minlength=size)
    winners = np.zeros(size, dtype=np.uint8)
    cells = np.zeros(size, dtype=np.int32)
    if not len(group_ids):
        return winners, counts, cells
    y, x = np.nonzero(support)
    cols = (groups.shape[1]+7)//8
    cells_per_image = cols*((groups.shape[0]+7)//8)
    keys = group_ids.astype(np.int64)*cells_per_image+(y//8)*cols+x//8
    unique, inverse, observations = np.unique(keys, return_inverse=True, return_counts=True)
    parent = unique//cells_per_image
    cells = np.bincount(parent, minlength=size)
    sums = []
    for f in fills:
        error = np.minimum(abs(f[support]-match[support]), 4.)
        cell_loss = np.bincount(inverse, weights=error)/observations
        sums.append(np.bincount(parent, weights=cell_loss, minlength=size))
    loss = np.column_stack(sums)/np.maximum(cells[:, None], 1)
    preferred = np.argmin(loss, axis=1)
    minimum = loss[np.arange(size), preferred]
    gain = loss[:, 0]-minimum
    unique_winner = np.count_nonzero(loss == minimum[:, None], axis=1) == 1
    act = (cells >= MIN_CELLS) & (counts >= MIN_VOTES) & (gain >= .25) & unique_winner
    winners[act] = preferred[act]
    return winners, counts, cells


def selectors(a, rgb, margin):
    initial, match = a["initial"], a["correlation_match"]
    holes = ~np.isfinite(initial) | (initial <= 0)
    anchors = holes & (a["correlation_strength"] >= margin) & (match > 0)
    _, hole_labels = cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)
    graph = hole_graph(holes)
    distance = graph_distance(graph, anchors, holes)
    surface_graph = hole_graph(holes, rgb, a["simple"])
    _, ids = connected_components(surface_graph, directed=False)
    surface_labels = np.zeros_like(hole_labels)
    surface_labels[holes] = ids+1
    surface_distance = graph_distance(surface_graph, anchors, holes, limit=RADIUS)
    fills = np.stack([a[name] for name in FILLS])
    whole, whole_counts, whole_cells = grouped_votes(hole_labels, anchors, match, fills)
    surface, surface_counts, surface_cells = grouped_votes(surface_labels, anchors, match, fills)
    pointwise = np.where(anchors & (abs(fills[0]-match) > 1.5),
                         np.abs(fills-match).argmin(axis=0), 0).astype(np.uint8)
    unsupported = holes & ~anchors
    output = dict(pointwise=pointwise, anchors=anchors, whole_labels=hole_labels, surface_labels=surface_labels,
                  distance=distance, surface_distance=surface_distance,
                  whole_counts=whole_counts, whole_cells=whole_cells,
                  surface_counts=surface_counts, surface_cells=surface_cells)
    for name, eligible, group, choice in (
        ("whole", unsupported, hole_labels, whole),
        ("near_whole", unsupported & (distance <= RADIUS), hole_labels, whole),
        ("surface", unsupported & (surface_distance <= RADIUS), surface_labels, surface),
    ):
        output[name] = np.where(eligible, choice[group], pointwise).astype(np.uint8)
    assert np.all(output["surface"][anchors] == pointwise[anchors])
    assert all(np.count_nonzero(output[name][~holes]) == 0 for name in METHODS)
    return output


def check_transfer_mechanics():
    shape = (10, 24)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    rgb[:, 12:] = 230
    a = dict(initial=np.zeros(shape), current=np.full(shape, 20.), simple=np.full(shape, 12.),
             residual=np.full(shape, 26.), correlation_match=np.full(shape, 12.),
             correlation_strength=np.zeros(shape))
    a["correlation_strength"][2:5, 6:11] = 1.
    pred = selectors(a, rgb, .1)
    assert pred["whole"][:, 18:].min() == 1
    assert pred["surface"][:, 18:].max() == 0
    assert pred["surface"][3, 3] == 1
    assert np.array_equal(pred["whole"][pred["anchors"]], pred["pointwise"][pred["anchors"]])
    assert np.isinf(pred["surface_distance"][5, 18]) and pred["distance"][5, 18] == 9
    a["correlation_strength"][:] = 0.
    assert not selectors(a, rgb, .1)["whole"].any()


def predict(run, inputs, audit):
    check_transfer_mechanics()
    earlier = document(inputs/"result.json")
    checked = document(inputs.parent/"DELIVERY_QA.json")["published_sha256"]
    margins_path = audit/"held_family_margins.json"
    margins = {entry["held_family"]: entry["selected"]["margin"] if entry["selected"] else np.inf
               for entry in document(margins_path) if entry["matcher"] == "correlation"}
    assert len(margins) == 12
    paths = sorted((inputs/"arrays").glob("*.npz"))
    left_files = [DATASET/"data"/path.stem/"im0.png" for path in paths]
    bindings = fingerprints([inputs/"result.json", margins_path, *paths, *left_files])
    for group in (earlier["array_sha256"], earlier["input_sha256"], checked):
        assert all(bindings[key] == digest for key, digest in group.items() if key in bindings)
    (run/"arrays").mkdir()
    scenes = []
    for path, left_path in zip(paths, left_files, strict=True):
        scene = path.stem
        a = load_arrays(path)
        bgr = cv2.imread(str(left_path))
        assert bgr.shape[:2] == a["initial"].shape
        pred = selectors(a, bgr, margins[family(scene)])
        np.savez_compressed(run/"arrays"/path.name, **pred)
        row = dict(scene=scene, family=family(scene), accepted=int(pred["anchors"].sum()),
                   **{f"{name}_unmatched_switches": int(np.count_nonzero(pred[name][~pred["anchors"]]))
                      for name in METHODS[1:]})
        scenes.append(row)
        event("transfer_prediction", **row)
    assert {r["scene"] for r in scenes} == set(earlier["scenes"])
    dev_core.csvout(run/"predictions.csv", scenes)
    return dict(scenes=scenes, input_sha256=bindings,
                array_sha256=fingerprints(sorted((run/"arrays").glob("*.npz"))))
