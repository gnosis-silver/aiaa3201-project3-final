"""Compare task-specific second-view scores under paired MCAR depth loss."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

import score_geometry as g14

g12 = g14.base_geometry

WIDTH, HEIGHT = 640, 360
FX, FY, CX, CY = 420.0, 420.0, 319.5, 179.5
TARGET = np.array((0.0, 0.0, 2.5))
QUERY = g12.Box((-.40, -.30, 2.25), (.40, .30, 2.75))
BACKDROP = 4.0
SCORES = ("open_fraction", "through_support_fraction", "released_fraction", "released_edge_fraction")
CONDITIONS = [("complete", 0.0, 0)]
CONDITIONS += [(f"mcar20_r{replicate}", .20, replicate) for replicate in range(5)]
CONDITIONS += [(f"mcar40_r{replicate}", .40, replicate) for replicate in range(5)]

PATTERNS = {
    "left_panel": (g12.Box((-.63, -.42, 1.34), (.045, .42, 1.42)),
                   g12.Box((-.285, -.045, 2.33), (-.105, .135, 2.53))),
    "right_panel": (g12.Box((-.045, -.42, 1.34), (.63, .42, 1.42)),
                    g12.Box((.105, -.045, 2.33), (.285, .135, 2.53))),
    "upper_panel": (g12.Box((-.54, -.48, 1.34), (.54, .015, 1.42)),
                    g12.Box((-.09, -.265, 2.33), (.09, -.085, 2.53))),
    "lower_panel": (g12.Box((-.54, -.015, 1.34), (.54, .48, 1.42)),
                    g12.Box((-.09, .085, 2.33), (.09, .265, 2.53))),
    "vertical_slot": (g12.Box((-.67, -.43, 1.34), (-.10, .43, 1.42)),
                      g12.Box((-.39, -.09, 2.33), (-.22, .09, 2.53))),
    "horizontal_slot": (g12.Box((-.58, -.45, 1.34), (.58, .12, 1.42)),
                        g12.Box((-.10, -.24, 2.33), (.10, -.06, 2.53))),
    "upper_left": (g12.Box((-.62, -.43, 1.34), (-.04, .08, 1.42)),
                   g12.Box((-.31, -.24, 2.33), (-.13, -.06, 2.53))),
    "lower_right": (g12.Box((.04, -.08, 1.34), (.62, .43, 1.42)),
                    g12.Box((.13, .06, 2.33), (.31, .24, 2.53))),
}


def origin_view():
    return g12.View(np.zeros(3), np.eye(3), FX, FY, CX, CY, WIDTH, HEIGHT, "first", 0.0, 0.0)


def render(objects):
    depth, labels = g12.first_faces(origin_view(), objects, BACKDROP)
    y, x = np.indices(depth.shape)
    checker = ((x // 28 + y // 22) % 2) * 7
    rgb = np.stack((236-checker, 239-checker, 235-checker), axis=-1).astype(np.uint8)
    colors = ((54, 79, 93), (205, 76, 43))
    for index, color in enumerate(colors[:len(objects)]):
        visible = labels == index
        rgb[visible] = np.asarray(color, dtype=np.uint8) + (checker[visible, None] // 2)
    return rgb, depth


def sensor_mask(shape, missing_rate, seed):
    if missing_rate == 0.0:
        return np.ones(shape, dtype=bool)
    return np.random.default_rng(seed).random(shape) >= missing_rate


def observed_depth(depth, mask):
    measured = depth.copy()
    measured[~mask] = np.nan
    return measured


def first_view_state(depth):
    return g14.supported_evidence(depth, origin_view(), QUERY, .02)


def state_for_scene(objects, view, mask):
    depth, _ = g12.first_faces(view, objects, BACKDROP)
    measured = observed_depth(depth, mask)
    return g14.supported_evidence(measured, view, QUERY, .02)


def score_ranked(scores, field):
    return sorted(scores, key=lambda row:(-float(row[field]), row["radius_m"], row["azimuth_deg"]))


def csvout(path: Path, records: list[dict]) -> None:
    import csv

    if not records:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(output_folder: Path):
    output_folder.mkdir(parents=True, exist_ok=True)
    candidates = g12.candidates(TARGET)
    fixed = g12.fixed_right(TARGET)
    score_rows = []
    candidate_rows = []
    policy_rows = []
    first = origin_view()

    for pattern_index, (pattern, (foreground, hidden)) in enumerate(PATTERNS.items()):
        empty_objects = (foreground,)
        occupied_objects = (foreground, hidden)
        empty_rgb, empty_depth = render(empty_objects)
        occupied_rgb, occupied_depth = render(occupied_objects)
        if not np.array_equal(empty_rgb, occupied_rgb) or not np.array_equal(empty_depth, occupied_depth):
            raise AssertionError(f"First-view pair differs for {pattern}")
        if first_view_state(empty_depth)["state"] != "unknown" or first_view_state(occupied_depth)["state"] != "unknown":
            raise AssertionError(f"First-view truth should remain unknown for {pattern}")
        rgb_hash = sha256(empty_rgb.tobytes()).hexdigest()
        depth_hash = sha256(np.ascontiguousarray(empty_depth).tobytes()).hexdigest()
        candidate_truth = {}
        for candidate in candidates:
            candidate_truth[(candidate.label, False)] = g12.first_faces(candidate, empty_objects, BACKDROP)[0]
            candidate_truth[(candidate.label, True)] = g12.first_faces(candidate, occupied_objects, BACKDROP)[0]
        intact_states = {
            (candidate.label, occupied): g14.supported_evidence(
                candidate_truth[(candidate.label, occupied)], candidate, QUERY
            )["state"]
            for candidate in candidates
            for occupied in (False, True)
        }
        fixed_truth = {
            False: g12.first_faces(fixed, empty_objects, BACKDROP)[0],
            True: g12.first_faces(fixed, occupied_objects, BACKDROP)[0],
        }

        for condition_index, (condition, missing_rate, replicate) in enumerate(CONDITIONS):
            seed_base = 320114 + pattern_index*10000 + condition_index*100
            left_mask = sensor_mask(empty_depth.shape, missing_rate, seed_base + 1)
            target_mask = sensor_mask(empty_depth.shape, missing_rate, seed_base + 2)
            measured_left = observed_depth(empty_depth, left_mask)
            if not np.array_equal(measured_left, observed_depth(occupied_depth, left_mask), equal_nan=True):
                raise AssertionError(f"Measured first-view pair differs for {pattern}/{condition}")
            first_coverage = g14.source_valid_fraction(measured_left, first, QUERY)
            first_state = first_view_state(measured_left)
            if first_state["state"] != "unknown":
                raise AssertionError(f"Measured first view resolved {pattern}/{condition}")
            first_points = g14.measured_points(first, measured_left)

            scores = []
            observations = {}
            for candidate in candidates:
                projected_depth = g14.reprojected_depth(first_points, candidate)
                components = g14.prediction_scores(first, measured_left, QUERY, candidate, projected_depth)
                row = dict(
                    pattern=pattern,
                    condition=condition,
                    missing_rate=missing_rate,
                    replicate=replicate,
                    first_rgb_sha256=rgb_hash,
                    first_depth_sha256=depth_hash,
                    left_mask_sha256=sha256(left_mask.tobytes()).hexdigest(),
                    target_mask_sha256=sha256(target_mask.tobytes()).hexdigest(),
                    first_view_state=first_state["state"],
                    first_view_valid_fraction=first_coverage,
                    candidate=candidate.label,
                    radius_m=candidate.radius_m,
                    azimuth_deg=candidate.azimuth_deg,
                    movement_m=float(np.linalg.norm(candidate.center-first.center)),
                    **{field: components[field] for field in SCORES},
                    target_rays=components["target_rays"],
                    projected_through_rays=components["projected_through_rays"],
                    predicted_blocked=components["predicted_blocked"],
                    source_occluded_rays=components["source_occluded_rays"],
                    released_query_rays=components["released_query_rays"],
                    predicted_boundary_adjacent_open=components["boundary_adjacent_open"],
                )
                score_rows.append(row)
                scores.append(row)
                for occupied in (False, True):
                    state = g14.supported_evidence(
                        observed_depth(candidate_truth[(candidate.label, occupied)], target_mask),
                        candidate, QUERY, .02,
                    )
                    observation = dict(
                        pattern=pattern,
                        condition=condition,
                        missing_rate=missing_rate,
                        replicate=replicate,
                        occupied=occupied,
                        candidate=candidate.label,
                        radius_m=candidate.radius_m,
                        azimuth_deg=candidate.azimuth_deg,
                        movement_m=row["movement_m"],
                        **{field: row[field] for field in SCORES},
                        state=state["state"],
                        target_complete_state=intact_states[(candidate.label, occupied)],
                        query_rays=state["rays"],
                        valid_fraction=state["valid_rays"]/state["rays"] if state["rays"] else 0.0,
                        hit_pixels=state["hit_pixels"],
                        hit_block_2x2=state["hit_block_2x2"],
                        clear_pixels=state["clear_pixels"],
                    )
                    observations[(candidate.label, occupied)] = observation
                    candidate_rows.append(observation)

            for field in SCORES:
                selected = score_ranked(scores, field)[0]
                for goal, occupied in (("clear", False), ("collision", True)):
                    state = observations[(selected["candidate"], occupied)]
                    expected = "clear" if goal == "clear" else "hit"
                    policy_rows.append(dict(
                        pattern=pattern,
                        condition=condition,
                        missing_rate=missing_rate,
                        replicate=replicate,
                        goal=goal,
                        policy=field,
                        selected_candidate=selected["candidate"],
                        selected_score=selected[field],
                        movement_m=selected["movement_m"],
                        state=state["state"],
                        success=state["state"] == expected,
                        false_clear=(goal == "collision" and state["state"] == "clear"),
                        target_evidence_fraction=(state["clear_pixels"] if goal == "clear" else state["hit_pixels"])
                        / state["query_rays"],
                        first_view_valid_fraction=first_coverage,
                        target_view_valid_fraction=state["valid_fraction"],
                    ))

            fixed_candidate = dict(candidate=fixed.label, radius_m=fixed.radius_m, azimuth_deg=fixed.azimuth_deg,
                                   movement_m=float(np.linalg.norm(fixed.center-first.center)))
            for goal, occupied in (("clear", False), ("collision", True)):
                fixed_state = g14.supported_evidence(observed_depth(fixed_truth[occupied], target_mask), fixed, QUERY, .02)
                policy_rows.append(dict(
                    pattern=pattern, condition=condition, missing_rate=missing_rate, replicate=replicate,
                    goal=goal, policy="fixed_parallel_0.40", selected_candidate=fixed.label, selected_score="",
                    movement_m=fixed_candidate["movement_m"], state=fixed_state["state"],
                    success=fixed_state["state"] == ("clear" if goal == "clear" else "hit"),
                    false_clear=(goal == "collision" and fixed_state["state"] == "clear"),
                    target_evidence_fraction=(fixed_state["clear_pixels"] if goal == "clear" else
                                              fixed_state["hit_pixels"])/fixed_state["rays"] if fixed_state["rays"] else 0.0,
                    first_view_valid_fraction=first_coverage,
                    target_view_valid_fraction=fixed_state["valid_rays"]/fixed_state["rays"]
                    if fixed_state["rays"] else 0.0,
                ))
                possible = [observations[(candidate.label, occupied)] for candidate in candidates]
                target_state = "clear" if goal == "clear" else "hit"
                successful = [row for row in possible if row["state"] == target_state]
                evidence_field = "clear_pixels" if goal == "clear" else "hit_pixels"
                oracle = max(possible, key=lambda row:(row["state"] == target_state,
                                                       row[evidence_field]/row["query_rays"],
                                                       -row["radius_m"], -row["azimuth_deg"]))
                policy_rows.append(dict(
                    pattern=pattern, condition=condition, missing_rate=missing_rate, replicate=replicate,
                    goal=goal, policy="candidate_oracle", selected_candidate=oracle["candidate"],
                    selected_score="", movement_m=oracle["movement_m"], state=oracle["state"],
                    success=bool(successful), false_clear=(goal == "collision" and oracle["state"] == "clear"),
                    target_evidence_fraction=oracle[evidence_field]/oracle["query_rays"],
                    first_view_valid_fraction=first_coverage,
                    target_view_valid_fraction=oracle["valid_fraction"],
                ))

    csvout(output_folder / "candidate_scores.csv", score_rows)
    csvout(output_folder / "candidate_states.csv", candidate_rows)
    csvout(output_folder / "policy_outcomes.csv", policy_rows)
    return dict(patterns=len(PATTERNS), pairs=len(PATTERNS), candidate_views=len(candidates),
                dropout_conditions=len(CONDITIONS), score_rows=len(score_rows),
                candidate_state_rows=len(candidate_rows), policy_outcome_rows=len(policy_rows),
                scores=list(SCORES), missing_rates=[0.0, .20, .40],
                masks_shared_within_pairs=True, right_masks_shared_across_candidates=True,
                first_rgb_depth_pairs_identical=True)
