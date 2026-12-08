"""Verify the Depth Pro comparisons on NYUv2 development scenes excluded from the first batch."""

from pathlib import Path

from nyu_model_complement import main


if __name__ == "__main__":
    main(Path(__file__).with_name("nyu_model_complement_holdout_spec.json"), "nyu-model-complement-holdout")
