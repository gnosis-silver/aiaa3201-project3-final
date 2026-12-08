from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from aiaa3201_depth.common import (
    colorize_scalar,
    metrics_summary,
    parse_middlebury_calibration,
    read_pfm,
)


class CommonUtilitiesTest(unittest.TestCase):
    def test_calibration_parser(self) -> None:
        content = """cam0=[1000 0 320; 0 1000 240; 0 0 1]
cam1=[1000 0 330; 0 1000 240; 0 0 1]
doffs=10
baseline=120
width=640
height=480
ndisp=64
isint=0
vmin=1
vmax=60
dyavg=0
dymax=0
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calib.txt"
            path.write_text(content, encoding="utf-8")
            result = parse_middlebury_calibration(path)
        self.assertEqual(result["focal_px"], 1000.0)
        self.assertEqual(result["doffs"], 10.0)
        self.assertEqual(result["baseline"], 120.0)
        self.assertEqual(result["ndisp"], 64.0)

    def test_pfm_reader_and_flip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disparity.pfm"
            width, height = 2, 2
            stored = np.array(
                [
                    [[1.0], [2.0]],
                    [[3.0], [4.0]],
                ],
                dtype="<f4",
            )
            with path.open("wb") as handle:
                handle.write(b"Pf\n2 2\n-1.0\n")
                handle.write(stored.tobytes(order="C"))
            result = read_pfm(path)
        np.testing.assert_array_equal(
            result.squeeze(),
            np.array([[3.0, 4.0], [1.0, 2.0]], dtype=np.float32),
        )

    def test_colorize_marks_invalid_pixels(self) -> None:
        values = np.array([[1.0, np.nan]], dtype=np.float32)
        valid = np.array([[True, False]])
        image = colorize_scalar(values, valid, vmin=0.0, vmax=2.0)
        np.testing.assert_array_equal(image[0, 1], np.array([255, 0, 255]))

    def test_metrics_summary(self) -> None:
        rows = [
            {
                "mae_px": 1.0,
                "valid_prediction_fraction": 0.5,
                "common_pixels": 2,
                "valid_gt_pixels": 4,
                "absolute_error_sum_px": 2.0,
                "squared_error_sum_px2": 2.0,
            },
            {
                "mae_px": 3.0,
                "valid_prediction_fraction": 1.0,
                "common_pixels": 4,
                "valid_gt_pixels": 4,
                "absolute_error_sum_px": 12.0,
                "squared_error_sum_px2": 20.0,
            },
        ]
        result = metrics_summary(rows)
        self.assertEqual(result["macro_mean_mae_px"], 2.0)
        self.assertAlmostEqual(result["micro_mae_px"], 14.0 / 6.0)
        self.assertAlmostEqual(result["micro_valid_prediction_fraction"], 6.0 / 8.0)


if __name__ == "__main__":
    unittest.main()
