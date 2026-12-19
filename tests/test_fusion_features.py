"""Tests for descriptive features and safe handling of missing facial input."""
import unittest
from unittest.mock import patch
from modules.fusion.multimodal_fusion import facial_measurements, face_window_probability


class TestFusionMeasurements(unittest.TestCase):
    def test_missing_face_records_count_in_detection_rate(self):
        frames = [
            {"eye_contact_proxy": 1, "gaze_offset_x": .1, "gaze_offset_y": .2,
             "yaw_deg": 2, "pitch_deg": 4},
            {"eye_contact_proxy": 0, "gaze_offset_x": .3, "gaze_offset_y": .2,
             "yaw_deg": 6, "pitch_deg": 8},
            {"detected": False},
            {"eye_contact_proxy": float("nan")},
        ]
        metrics = facial_measurements(frames)
        self.assertEqual(metrics["facial_detection_rate"], .5)
        self.assertEqual(metrics["facial_feature_eye_contact_ratio"], .5)
        self.assertAlmostEqual(metrics["facial_feature_yaw_std_deg"], 2)
        self.assertNotIn("facial_feature_eye_contact_ratio", facial_measurements([{}]))

    @patch("modules.fusion.multimodal_fusion.get_face_probability", return_value=(.4, .6))
    def test_invalid_model_input_is_skipped(self, predict):
        rows = [{"x": 1.0}, {"detected": False}, {"x": float("nan")}]
        out = face_window_probability(rows, object(), {"feature_columns": ["x"]})
        self.assertEqual(out["n_face_frames"], 1)
        self.assertAlmostEqual(out["p_confident"], .6)
        self.assertEqual(predict.call_count, 1)
        self.assertIsNone(face_window_probability([{}], object(), {"feature_columns": ["x"]}))


if __name__ == "__main__":
    unittest.main()
