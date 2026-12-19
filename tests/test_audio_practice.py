import unittest
from pathlib import Path
from modules.coaching.audio_practice import analyze_audio_only

class AudioPracticeTests(unittest.TestCase):
    def test_audio_only_never_creates_visual_measurements_or_fusion(self):
        def fake(primary, rows, audio):
            self.assertEqual(primary, Path("sample.wav"))
            self.assertEqual(audio, primary)
            rows.append({"w_start": 0, "w_end": 10, "audio_status": "features_only",
                         "audio_feature_speech_span_s": 8, "audio_feature_word_count": 18,
                         "audio_feature_speech_rate_wpm": 135})
            return {"status": "features_only", "prediction": None}
        result, windows = analyze_audio_only("sample.wav", fake)
        self.assertEqual(len(windows), 1)
        self.assertEqual(result["media_kind"], "audio")
        self.assertEqual(result["audio"]["audio_source"], "audio_only")
        self.assertFalse(result["fusion_validated"])
        self.assertNotIn("prediction_scores", result)
        modalities = result["behavioral_metrics"]["modalities"]
        self.assertEqual(modalities["audio"]["speech_rate_wpm"]["value"], 135)
        for mode in ("facial", "posture"):
            self.assertTrue(all(v["value"] is None for v in modalities[mode].values()))
