"""Verify one full-answer ASR pass with stubbed FFmpeg and cached Whisper."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from modules.coaching.transcription import transcribe_answer


class TestTranscription(unittest.TestCase):
    def test_whole_answer_once_and_ignore_no_speech(self):
        model = Mock()
        model.transcribe.return_value = (
            iter([SimpleNamespace(text="I used macro F1.", no_speech_prob=.1),
                  SimpleNamespace(text="hallucinated silence", no_speech_prob=.9),
                  SimpleNamespace(text="It handles class imbalance.", no_speech_prob=.2)]),
            SimpleNamespace(language="en", duration=15.0))
        fake_inference = SimpleNamespace(_get_whisper=lambda: (model, "ok"))
        fake_ffmpeg = SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")
        def fake_run(command, **kwargs):
            Path(command[-1]).write_bytes(b"wave fixture")
            return SimpleNamespace(returncode=0)
        with patch.dict(sys.modules, {"imageio_ffmpeg": fake_ffmpeg,
                                     "confidence_audio.inference": fake_inference}), \
                patch("modules.coaching.transcription.subprocess.run", side_effect=fake_run):
            result = transcribe_answer(Path("answer.webm"))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["text"], "I used macro F1. It handles class imbalance.")
        self.assertEqual(model.transcribe.call_count, 1)
        self.assertTrue(model.transcribe.call_args.kwargs["vad_filter"])
