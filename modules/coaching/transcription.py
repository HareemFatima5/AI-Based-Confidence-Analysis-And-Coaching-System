"""Transcribe an adaptive interview answer once, on the original recording clock."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MAX_ANSWER_SECONDS = 600
MAX_SAVED_TRANSCRIPT_CHARS = 12000


def transcribe_answer(source):
    """Reuse the Audio module's cached faster-whisper, independently of model scores."""
    try:
        import imageio_ffmpeg
        audio_root = ROOT / "modules" / "Audio"
        for path in (audio_root, audio_root / "src"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from confidence_audio.inference import _get_whisper
        model, _status = _get_whisper()
        if model is None:
            return {"status": "unavailable", "reason": "Whisper is unavailable; check audio dependencies and model download."}
        with tempfile.TemporaryDirectory(prefix="conficoach_transcript_") as tmp:
            target = Path(tmp) / "answer.wav"
            run = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                 "-nostdin", "-y", "-i", str(source), "-vn", "-t", str(MAX_ANSWER_SECONDS),
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)],
                capture_output=True, timeout=180, check=False)
            if run.returncode or not target.is_file():
                return {"status": "unavailable", "reason": "No extractable audio was found in this recording."}
            segments, meta = model.transcribe(str(target), vad_filter=True, beam_size=3,
                                              condition_on_previous_text=False)
            # Preserve a single non-overlapping transcript. VAD rejects silence.
            filtered = []
            for segment in segments:
                if getattr(segment, "no_speech_prob", 0) > 0.6:
                    continue
                text = segment.text.strip()
                if text:
                    filtered.append(text)
            full = " ".join(filtered)
            if not full:
                return {"status": "unavailable", "reason": "No speech could be transcribed. Continue with the next planned question."}
            return {"status": "ok", "text": full[:MAX_SAVED_TRANSCRIPT_CHARS],
                    "language": getattr(meta, "language", None),
                    "truncated": len(full) > MAX_SAVED_TRANSCRIPT_CHARS or getattr(meta, "duration", 0) >= MAX_ANSWER_SECONDS - 0.1,
                    "engine": "faster-whisper", "max_seconds": MAX_ANSWER_SECONDS,
                    "note": "Automatic transcript, may contain recognition errors."}
    except Exception:
        # Do not leak recording locations or transcript into external responses.
        return {"status": "unavailable", "reason": "Speech transcription failed; check recording quality and server setup."}
