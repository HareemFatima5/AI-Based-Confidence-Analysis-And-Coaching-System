"""Audio-only practice reuses the existing audio windows, never visual fusion."""
from pathlib import Path
from .metrics import summarize

def analyze_audio_only(source, analyzer=None):
    if analyzer is None:
        from modules.fusion.multimodal_fusion import analyze_audio_track
        analyzer = analyze_audio_track
    windows = []
    source = Path(source)
    audio = analyzer(source, windows, source)
    audio["audio_source"] = "audio_only"
    return {
        "media_kind": "audio",
        "audio": audio,
        "audio_aligned": True,
        "fusion_validated": False,
        "fusion_status": "unavailable",
        "behavioral_metrics": summarize([], windows),
        "analysis_warning": "Audio-only practice: facial and posture measurements and multimodal confidence fusion are unavailable.",
    }, windows
