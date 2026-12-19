"""Run exactly the app's saved inference functions. No training, DB or LLM."""
from __future__ import annotations
from contextlib import redirect_stdout
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import subprocess
import tempfile
from .manifest import digest, finite, CLASSES
from .statistics import edit_counts

ROOT=Path(__file__).resolve().parents[2]
FACE_DIR=ROOT/"modules/facial/models/indian_facial_model_v0.1"
POSTURE_DIR=ROOT/"modules/posture/models/posture_v0.1"
AUDIO_DIR=ROOT/"modules/Audio/models"

def artifact_paths(video=True):
    audio=[AUDIO_DIR/"audio_model.joblib",AUDIO_DIR/"model_config.json"]
    visual=[FACE_DIR/"facial_model.joblib",FACE_DIR/"model_meta.json",POSTURE_DIR/"model.joblib",POSTURE_DIR/"model_meta.json"] if video else []
    return {"visual":visual,"audio":audio}

def preflight(records, experimental=False):
    required=[]
    if any(r.kind=="video" for r in records):
        required+=artifact_paths()["visual"]+[ROOT/"modules/posture/common.py",ROOT/"modules/posture/window_features.py"]
    required += [ROOT/"modules/Audio/src/confidence_audio/preprocessing.py",ROOT/"modules/Audio/src/confidence_audio/features.py",ROOT/"modules/Audio/src/confidence_audio/inference.py"]
    if experimental: required+=artifact_paths(False)["audio"]
    modules=("numpy","pandas","joblib","sklearn","librosa","soundfile","imageio_ffmpeg","faster_whisper")+(("cv2","mediapipe") if any(r.kind=="video" for r in records) else ())
    return {"missing_required_files":[str(p.relative_to(ROOT)) for p in required if not p.is_file()],
            "missing_python_modules":[m for m in modules if importlib.util.find_spec(m) is None],
            "missing_audio_artifacts":[str(p.relative_to(ROOT)) for p in artifact_paths(False)["audio"] if not p.is_file()]}

def settings(records, experimental=False, mux=False, tolerance=.5):
    artifacts=artifact_paths(any(r.kind=="video" for r in records))
    code=[ROOT/"modules/fusion/multimodal_fusion.py",ROOT/"modules/coaching/metrics.py",ROOT/"modules/coaching/report.py",ROOT/"modules/coaching/transcription.py",ROOT/"modules/coaching/audio_practice.py",ROOT/"modules/Audio/config.py",ROOT/"modules/Audio/src/confidence_audio/features.py",ROOT/"modules/Audio/src/confidence_audio/inference.py",ROOT/"modules/Audio/src/confidence_audio/preprocessing.py",ROOT/"modules/posture/common.py",ROOT/"modules/posture/window_features.py",Path(__file__),Path(__file__).with_name("manifest.py")]
    files={str(p.relative_to(ROOT)):digest(p) if p.is_file() else None for p in [*artifacts["visual"],*artifacts["audio"],*code]}
    packages={}
    for name in ("scikit-learn","numpy","pandas","mediapipe","opencv-contrib-python","faster-whisper","librosa","imageio-ffmpeg"):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    return {"experimental_audio":experimental,"mux_synchronized_pairs":mux,"duration_tolerance_seconds":tolerance,"artifact_and_source_sha256":files,"package_versions":packages,
            "inference_scope":"Existing saved models; fixed app fusion; no retraining or threshold fitting."}

def record_signature(r, base_signature=None):
    p={"media":digest(r.path),"audio":digest(r.audio) if r.audio else None,"kind":r.kind,"context":r.context,"sync_confirmed":r.sync_confirmed,
       "reference":hashlib.sha256(r.reference.encode("utf-8")).hexdigest() if r.reference else None,"baseline":base_signature,
       "participant_id":r.participant,"split":r.split}
    return hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()

def _probe_duration(exe, path):
    result=subprocess.run([exe,"-hide_banner","-nostdin","-i",str(path)],capture_output=True,text=True,timeout=60)
    match=re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",result.stderr)
    if not match: raise ValueError("Could not verify paired recording duration")
    h,m,s=map(float,match.groups());return 3600*h+60*m+s

def mux_pair(r, target, tolerance):
    """Technical guard only; researcher must verify synchronization by listening/viewing."""
    if not r.audio or not r.sync_confirmed: raise ValueError("Mux requires sync_confirmed=yes and a paired audio path")
    import imageio_ffmpeg
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    if abs(_probe_duration(exe,r.path)-_probe_duration(exe,r.audio))>tolerance:
        raise ValueError("Paired durations differ beyond configured tolerance; align and trim offline first")
    res=subprocess.run([exe,"-hide_banner","-loglevel","error","-nostdin","-y","-i",str(r.path),"-i",str(r.audio),"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","pcm_s16le","-shortest",str(target)],capture_output=True,text=True,timeout=900)
    if res.returncode or not target.is_file(): raise RuntimeError("FFmpeg could not create synchronized temporary clip")
    return target

def class_from_scores(scores):
    if not isinstance(scores,dict): return None
    values={k:finite(scores.get(k, scores.get({"Medium":"Neutral","High":"Confident"}.get(k,k)))) for k in CLASSES}
    if any(v is None or v<0 for v in values.values()) or sum(values.values())<=0: return None
    return max(CLASSES,key=values.get)

def _binary_face(scores):
    if not isinstance(scores,dict): return None
    lo,med,hi=[finite(scores.get(k)) for k in CLASSES]
    if None in (lo,med,hi) or min(lo,med,hi)<0 or lo+med+hi<=0: return None
    return "High" if hi>lo+med else "Not high"

def extract_result(result, coaching, *, kind):
    from modules.coaching.report import RULES
    measures=result.get("behavioral_metrics") or {}
    contrib=result.get("model_contributions") or {}
    audio=result.get("audio") or {}
    active=set(contrib)
    if not active: active=set(result.get("active_weights") or {})
    fusion_ok=kind=="video" and result.get("fusion_status") not in ("unavailable","failed")
    raw=result.get("final_level")
    app=raw if fusion_ok and raw in CLASSES else None
    faces=(contrib.get("facial") or {}).get("scores")
    pose=(contrib.get("posture") or {}).get("scores")
    audio_rating=finite(audio.get("prediction"))
    if audio_rating is None or not 1<=audio_rating<=3 or audio.get("status") not in ("ok","development"):
        audio_rating=None
    preds={"audio":class_from_scores(audio.get("level_scores")) if audio_rating is not None else None,
           "facial_3class_heuristic":class_from_scores(faces) if kind=="video" else None,
           "facial_binary_high":_binary_face(faces) if kind=="video" else None,
           "posture":class_from_scores(pose) if kind=="video" else None,
           "app_fusion":app,
           "visual_fusion":class_from_scores(result.get("visual_prediction_scores")) if fusion_ok and {"facial","posture"}<=active else None,
           "full_multimodal_fusion":app if {"facial","posture","audio"}<=active else None}
    flagged={t.get("group") for t in coaching.get("practice_tips",[])}
    eligible=set()
    for (mode,key),rules in RULES.items():
        m=measures.get("modalities",{}).get(mode,{}).get(key,{})
        valid=finite(m.get("valid_windows")) or 0; total=finite(m.get("total_windows")) or 0
        if not total or valid/total<.5 or finite(m.get("value")) is None: continue
        for rule in rules:
            if rule.get("absolute") is not None or f"{mode}.{key}" in coaching.get("comparisons",{}):
                eligible.add(rule["group"])
    return {"classes":preds,"audio_rating":audio_rating,"audio_status":audio.get("status"),
            "audio_model_status":audio.get("model_status"),"audio_experimental":bool(audio.get("experimental")),
            "active_streams":sorted(active),"fusion_status":result.get("fusion_status"),"fusion_validated":bool(result.get("fusion_validated")),
            "measurements":measures,"coaching_flags":{g:g in flagged for g in sorted(eligible|flagged)},
            "coaching_basis":{t["group"]:t.get("basis") for t in coaching.get("practice_tips",[]) if t.get("group")},
            "audio_out_of_range_features":(audio.get("warning_summary") or {}).get("affected_features",[])}

def infer_record(r, baseline_metrics, *, experimental=False, mux=False, tolerance=.5):
    # Must be set before importing fusion; assignment also handles a previously loaded module.
    os.environ["ALLOW_EXPERIMENTAL_AUDIO"]="1" if experimental else "0"
    from modules.fusion import multimodal_fusion as fusion
    fusion.ALLOW_EXPERIMENTAL_AUDIO=experimental
    from modules.coaching.audio_practice import analyze_audio_only
    from modules.coaching.report import build_report
    from modules.coaching.transcription import transcribe_answer
    # The production predictor writes an output CSV/JSON; use private temporary storage.
    with tempfile.TemporaryDirectory(prefix="conficoach_eval_") as temp,redirect_stdout(io.StringIO()):
        tmp=Path(temp)
        src=r.path; separate=r.audio
        if mux and r.audio:
            src=mux_pair(r,tmp/"synced.mkv",tolerance)
            separate=None
        if r.kind=="audio":
            result,windows=analyze_audio_only(src)
        else:
            result=fusion.predict_video(src,r.id,tmp,FACE_DIR/"facial_model.joblib",FACE_DIR/"model_meta.json",POSTURE_DIR,.5,False,separate)
            with Path(result["window_output_csv"]).open(encoding="utf-8",newline="") as f:
                windows=list(csv.DictReader(f))
        coaching=build_report(result.get("behavioral_metrics") or {},windows,baseline_metrics,context=r.context,separate_audio=bool(separate),audio_rows=result.get("audio_timeline") if separate else None)
        out=extract_result(result,coaching,kind=r.kind)
        out["pair_mode"]="synchronized_mux" if mux and r.audio else "separate_not_fused" if r.audio else "embedded_or_audio_only"
        if r.reference:
            if not edit_counts(r.reference,""):
                out["asr"]={"status":"empty_reference"}
            else:
                t=transcribe_answer(separate or src)
                if t.get("status")=="ok" and not t.get("truncated"):
                    scores=edit_counts(r.reference,t.get("text",""))
                    out["asr"]={"status":"ok",**scores,"language":t.get("language")}
                else:
                    out["asr"]={"status":"truncated" if t.get("truncated") else "unavailable"}
        else: out["asr"]={"status":"no_reference"}
        return out
