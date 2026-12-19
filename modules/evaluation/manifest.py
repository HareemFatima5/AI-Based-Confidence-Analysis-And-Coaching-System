"""Strict local manifest parsing. No recording or annotation is uploaded."""
from __future__ import annotations
import csv
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("Low", "Medium", "High")
VIDEO = {".mp4", ".mov", ".webm", ".avi", ".m4v", ".mkv"}
AUDIO = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}
GROUPS = {"pace", "fillers", "pauses", "gaze", "head", "body_motion", "alignment", "voice", "volume"}

def finite(x):
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None

def label(x):
    s = str(x or "").strip().lower()
    values = {"low":"Low","1":"Low","1.0":"Low","medium":"Medium","neutral":"Medium","2":"Medium","2.0":"Medium","high":"High","confident":"High","3":"High","3.0":"High"}
    if not s:
        return None
    if s not in values:
        raise ValueError(f"Unknown confidence class: {x!r}; use Low/Medium/High or 1/2/3")
    return values[s]

def normalized_to_class(x):
    # Fixed, predeclared convention for aggregated human ratings.
    return "Low" if x < 1.5 else "Medium" if x < 2.5 else "High"

def yes(x):
    s = str(x or "").strip().lower()
    if s in ("yes","true","1"): return True
    if s in ("no","false","0",""): return False
    raise ValueError(f"Use yes/no for boolean fields, got {x!r}")

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

@dataclass
class Recording:
    id: str
    participant: str
    path: Path
    kind: str
    split: str
    context: str
    audio: Path | None
    sync_confirmed: bool
    baseline_id: str | None
    confidence_class: str | None
    rating: float | None
    raw_rating: float | None
    raw_raters: dict
    reference: str | None
    modality_labels: dict

def read_manifest(path, data_root=None, rating_min=1., rating_max=3., unsure_value=None, min_raters=2):
    path=Path(path)
    root=Path(data_root) if data_root else path.parent
    if not (math.isfinite(rating_min) and math.isfinite(rating_max) and rating_min < rating_max) or min_raters < 1:
        raise ValueError("Invalid rating scale or minimum-rater count")
    if unsure_value is not None and rating_min <= unsure_value <= rating_max:
        raise ValueError("Unsure value must be outside the valid rating scale")
    def local(s, default=None):
        if not s: return default
        p=Path(s)
        p=(p if p.is_absolute() else root/p).resolve()
        if not p.is_file(): raise ValueError(f"File does not exist: {p}")
        return p
    def rating(s):
        if not str(s or "").strip(): return None
        n=finite(s)
        if n is None and rating_min==1 and rating_max==3 and str(s).strip().lower() in ("low","medium","high"):
            n={"low":1.,"medium":2.,"high":3.}[str(s).strip().lower()]
        if n is not None and n==unsure_value: return None
        if n is None or not rating_min<=n<=rating_max:
            raise ValueError(f"Invalid rating {s!r}; expected {rating_min:g}–{rating_max:g} or blank")
        return n
    def norm(n): return None if n is None else 1+2*(n-rating_min)/(rating_max-rating_min)
    recordings=[]
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames or []
        if len(set(fields))!=len(fields): raise ValueError("Duplicate manifest column names")
        if not {"recording_id","participant_id","media_path"}<=set(fields):
            raise ValueError("Manifest requires recording_id, participant_id, media_path")
        raters=[c for c in fields if re.fullmatch(r"(?:rater_?|rating_|user_?)\d+",c,re.I)]
        for line,row in enumerate(reader,2):
            try:
                if None in row: raise ValueError("Too many CSV cells; quote commas")
                r={k:(v or "").strip() for k,v in row.items()}
                rid,participant=r["recording_id"],r["participant_id"]
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",rid): raise ValueError("recording_id needs 1–80 ASCII letters, digits, underscores or hyphens")
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",participant): raise ValueError("Use an anonymized participant_id with letters, digits, underscores or hyphens")
                media=local(r["media_path"])
                if media is None: raise ValueError("media_path required")
                kind="video" if media.suffix.lower() in VIDEO else "audio" if media.suffix.lower() in AUDIO else None
                if kind is None: raise ValueError("Unsupported media extension")
                audio=local(r.get("audio_path"))
                if audio and (kind!="video" or audio.suffix.lower() not in AUDIO): raise ValueError("Separate audio_path is only valid for a video row and must be audio")
                sync=yes(r.get("sync_confirmed"))
                if sync and not audio: raise ValueError("sync_confirmed requires paired audio_path")
                split=r.get("split") or "test"
                if split not in ("test","development","train"): raise ValueError("split must be test/development/train")
                context=r.get("context") or "interview"
                if context not in ("interview","viva","presentation","general","baseline"): raise ValueError("Invalid context")
                scores={c:rating(r[c]) for c in raters if r.get(c)}
                scores={k:v for k,v in scores.items() if v is not None}
                raw=rating(r.get("confidence_rating"))
                if raw is None and len(scores)>=min_raters: raw=sum(scores.values())/len(scores)
                normalized=norm(raw)
                cls=label(r.get("confidence_label"))
                if cls is None and normalized is not None: cls=normalized_to_class(normalized)
                ref_path=local(r.get("reference_transcript_path"))
                ref=r.get("reference_transcript") or None
                if ref_path:
                    if ref: raise ValueError("Provide transcript path OR inline text, not both")
                    ref=ref_path.read_text(encoding="utf-8-sig").strip() or None
                mods={m:label(r.get(m+"_label")) for m in ("audio","facial","posture")}
                recordings.append(Recording(rid,participant,media,kind,split,context,audio,sync,r.get("baseline_id") or None,cls,normalized,raw,scores,ref,mods))
            except (ValueError, OSError) as e:
                raise ValueError(f"Manifest row {line}: {e}") from e
    if not recordings: raise ValueError("Manifest has no recordings")
    by_id={}
    people={}
    paths=set()
    for r in recordings:
        if r.id in by_id: raise ValueError(f"Duplicate recording_id: {r.id}")
        if r.participant in people and people[r.participant]!=r.split:
            raise ValueError(f"Participant {r.participant} is present in multiple splits")
        people[r.participant]=r.split
        for media in (r.path,r.audio):
            if media is None: continue
            if media in paths: raise ValueError(f"Media path is reused: {media}; use one row per answer")
            paths.add(media)
        by_id[r.id]=r
    for r in recordings:
        if r.baseline_id:
            b=by_id.get(r.baseline_id)
            if not b or b.participant!=r.participant or b.context!="baseline" or b.split!=r.split:
                raise ValueError(f"{r.id}: baseline_id must identify a baseline from the same participant/split")
            if r.context=="baseline": raise ValueError("Baselines cannot reference another baseline")
    return recordings

def read_annotations(path, recordings):
    if not path: return []
    ids={r.id:r for r in recordings}
    out=[]; seen=set()
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not {"recording_id","behavior_group","needs_coaching"} <= set(reader.fieldnames or []):
            raise ValueError("Coaching annotations need recording_id, behavior_group, needs_coaching")
        for line,row in enumerate(reader,2):
            rid=row["recording_id"].strip(); group=row["behavior_group"].strip()
            verdict=row["needs_coaching"].strip().lower()
            if rid not in ids or ids[rid].context=="baseline" or group not in GROUPS: raise ValueError(f"Invalid coaching annotation row {line}")
            if (rid,group) in seen: raise ValueError(f"Duplicate behavior annotation row {line}; resolve annotator consensus first")
            seen.add((rid,group))
            if verdict in ("","unsure","na"): continue
            if verdict not in ("0","1","yes","no","true","false"): raise ValueError(f"Invalid verdict row {line}")
            out.append((rid,group,yes(verdict)))
    return out
