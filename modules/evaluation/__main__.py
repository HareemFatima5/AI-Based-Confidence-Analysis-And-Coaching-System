"""Command line entry point: python -m modules.evaluation {check,infer,score,run}."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

from .manifest import read_manifest, read_annotations, digest
from .inference import infer_record, preflight, settings, record_signature
from .reporting import score_records, write_reports
from .protocol import PROTOCOL, validate_pairs, protocol_audit, attach_protocol, write_protocol_reports

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def read_json(path):
    return Path(path).read_text(encoding="utf-8")

def selected_rows(records, split):
    rows=[r for r in records if r.split==split]
    if not any(r.context!="baseline" for r in rows):raise ValueError("Selected split has no practice recordings")
    return sorted(rows,key=lambda r:(r.context!="baseline",r.id))

def inspect_dataset(records, args):
    rows=selected_rows(records,args.split); answers=[r for r in rows if r.context!="baseline"]
    if args.training_participants:
        seen={line.strip() for line in Path(args.training_participants).read_text(encoding="utf-8-sig").splitlines() if line.strip()}
        if seen & {r.participant for r in rows}: raise ValueError("Selected partition overlaps the supplied training participant IDs")
    if args.mux_synchronized_pairs and any(r.audio and not r.sync_confirmed for r in rows):
        raise ValueError("Every paired row needs sync_confirmed=yes before use of --mux-synchronized-pairs")
    # Detect byte-identical recordings across rows/partitions, not just repeated paths.
    used={}
    for r in records:
        for p in (r.path,r.audio):
            if p is None:continue
            f=digest(p)
            if f in used and used[f]!=r.id: raise ValueError(f"Identical media contents reused by {used[f]} and {r.id}")
            used[f]=r.id
    report={"all_recordings":len(records),"selected_split":args.split,"practice_recordings":len(answers),
            "participants":len({r.participant for r in answers}),"baseline_recordings":len(rows)-len(answers),
            "media_counts":dict(Counter(r.kind for r in answers)),"paired_audio_video":sum(bool(r.audio) for r in answers),
            "sync_confirmed_pairs":sum(r.sync_confirmed for r in answers),
            "class_counts":dict(Counter(r.confidence_class or "unlabeled" for r in answers)),
            "with_continuous_rating":sum(r.rating is not None for r in answers),"with_reference_transcript":sum(bool(r.reference) for r in answers),
            "participant_split_overlap":False,"preflight":preflight(rows,args.allow_experimental_audio)}
    return rows,report

def baseline_token(r,cache):
    if not r.baseline_id:return None
    b=cache.get(r.baseline_id,{})
    return hashlib.sha256(json.dumps({"signature":b.get("signature"),"status":b.get("status"),"measurements":b.get("measurements")},sort_keys=True).encode()).hexdigest()

def cache_path(output,rid):
    return Path(output)/"inference"/(rid+".json")

def load_cache(rows,output):
    cache={}
    for r in rows:
        path=cache_path(output,r.id)
        if not path.is_file(): raise ValueError(f"Missing cached inference for {r.id}; run infer --resume")
        result=json.loads(read_json(path))
        if result.get("recording_id")!=r.id or result.get("signature")!=record_signature(r,baseline_token(r,cache)):
            raise ValueError(f"Cached input changed for {r.id}; rerun inference with --resume")
        cache[r.id]=result
    return cache

def run_inference(rows,args):
    out=Path(args.output);meta_path=out/"run_metadata.json"
    cfg=settings(rows,args.allow_experimental_audio,args.mux_synchronized_pairs,args.sync_duration_tolerance)
    if args.protocol==PROTOCOL:
        cfg["protocol"]=PROTOCOL
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if meta_path.exists():
        old=json.loads(read_json(meta_path))
        if not args.resume:raise ValueError("Output already contains an evaluation; use --resume or a fresh --output")
        if old.get("settings_sha256")!=signature or old.get("split")!=args.split:
            raise ValueError("Inference settings, artifacts or split changed; choose a fresh output directory")
    elif (out/"inference").exists():
        raise ValueError("Output contains cache without settings metadata; choose a fresh output directory")
    save_json(meta_path,{"settings_sha256":signature,"split":args.split,"settings":cfg})
    cache={}
    for i,r in enumerate(rows,1):
        sig=record_signature(r,baseline_token(r,cache))
        path=cache_path(out,r.id)
        previous=json.loads(read_json(path)) if args.resume and path.exists() else None
        if previous and previous.get("signature")==sig and previous.get("settings_sha256")==signature and previous.get("status")=="ok":
            cache[r.id]=previous;print(f"[{i}/{len(rows)}] {r.id}: cached",flush=True);continue
        baseline=cache.get(r.baseline_id or "",{})
        baseline_metrics=baseline.get("measurements") if baseline.get("status")=="ok" else None
        base={"recording_id":r.id,"participant_id":r.participant,"signature":sig,"settings_sha256":signature}
        print(f"[{i}/{len(rows)}] {r.id}: analyzing",flush=True)
        try:
            value=infer_record(r,baseline_metrics,experimental=args.allow_experimental_audio,mux=args.mux_synchronized_pairs,tolerance=args.sync_duration_tolerance)
            result={**base,"status":"ok",**value}
        except Exception as e:
            # Stay local, preserve failed rows for coverage, and never invent a prediction.
            result={**base,"status":"failed","error":f"{type(e).__name__}: {str(e)[:350]}"}
        save_json(path,result)
        cache[r.id]=result
        print(f"  {result['status']}",flush=True)
    return cache

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("check","infer","score","run"))
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--data-root",type=Path,help="Relative media paths use this directory, otherwise manifest's directory")
    p.add_argument("--output",type=Path,default=Path("evaluation_outputs/pakistani_test"))
    p.add_argument("--split",choices=("test","development"),default="test")
    p.add_argument("--protocol",choices=("general",PROTOCOL),default="general",
                   help="paired-interview: one unrated baseline plus one overall-rated interview with exactly three 1–3 raters per participant")
    p.add_argument("--expected-participants",type=int,help="Require this many complete pairs in the selected split (e.g. 20)")
    p.add_argument("--training-participants",type=Path,help="Optional text file containing one anonymized training participant ID per line")
    p.add_argument("--confirm-independent-test",action="store_true",help="Attest that test speakers/recordings were never used to train, calibrate or tune the pipeline")
    p.add_argument("--rating-min",type=float,default=1.)
    p.add_argument("--rating-max",type=float,default=3.)
    p.add_argument("--unsure-value",type=float,help="Only if your annotator protocol uses an out-of-range unsure value (e.g. 0)")
    p.add_argument("--min-raters",type=int,default=2)
    p.add_argument("--same-raters",action="store_true",help="Compute complete-case ICC(2,1) only if the rater columns identify the same raters")
    p.add_argument("--coaching-annotations",type=Path,help="Independent consolidated behavior-need labels; optional")
    p.add_argument("--allow-experimental-audio",action="store_true",help="Opt in to evaluating the existing development-only audio regressor; use a separate output folder")
    p.add_argument("--mux-synchronized-pairs",action="store_true",help="Use manually verified synchronized paired audio as video soundtrack, instead of separate-stream app behavior")
    p.add_argument("--sync-duration-tolerance",type=float,default=.5)
    p.add_argument("--resume",action="store_true",help="Reuse matching successful cached results; retry failures")
    p.add_argument("--bootstrap",type=int,default=1000,help="Number of participant cluster resamples (0 disables)")
    p.add_argument("--seed",type=int,default=42)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if not 0<=args.bootstrap<=10000: raise ValueError("--bootstrap must be between 0 and 10000")
        if not 0<=args.sync_duration_tolerance<=2:raise ValueError("Sync duration tolerance must be 0–2 seconds; verify timing manually")
        if args.expected_participants is not None and (args.protocol!=PROTOCOL or args.expected_participants<1):
            raise ValueError("--expected-participants requires paired-interview and a positive count")
        if args.protocol==PROTOCOL:
            if (args.rating_min,args.rating_max)!=(1.,3.) or args.unsure_value is not None or args.min_raters not in (2,3):
                raise ValueError("Paired interview protocol requires complete 1–3 ratings from exactly three raters; no unsure values")
            args.min_raters=3
        records=read_manifest(args.manifest,args.data_root,args.rating_min,args.rating_max,args.unsure_value,args.min_raters)
        annotations=read_annotations(args.coaching_annotations,records)
        pairs=validate_pairs(records,split=args.split,expected_participants=args.expected_participants) if args.protocol==PROTOCOL else None
        rows,audit=inspect_dataset(records,args)
        if pairs is not None:
            audit["paired_protocol"]=protocol_audit(pairs)
        print(json.dumps(audit,indent=2))
        if args.command=="check":
            return 2 if audit["preflight"]["missing_required_files"] or audit["preflight"]["missing_python_modules"] else 0
        out=args.output;out.mkdir(parents=True,exist_ok=True)
        if args.command in ("infer","run"):
            if audit["preflight"]["missing_required_files"] or audit["preflight"]["missing_python_modules"]:
                raise ValueError("Required model/module files or Python packages are missing; see preflight above")
            cache=run_inference(rows,args)
            if args.command=="infer":return int(not any(cache.get(r.id,{}).get("status")=="ok" for r in rows if r.context!="baseline"))
        else:
            meta=json.loads(read_json(out/"run_metadata.json"))
            if meta.get("split")!=args.split: raise ValueError("Cached split disagrees with requested split")
            if meta.get("settings",{}).get("protocol","general")!=args.protocol:
                raise ValueError("Cached protocol disagrees with requested protocol; use matching output or rerun inference")
            cache=load_cache(rows,out)
            if any(v.get("settings_sha256")!=meta.get("settings_sha256") for v in cache.values()):
                raise ValueError("Inconsistent cached inference settings")
        report=score_records(rows,cache,annotations,rating_min=args.rating_min,rating_max=args.rating_max,same_raters=args.same_raters,
                             iterations=args.bootstrap,seed=args.seed,split=args.split,independent=args.confirm_independent_test)
        report["inference_settings"]=json.loads(read_json(out/"run_metadata.json"))["settings"]
        if pairs is not None:
            attach_protocol(report,pairs,cache,audit["paired_protocol"],iterations=args.bootstrap,seed=args.seed)
        write_reports(out,report,rows,cache,annotations)
        if pairs is not None:
            write_protocol_reports(out,report)
        print(f"Reports saved locally in {out}")
        return int(not any(cache.get(r.id,{}).get("status")=="ok" for r in rows if r.context!="baseline"))
    except (ValueError,OSError,KeyError,json.JSONDecodeError) as e:
        print(f"Evaluation error: {e}",file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
