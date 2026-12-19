"""Optional safe manifest generator for one answer per participant directory.

Does not guess ratings or synchronization. If a directory has multiple files
of either media type, it is ambiguous and must be described manually.
"""
import argparse
import csv
import re
from pathlib import Path
from .manifest import VIDEO,AUDIO

FIELDS=["recording_id","participant_id","media_path","audio_path","sync_confirmed","context","split","baseline_id","confidence_label","confidence_rating","rater_1","rater_2","rater_3","reference_transcript_path","facial_label","posture_label","audio_label"]

def prepare(root,output):
    root=Path(root).resolve();output=Path(output)
    if not root.is_dir():raise ValueError("Dataset folder not found")
    if output.exists():raise ValueError("Output manifest already exists; refusing to overwrite labels")
    rows=[];ambiguous=[]
    for i,folder in enumerate(sorted(p for p in root.iterdir() if p.is_dir()),1):
        videos=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO)
        audios=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO)
        if not videos and not audios:continue
        if len(videos)>1 or len(audios)>1:
            ambiguous.append(folder.name);continue
        main=videos[0] if videos else audios[0]
        audio=audios[0] if videos and audios else None
        rows.append({"recording_id":f"R{i:04d}","participant_id":f"P{i:04d}","media_path":str(main),"audio_path":str(audio) if audio else "",
                     "sync_confirmed":"no","context":"interview","split":"test"})
    if ambiguous:raise ValueError("Multiple media files in these participant folders; create one manifest row per answer manually: "+", ".join(ambiguous))
    if not rows:raise ValueError("No supported media in immediate participant subfolders")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(rows)
    return len(rows)

def prepare_paired(root,output):
    """Require explicit anonymized P### folders and explicit baseline/interview names."""
    root=Path(root).resolve();output=Path(output)
    if not root.is_dir():raise ValueError("Dataset folder not found")
    if output.exists():raise ValueError("Output manifest already exists; refusing to overwrite labels")
    rows=[];seen=set()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if not re.fullmatch(r"P[0-9]+",folder.name,re.I):
            raise ValueError(f"Use anonymized P-number participant folders (e.g. P001), not {folder.name!r}")
        pid=folder.name.upper()
        if pid in seen:raise ValueError(f"Duplicate participant folder ID: {pid}")
        seen.add(pid)
        media=[p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO|AUDIO]
        if any(p.stem.lower() not in ("baseline","interview") for p in media):
            raise ValueError(f"{pid}: name original recordings baseline and interview; unexpected media found")
        for context,suffix in (("baseline","A"),("interview","B")):
            videos=[p for p in media if p.stem.lower()==context and p.suffix.lower() in VIDEO]
            audios=[p for p in media if p.stem.lower()==context and p.suffix.lower() in AUDIO]
            if len(videos)!=1 or len(audios)>1:
                raise ValueError(f"{pid}: expected exactly one {context} video and at most one matching audio file")
            rows.append({"recording_id":f"{pid}_{suffix}","participant_id":pid,
                         "media_path":str(videos[0]),"audio_path":str(audios[0]) if audios else "",
                         "sync_confirmed":"no","context":context,"split":"test",
                         "baseline_id":f"{pid}_A" if suffix=="B" else ""})
    if not rows:raise ValueError("No participant folders found")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(rows)
    return len(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--protocol",choices=("general","paired-interview"),default="general");a=p.parse_args()
    try:print(f"Created {(prepare_paired if a.protocol=="paired-interview" else prepare)(a.root,a.output)} unlabeled manifest rows. Review participant IDs, add ratings, and verify sync before running inference.")
    except (ValueError,OSError) as e:p.exit(2,f"Error: {e}\n")

if __name__=="__main__":main()
