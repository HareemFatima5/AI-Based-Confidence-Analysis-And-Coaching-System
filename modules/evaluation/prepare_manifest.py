"""Optional safe manifest generator for one answer per participant directory.

Does not guess ratings or synchronization. If a directory has multiple files
of either media type, it is ambiguous and must be described manually.
"""
import argparse
import csv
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

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    try:print(f"Created {prepare(a.root,a.output)} unlabeled manifest rows. Review participant IDs, add ratings, and verify sync before running inference.")
    except (ValueError,OSError) as e:p.exit(2,f"Error: {e}\n")

if __name__=="__main__":main()
