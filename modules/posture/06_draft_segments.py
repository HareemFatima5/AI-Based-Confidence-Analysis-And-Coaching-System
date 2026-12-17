
import argparse
import glob
import json
import os

import pandas as pd

from common import load_config, resolve, out_dir, write_run_info


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--videos", default=None)
    parser.add_argument("--participants", nargs="*", default=None)

    args = parser.parse_args()

    cfg = load_config()

    video_dir = (
        args.videos
        if args.videos
        else resolve(cfg, cfg["paths"]["videos"])
    )

    output_dir = out_dir(cfg)

    if not os.path.isdir(video_dir):
        raise FileNotFoundError(
            f"Video directory not found: {video_dir}"
        )

    files = sorted(
        glob.glob(
            os.path.join(video_dir, "*_interview.*")
        )
    )

    if args.participants:
        wanted = set(args.participants)

        files = [
            path for path in files
            if os.path.basename(path).split("_")[0] in wanted
        ]

    if not files:
        raise FileNotFoundError(
            "No interview videos found."
        )

    rows = []
    errors = []

    for video_path in files:
        participant = os.path.basename(
            video_path
        ).split("_")[0]

        try:
            import cv2

            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                raise ValueError("Could not open video.")

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

            cap.release()

            if fps <= 0 or frame_count <= 0:
                raise ValueError(
                    "Could not determine video duration."
                )

            duration = frame_count / fps

            rows.append({
                "participant": participant,
                "segment": "full_interview",
                "start_s": 0.0,
                "end_s": round(duration, 2),
                "notes": "complete interview recording",
            })

            print(
                f"{participant}: full interview, "
                f"{duration:.2f} seconds"
            )

        except Exception as exc:
            errors.append({
                "participant": participant,
                "video": video_path,
                "error": str(exc),
            })

            print(
                f"Error processing {participant}: {exc}"
            )

    columns = [
        "participant",
        "segment",
        "start_s",
        "end_s",
        "notes",
    ]

    draft = pd.DataFrame(rows, columns=columns)

    draft.to_csv(
        os.path.join(output_dir, "segments_draft.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        os.path.join(output_dir, "segment_errors.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(errors, file, indent=2)

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "06_draft_segments.py",
            "analysis": "whole_interview",
            "videos_found": len(files),
            "videos_processed": len(rows),
            "videos_failed": len(errors),
        },
    )

    print("\nWhole-interview segments:")
    print(draft.to_string(index=False))


if __name__ == "__main__":
    main()
