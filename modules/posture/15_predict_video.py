
import argparse
import json
import os
import sys

from common import load_config, out_dir
from infer import Models, analyze_video


def choose_device(force_cpu):
    if force_cpu:
        return "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"

    except Exception:
        pass

    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Analyse an entire interview recording."
    )

    parser.add_argument(
        "video",
        help="Path to the complete interview video."
    )

    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for analysis outputs."
    )

    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Identify the participant using speaker diarization."
    )

    parser.add_argument(
        "--participant-speaks",
        default="more",
        choices=["more", "less", "first"],
        help="Which speaker should be treated as the participant."
    )

    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        choices=[1, 2],
        help="Expected number of speakers."
    )

    parser.add_argument(
        "--participant-id",
        default=None,
        help="Participant identifier."
    )

    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip annotated video generation."
    )

    parser.add_argument(
        "--own-model",
        default=None,
        help="Optional own-model directory."
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference."
    )

    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise FileNotFoundError(
            f"Input video does not exist: {args.video}"
        )

    cfg = load_config()
    device = choose_device(args.cpu)

    video_path = os.path.abspath(args.video)

    print("Analysis type: Whole interview")
    print("Input video:", video_path)
    print("Participant:", args.participant_id or "Not specified")
    print("Inference device:", device)

    print(
        "Speaker diarization:",
        "enabled" if args.diarize else "disabled"
    )

    if args.diarize:
        print(
            "Participant speaker selection:",
            args.participant_speaks
        )

    models = Models(
        cfg,
        args.own_model
    )

    if models.own is None:
        print(
            "\nWARNING: Own posture model was not found. "
            "Only available ConfiDetect predictions will be used."
        )

    destination = (
        args.out_dir
        or os.path.join(
            out_dir(cfg),
            "predictions"
        )
    )

    os.makedirs(
        destination,
        exist_ok=True
    )

    print(
        "\nOutput directory:",
        os.path.abspath(destination)
    )

    print("\nStarting whole-interview analysis...\n")

    def progress(fraction, message):
        percentage = max(
            0,
            min(100, int(fraction * 100))
        )

        print(
            f"[{percentage:3d}%] {message}",
            flush=True
        )

    result, timeline = analyze_video(
        video_path,
        models,
        cfg,
        destination,
        args.diarize,
        args.participant_speaks,
        args.speakers,
        device,
        not args.no_video,
        progress,
        args.participant_id
    )

    summary = result.get("summary", {})

    print("\nWhole-interview analysis summary:")

    print(
        json.dumps(
            summary,
            indent=2,
            default=str
        )
    )

    print("\nGenerated files:")

    for key, path in result.get("files", {}).items():
        print(f"{key}: {path}")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user.")
        sys.exit(130)

    except Exception as exc:
        print(
            f"\nERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr
        )
        raise
