
import argparse
import json
from pathlib import Path

import cv2

from common import load_config
from infer import Models, LiveSession


def parse_args():
    ap = argparse.ArgumentParser(
        description="Run live posture-confidence analysis using a webcam or video."
    )
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--own-model", default=None)
    return ap.parse_args()


def main():
    args = parse_args()

    if args.camera < 0:
        raise SystemExit("Camera index cannot be negative.")

    if args.video:
        video_path = Path(args.video).expanduser()

        if not video_path.is_file():
            raise SystemExit(f"Video file not found: {video_path}")

        source = str(video_path)
    else:
        source = args.camera

    save_path = None

    if args.save:
        save_path = Path(args.save).expanduser()
        save_path.parent.mkdir(parents=True, exist_ok=True)

        if args.video:
            try:
                if save_path.resolve() == video_path.resolve():
                    raise SystemExit("Output video cannot overwrite the input video.")
            except OSError:
                pass

    cfg = load_config()
    models = Models(cfg, args.own_model)

    if models.own is None:
        print("Own model not found. Showing only the ConfiDetect view.")

    session = LiveSession(models, cfg)
    cap = cv2.VideoCapture(source)
    writer = None

    if not cap.isOpened():
        cap.release()
        session.close()
        raise SystemExit("Cannot open the camera or video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0 or fps > 120:
        fps = 20.0

    print("Press q in the video window to stop.")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            if args.video is None:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            landmarks, _ = session.process(rgb)
            output_frame = session.annotate(frame, landmarks)

            if save_path is not None:
                if writer is None:
                    height, width = output_frame.shape[:2]

                    writer = cv2.VideoWriter(
                        str(save_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise RuntimeError(
                            f"Could not create output video: {save_path}"
                        )

                writer.write(output_frame)

            cv2.imshow("posture confidence (q to quit)", output_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopping live analysis...")

    finally:
        cap.release()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

        session.close()

    print(json.dumps(session.summary(), indent=2))


if __name__ == "__main__":
    main()
