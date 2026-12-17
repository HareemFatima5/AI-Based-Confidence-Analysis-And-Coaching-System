
import os
import zipfile
from pathlib import Path

from common import load_config, resolve


def main():
    cfg = load_config()

    here = Path(__file__).resolve().parent
    dest = here / "posture_bundle.zip"
    temp_dest = here / "posture_bundle.tmp.zip"

    code_files = [
        "common.py",
        "features.py",
        "extract.py",
        "window_features.py",
        "infer.py",
        "own_models.py",
        "own_training.py",
        "diarize.py",
        "speakers.py",
        "labels_logic.py",
        "config.yaml",
        "15_predict_video.py",
        "16_live_webcam.py",
        "17_app.py"
    ]

    required_files = [
        "common.py",
        "features.py",
        "extract.py",
        "window_features.py",
        "infer.py",
        "own_models.py",
        "config.yaml",
        "15_predict_video.py",
        "16_live_webcam.py",
        "17_app.py"
    ]

    missing_required = []

    for filename in required_files:
        if not (here / filename).is_file():
            missing_required.append(filename)

    if missing_required:
        print("ERROR: Required files are missing:")

        for filename in missing_required:
            print(" -", filename)

        raise SystemExit("Bundle was not created.")

    shared_requirements = here.parent.parent / "requirements.txt"
    if not shared_requirements.is_file():
        raise SystemExit(f"Shared project requirements not found: {shared_requirements}")

    files_to_add = {}

    def add_file(source, archive_path):
        source = Path(source)

        if not source.is_file():
            return

        archive_path = str(archive_path).replace("\\", "/")

        if archive_path not in files_to_add:
            files_to_add[archive_path] = source

    # Add Python files and configuration.
    for filename in code_files:
        source = here / filename

        if source.is_file():
            add_file(source, Path("posture") / filename)
        else:
            print("Optional file missing:", filename)

    # The repository has one dependency source of truth. Include a copy in the
    # generated standalone bundle for convenience.
    add_file(shared_requirements, Path("posture") / "requirements.txt")

    # Add the ConfiDetect model.
    model_directories = [
        cfg["paths"]["models"],
        cfg["own"]["model_dir"],
        cfg["own"].get(
            "model_dir_confidetect_based",
            cfg["own"]["model_dir"]
        )
    ]

    processed_directories = set()

    for directory in model_directories:
        model_dir = Path(resolve(cfg, directory)).resolve()

        if str(model_dir) in processed_directories:
            continue

        processed_directories.add(str(model_dir))

        if not model_dir.is_dir():
            print("Missing model folder:", model_dir)
            continue

        for root, dirs, filenames in os.walk(model_dir):
            dirs.sort()
            filenames.sort()

            for filename in filenames:
                source = Path(root) / filename

                relative_path = source.relative_to(here)

                add_file(
                    source,
                    Path("posture") / relative_path
                )

    # Add the MediaPipe pose model.
    pose_model = cfg.get("pose_model_path")

    if pose_model:
        pose_path = Path(resolve(cfg, pose_model))

        if pose_path.is_file():
            add_file(
                pose_path,
                Path("posture") / pose_model
            )
        else:
            print("WARNING: MediaPipe pose model is missing:", pose_path)

    # Create the ZIP.
    if temp_dest.exists():
        temp_dest.unlink()

    try:
        with zipfile.ZipFile(
            temp_dest,
            "w",
            compression=zipfile.ZIP_DEFLATED
        ) as bundle:

            for archive_path, source in sorted(files_to_add.items()):
                bundle.write(source, archive_path)

        os.replace(temp_dest, dest)

    except Exception:
        if temp_dest.exists():
            temp_dest.unlink()
        raise

    size_mb = dest.stat().st_size / 1_000_000

    print()
    print("Bundle created successfully.")
    print("Location:", dest)
    print("Size:", round(size_mb, 2), "MB")
    print("Files included:", len(files_to_add))

    print()
    print("Bundle contents:")

    for archive_path in sorted(files_to_add):
        print(" -", archive_path)


if __name__ == "__main__":
    main()
