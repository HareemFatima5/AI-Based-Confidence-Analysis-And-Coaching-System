
import argparse
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import cv2

GRADIO_TEMP_DIR = os.path.join(
    tempfile.gettempdir(),
    "posture_gradio"
)

os.makedirs(GRADIO_TEMP_DIR, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = GRADIO_TEMP_DIR

import gradio as gr

from common import load_config, out_dir
from infer import Models, LiveSession, analyze_video


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--share", action="store_true")
ap.add_argument("--own-model", default=None)
args = ap.parse_args()


cfg = load_config()
models = Models(cfg, args.own_model)

sessions = {}
session_lock = threading.Lock()


def choose_device():
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"

    except Exception:
        pass

    return "cpu"


def get_video_path(video):
    if isinstance(video, dict):
        video = video.get("path") or video.get("video")

    if video is None:
        return None

    return str(video)


def get_session(key):
    with session_lock:
        if key not in sessions:
            sessions[key] = LiveSession(models, cfg)

        return sessions[key]


def remove_session(key):
    with session_lock:
        session = sessions.pop(key, None)

    if session is not None:
        try:
            summary = session.summary()

        except Exception as exc:
            summary = {
                "error": f"{type(exc).__name__}: {exc}"
            }

        try:
            session.close()

        except Exception:
            pass

        return summary

    return {}


def analyze(video, use_diarize, speaks, progress=gr.Progress()):
    if video is None:
        return (
            None,
            None,
            {"error": "Upload a video first."},
            None,
            None,
        )

    work_dir = None

    try:
        video_path = get_video_path(video)

        if not video_path:
            raise ValueError(
                "Could not obtain the uploaded video path."
            )

        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(
                "Uploaded video file was not found."
            )

        work_dir = tempfile.mkdtemp(
            prefix="posture_"
        )

        suffix = video_path.suffix or ".mp4"

        local_video = os.path.join(
            work_dir,
            "input_video" + suffix,
        )

        shutil.copy2(
            video_path,
            local_video,
        )

        device = choose_device()

        print("Analysis type: Whole interview")
        print("Inference device:", device)
        print("Speaker diarization:", bool(use_diarize))

        result, timeline = analyze_video(
            local_video,
            models,
            cfg,
            work_dir,
            bool(use_diarize),
            speaks,
            None,
            device,
            True,
            lambda fraction, message: progress(
                fraction,
                desc=message,
            ),
        )

        files = result.get("files", {})

        columns = [
            "w_start",
            "w_end",
            "valid",
            "label",
            "p_Low",
            "p_Neutral",
            "p_Confident",
            "cd_p_low",
            "cd_p_neutral",
            "cd_p_confident",
            "movement_speed",
            "head_motion",
        ]

        available_columns = [
            column
            for column in columns
            if column in timeline.columns
        ]

        if available_columns:
            display_table = timeline[
                available_columns
            ].round(3)

        else:
            display_table = timeline

        export_dir = os.path.join(
            tempfile.gettempdir(),
            "posture_exports",
            uuid.uuid4().hex,
        )

        os.makedirs(
            export_dir,
            exist_ok=True,
        )

        returned_files = {}

        export_keys = [
            "annotated_mp4",
            "plot_png",
            "fusion_csv",
            "timeline_csv",
            "summary_json",
        ]

        for key in export_keys:
            source = files.get(key)

            if source and os.path.isfile(source):
                destination = os.path.join(
                    export_dir,
                    os.path.basename(source),
                )

                shutil.copy2(
                    source,
                    destination,
                )

                returned_files[key] = destination

        exports = [
            returned_files[key]
            for key in (
                "fusion_csv",
                "timeline_csv",
                "summary_json",
            )
            if key in returned_files
        ]

        summary = result.get("summary", {})

        return (
            returned_files.get("annotated_mp4"),
            returned_files.get("plot_png"),
            summary,
            display_table,
            exports,
        )

    except Exception as exc:
        return (
            None,
            None,
            {
                "error": (
                    f"{type(exc).__name__}: {exc}"
                )
            },
            None,
            None,
        )

    finally:
        if work_dir and os.path.isdir(work_dir):
            shutil.rmtree(
                work_dir,
                ignore_errors=True,
            )


def live(frame, request: gr.Request):
    if frame is None:
        return None, "Waiting for camera."

    key = (
        request.session_hash
        if request is not None
        else "local"
    )

    try:
        session = get_session(key)

        bgr = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR,
        )

        landmarks, state = session.process(frame)

        output = session.annotate(
            bgr,
            landmarks,
        )

        message = state.get(
            "msg",
            "Processing",
        )

        label = state.get("label")
        probabilities = state.get("probs", {})

        if label:
            probability_text = "  ".join(
                f"{name}: {value:.2f}"
                for name, value in probabilities.items()
            )

            message = (
                f"{label}  {probability_text}  "
                f"({message})"
            )

        output_rgb = cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB,
        )

        return output_rgb, message

    except Exception as exc:
        return (
            None,
            f"{type(exc).__name__}: {exc}",
        )


def reset(request: gr.Request):
    key = (
        request.session_hash
        if request is not None
        else "local"
    )

    return remove_session(key)


with gr.Blocks(
    title="Whole Interview Confidence Analysis"
) as demo:

    gr.Markdown(
        "## Whole-interview posture analysis\n"
        "The system analyses the participant's complete interview "
        "recording and produces an overall result. "
        "Time windows are used internally to process the recording; "
        "they do not represent separate interview questions.\n\n"
        "This is posture-based analysis, not a psychological "
        "diagnosis or a definitive measurement of a person's confidence."
    )

    if models.own is None:
        gr.Markdown(
            "**Own model not found.** "
            "Only the available ConfiDetect output will be shown."
        )

    with gr.Tab("Upload complete interview"):

        with gr.Row():

            with gr.Column():
                video_input = gr.Video(
                    label="Complete interview video"
                )

                diarize_input = gr.Checkbox(
                    label=(
                        "Two voices in the video: "
                        "analyse only the participant "
                        "(requires SpeechBrain)"
                    ),
                    value=False,
                )

                speaks_input = gr.Dropdown(
                    ["more", "less", "first"],
                    value="more",
                    label="Participant is the voice that speaks",
                )

                analyze_button = gr.Button(
                    "Analyse complete interview",
                    variant="primary",
                )

            with gr.Column():
                video_output = gr.Video(
                    label="Annotated interview video"
                )

                plot_output = gr.Image(
                    label="Posture analysis timeline"
                )

        summary_output = gr.JSON(
            label="Overall interview summary"
        )

        table_output = gr.Dataframe(
            label="Internal time-window details"
        )

        files_output = gr.File(
            label="Download predictions and features",
            file_count="multiple",
        )

        analyze_button.click(
            analyze,
            inputs=[
                video_input,
                diarize_input,
                speaks_input,
            ],
            outputs=[
                video_output,
                plot_output,
                summary_output,
                table_output,
                files_output,
            ],
        )

    with gr.Tab("Live webcam"):

        with gr.Row():

            camera_input = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Camera",
                type="numpy",
            )

            camera_output = gr.Image(
                label="Live posture analysis"
            )

        status_output = gr.Textbox(
            label="Status"
        )

        live_summary = gr.JSON(
            label="Session summary"
        )

        stop_button = gr.Button(
            "End session and show summary"
        )

        camera_input.stream(
            live,
            inputs=[camera_input],
            outputs=[
                camera_output,
                status_output,
            ],
            stream_every=0.2,
            time_limit=900,
        )

        stop_button.click(
            reset,
            inputs=None,
            outputs=live_summary,
        )


demo.queue(
    default_concurrency_limit=2
)

demo.launch(
    server_name="127.0.0.1",
    server_port=args.port,
    share=args.share,
)
