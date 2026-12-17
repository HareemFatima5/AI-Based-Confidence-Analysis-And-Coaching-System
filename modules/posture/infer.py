
import json
import os
import shutil
import subprocess
import time

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import resolve, model_dir
from extract import detect_video, create_landmarker, shoulders_ok
from features import (
    NOSE, L_EYE, R_EYE,
    L_SHOULDER, R_SHOULDER,
    L_WRIST, R_WRIST,
    L_HIP, R_HIP
)
from window_features import make_windows, window_feature_row
from fusion import to_fusion_format


CLASS_COLORS_BGR = {
    "Low": (60, 60, 230),
    "Neutral": (0, 190, 255),
    "Confident": (60, 180, 60)
}

LINES = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (NOSE, L_EYE),
    (NOSE, R_EYE),
    (L_SHOULDER, L_WRIST),
    (R_SHOULDER, R_WRIST)
]

POINTS = [
    NOSE, L_EYE, R_EYE,
    L_SHOULDER, R_SHOULDER,
    L_HIP, R_HIP,
    L_WRIST, R_WRIST
]


def shoulder_threshold(cfg):
    return float(
        cfg.get(
            "shoulder_visibility_threshold",
            cfg.get("hip_visibility_threshold", 0.5)
        )
    )


class Models:
    def __init__(self, cfg, own_dir=None, cd_dir=None):
        self.cfg = cfg

        cd_dir = cd_dir or model_dir(cfg)
        self.cd_model = None
        self.cd_features = None

        cd_model_path = os.path.join(cd_dir, "model.joblib")
        cd_meta_path = os.path.join(cd_dir, "model_meta.json")

        if os.path.exists(cd_model_path):
            if not os.path.exists(cd_meta_path):
                raise FileNotFoundError(
                    f"ConfiDetect model metadata is missing: {cd_meta_path}"
                )

            self.cd_model = joblib.load(cd_model_path)

            with open(cd_meta_path, "r", encoding="utf-8") as f:
                self.cd_features = json.load(f)["features"]

        own_dir = own_dir or resolve(cfg, cfg["own"]["model_dir"])

        self.own = None
        self.own_meta = None

        own_model_path = os.path.join(own_dir, "model.joblib")
        own_meta_path = os.path.join(own_dir, "model_meta.json")

        if os.path.exists(own_model_path):
            if not os.path.exists(own_meta_path):
                raise FileNotFoundError(
                    f"Own-model metadata is missing: {own_meta_path}"
                )

            self.own = joblib.load(own_model_path)

            with open(own_meta_path, "r", encoding="utf-8") as f:
                self.own_meta = json.load(f)

            if "features" not in self.own_meta:
                raise ValueError("Own-model metadata does not contain 'features'.")

            if "classes" not in self.own_meta:
                raise ValueError("Own-model metadata does not contain 'classes'.")

    @property
    def classes(self):
        if self.own_meta is None:
            return []

        return list(self.own_meta["classes"])

    def own_probs(self, feat_df):
        if self.own is None or len(feat_df) == 0:
            return None

        features = self.own_meta["features"]

        missing = [c for c in features if c not in feat_df.columns]
        if missing:
            raise ValueError(
                "The input features do not match the saved model. "
                f"Missing features: {missing}"
            )

        X = feat_df[features].values
        raw_probs = np.asarray(self.own.predict_proba(X), dtype=float)

        model_classes = list(self.own.classes_)
        target_classes = self.classes

        if raw_probs.ndim != 2 or raw_probs.shape[1] != len(model_classes):
            raise ValueError("The model returned an unexpected probability shape.")

        aligned = np.zeros(
            (len(feat_df), len(target_classes)),
            dtype=float
        )

        for j, class_name in enumerate(model_classes):
            if class_name in target_classes:
                target_index = target_classes.index(class_name)
                aligned[:, target_index] = raw_probs[:, j]

        columns = ["p_" + c for c in target_classes]

        return pd.DataFrame(
            aligned,
            columns=columns,
            index=feat_df.index
        )

    def cd_label(self, row):
        required = (
            "cd_p_low",
            "cd_p_neutral",
            "cd_p_confident"
        )

        if any(
            k not in row or pd.isna(row.get(k))
            for k in required
        ):
            return None, {}

        probabilities = {
            "Low": float(row["cd_p_low"]),
            "Neutral": float(row["cd_p_neutral"]),
            "Confident": float(row["cd_p_confident"])
        }

        label = max(probabilities, key=probabilities.get)

        return label, probabilities


def predict_timeline(rows, models):
    df = pd.DataFrame(rows)

    if df.empty:
        return df

    if "valid" not in df.columns:
        raise ValueError("Window data does not contain the 'valid' column.")

    valid = df["valid"].fillna(False).astype(bool)

    if models.own is not None and valid.any():
        probabilities = models.own_probs(df.loc[valid])

        for column in probabilities.columns:
            df.loc[valid, column] = probabilities[column]

        probability_columns = ["p_" + c for c in models.classes]

        df.loc[valid, "label"] = (
            df.loc[valid, probability_columns]
            .idxmax(axis=1)
            .str.replace("p_", "", regex=False)
        )

    return df


def summarize(df, models, diar_info=None):
    summary = {
        "n_windows": int(len(df)),
        "n_valid_windows": int(df["valid"].fillna(False).astype(bool).sum())
        if len(df) and "valid" in df.columns else 0
    }

    valid = (
        df[df["valid"].fillna(False).astype(bool)]
        if len(df) and "valid" in df.columns
        else df.iloc[0:0]
    )

    if len(valid) and models.own is not None:
        probability_columns = [
            "p_" + c for c in models.classes
            if "p_" + c in valid.columns
        ]

        if probability_columns:
            mean_probabilities = valid[probability_columns].mean()

            summary["overall_label"] = (
                mean_probabilities.idxmax().replace("p_", "", 1)
            )

            summary["overall_probabilities"] = {
                c.replace("p_", "", 1): round(float(mean_probabilities[c]), 4)
                for c in probability_columns
            }

            if "label" in valid.columns:
                summary["share_of_windows"] = {
                    str(k): round(float(v), 3)
                    for k, v in valid["label"].value_counts(
                        normalize=True
                    ).items()
                }

    cd_columns = [
        "cd_p_low",
        "cd_p_neutral",
        "cd_p_confident"
    ]

    if len(valid) and all(c in valid.columns for c in cd_columns):
        cd_means = valid[cd_columns].mean()

        if cd_means.notna().all():
            cd_probabilities = {
                "Low": float(cd_means["cd_p_low"]),
                "Neutral": float(cd_means["cd_p_neutral"]),
                "Confident": float(cd_means["cd_p_confident"])
            }

            summary["confidetect_view"] = {
                "label": max(cd_probabilities, key=cd_probabilities.get),
                "probabilities": {
                    k: round(v, 4)
                    for k, v in cd_probabilities.items()
                }
            }

    if diar_info:
        summary["speakers"] = diar_info

    if summary["n_valid_windows"] == 0:
        summary["message"] = (
            "No window had enough visible upper body. "
            "Check framing, lighting and that the person is in view."
        )

    return summary


def plot_timeline(df, models, path, title, intervals=None):
    valid = (
        df[df["valid"].fillna(False).astype(bool)]
        if len(df) and "valid" in df.columns
        else df
    )

    own_available = (
        models.own is not None
        and all("p_" + c in valid.columns for c in models.classes)
    )

    cd_columns = [
        "cd_p_low",
        "cd_p_neutral",
        "cd_p_confident"
    ]

    cd_available = all(c in valid.columns for c in cd_columns)

    if not own_available and not cd_available:
        return

    panel_count = int(own_available) + int(cd_available)

    fig, axes = plt.subplots(
        panel_count,
        1,
        figsize=(11, 5.2 if panel_count == 2 else 3.5),
        sharex=True
    )

    axes = np.atleast_1d(axes)

    colors = {
        "Low": "tab:red",
        "Neutral": "tab:orange",
        "Confident": "tab:green"
    }

    panel_index = 0

    if own_available:
        ax = axes[panel_index]
        mid = (valid["w_start"] + valid["w_end"]) / 2

        for class_name in models.classes:
            ax.plot(
                mid,
                valid["p_" + class_name],
                marker="o",
                markersize=3,
                label=class_name,
                color=colors.get(class_name)
            )

        ax.set_ylim(0, 1)
        ax.set_ylabel("Own model")
        ax.legend(ncol=3, fontsize=8, loc="upper right")
        ax.set_title(title)

        panel_index += 1

    if cd_available:
        ax = axes[panel_index]
        mid = (valid["w_start"] + valid["w_end"]) / 2

        for class_name, column in (
            ("Low", "cd_p_low"),
            ("Neutral", "cd_p_neutral"),
            ("Confident", "cd_p_confident")
        ):
            ax.plot(
                mid,
                valid[column],
                linestyle="--",
                marker="o",
                markersize=3,
                label=class_name,
                color=colors[class_name]
            )

        ax.set_ylim(0, 1)
        ax.set_ylabel("ConfiDetect model")
        ax.legend(ncol=3, fontsize=8, loc="upper right")

        if not own_available:
            ax.set_title(title)

    axes[-1].set_xlabel("Seconds")

    if intervals:
        for ax in axes:
            for start, end in intervals:
                ax.axvspan(
                    start,
                    end,
                    color="tab:blue",
                    alpha=0.07
                )

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_pose(frame, lm, color=(255, 255, 255)):
    if lm is None:
        return frame

    height, width = frame.shape[:2]

    for a, b in LINES:
        pa = lm[a]
        pb = lm[b]

        if (
            np.isfinite(pa[:2]).all()
            and np.isfinite(pb[:2]).all()
            and pa[3] > 0.3
            and pb[3] > 0.3
        ):
            point_a = (
                int(pa[0] * width),
                int(pa[1] * height)
            )

            point_b = (
                int(pb[0] * width),
                int(pb[1] * height)
            )

            cv2.line(frame, point_a, point_b, color, 2)

    for index in POINTS:
        point = lm[index]

        if np.isfinite(point[:2]).all() and point[3] > 0.3:
            center = (
                int(point[0] * width),
                int(point[1] * height)
            )

            cv2.circle(
                frame,
                center,
                4,
                (0, 255, 255),
                -1
            )

    return frame


def put_lines(frame, lines, color):
    y = 24

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 12 + 24 * len(lines)),
        (0, 0, 0),
        -1
    )

    for line in lines:
        cv2.putText(
            frame,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

        y += 24

    return frame


def status_lines(label, probs, cd_label, cd_probs, extra=None):
    lines = []

    if label:
        lines.append(
            f"own model: {label}  "
            + " ".join(
                f"{k[:1]}{v:.2f}"
                for k, v in probs.items()
            )
        )
    else:
        lines.append("own model: collecting...")

    if cd_label:
        lines.append(
            f"ConfiDetect: {cd_label}  "
            + " ".join(
                f"{k[:1]}{v:.2f}"
                for k, v in cd_probs.items()
            )
        )

    if extra:
        lines.append(extra)

    return lines


def to_h264(src, original=None):
    exe = shutil.which("ffmpeg")

    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return src

    dst = os.path.splitext(src)[0] + "_h264.mp4"

    command = [
        exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        src
    ]

    if original:
        command += [
            "-i",
            original,
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-shortest"
        ]

    command += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        dst
    ]

    try:
        subprocess.run(
            command,
            check=True,
            timeout=1800
        )

        os.replace(dst, src)

    except Exception:
        if os.path.exists(dst):
            os.remove(dst)

    return src


def render_annotated(
    video_path,
    times,
    lms,
    det,
    timeline,
    path,
    models,
    max_w=720
):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(1.0, max_w / max(width, 1))

    output_width = max(2, int(width * scale) // 2 * 2)
    output_height = max(2, int(height * scale) // 2 * 2)

    size = (output_width, output_height)

    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create annotated video: {path}")

    valid = (
        timeline[timeline["valid"].fillna(False).astype(bool)]
        if len(timeline) and "valid" in timeline.columns
        else timeline
    )

    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            current_time = frame_index / fps
            frame_index += 1

            frame = cv2.resize(frame, size)

            pose_index = (
                int(np.searchsorted(times, current_time, side="right")) - 1
            )

            if (
                pose_index >= 0
                and pose_index < len(det)
                and det[pose_index]
            ):
                draw_pose(frame, lms[pose_index])

            color = (255, 255, 255)
            lines = ["waiting for first window..."]

            if len(valid):
                completed = valid[
                    valid["w_end"] <= current_time + 1e-6
                ]

                row = completed.iloc[-1] if len(completed) else None

                if row is not None:
                    label = (
                        row.get("label")
                        if models.own is not None
                        else None
                    )

                    probabilities = {}

                    if models.own is not None:
                        probabilities = {
                            c: float(row["p_" + c])
                            for c in models.classes
                            if "p_" + c in row.index
                        }

                    cd_label, cd_probabilities = models.cd_label(row)

                    color = CLASS_COLORS_BGR.get(
                        label or cd_label,
                        (255, 255, 255)
                    )

                    lines = status_lines(
                        label,
                        probabilities,
                        cd_label,
                        cd_probabilities,
                        f"window {row['w_start']:.0f}-{row['w_end']:.0f}s"
                    )

            put_lines(frame, lines, color)
            writer.write(frame)

    finally:
        cap.release()
        writer.release()

    return to_h264(path, video_path)


def analyze_video(
    video_path,
    models,
    cfg,
    out_dir,
    diarize=False,
    participant_speaks="more",
    force_speakers=None,
    device="cpu",
    annotate=True,
    progress=None,
    participant_id=None
):
    os.makedirs(out_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(video_path))[0]
    say = progress or (lambda frac, msg: None)

    say(0.05, "finding the body in every frame")

    times, lms, det, meta = detect_video(video_path, cfg)

    intervals = None
    diar_info = None

    if diarize:
        say(0.45, "separating voices")

        from speakers import Embedder, participant_intervals

        embedder = Embedder(device)

        try:
            result = participant_intervals(
                video_path,
                cfg,
                embedder,
                participant_speaks,
                force_speakers
            )

            intervals = result["intervals"]
            diar_info = result["info"]

        finally:
            if hasattr(embedder, "close"):
                embedder.close()

    say(0.6, "scoring windows")

    rows = make_windows(
        times,
        lms,
        det,
        intervals,
        cfg,
        models.cd_model,
        models.cd_features
    )

    timeline = predict_timeline(rows, models)

    result = {
        "video": video_path,
        "duration_s": float(meta["duration_s"]),
        "pose_detect_rate": (
            float(det.mean()) if len(det) else 0.0
        )
    }

    result["summary"] = summarize(
        timeline,
        models,
        diar_info
    )

    paths = {}

    paths["timeline_csv"] = os.path.join(
        out_dir,
        base + "_timeline.csv"
    )

    timeline.to_csv(
        paths["timeline_csv"],
        index=False
    )

    if len(timeline):
        paths["fusion_csv"] = os.path.join(
            out_dir,
            base + "_fusion.csv"
        )

        fusion_df = to_fusion_format(
            timeline,
            participant_id or base.split("_")[0],
            base,
            cfg
        )

        fusion_df.to_csv(
            paths["fusion_csv"],
            index=False
        )

    if len(timeline) and timeline["valid"].fillna(False).any():
        paths["plot_png"] = os.path.join(
            out_dir,
            base + "_timeline.png"
        )

        plot_timeline(
            timeline,
            models,
            paths["plot_png"],
            base,
            intervals
        )

    if annotate and len(timeline):
        say(0.75, "drawing the annotated video")

        paths["annotated_mp4"] = render_annotated(
            video_path,
            times,
            lms,
            det,
            timeline,
            os.path.join(out_dir, base + "_annotated.mp4"),
            models
        )

    result["files"] = paths

    paths["summary_json"] = os.path.join(
        out_dir,
        base + "_summary.json"
    )

    with open(paths["summary_json"], "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            indent=2,
            default=float
        )

    say(1.0, "done")

    return result, timeline


class LiveSession:
    def __init__(self, models, cfg):
        import mediapipe as mp

        self.mp = mp
        self.models = models
        self.cfg = cfg

        self.landmarker = create_landmarker(cfg, False)

        self.t0 = time.monotonic()
        self.last_ts = -1
        self.last_append = -1e9
        self.last_pred = -1e9

        self.buf_t = []
        self.buf_lm = []

        self.state = {
            "label": None,
            "probs": {},
            "cd_label": None,
            "cd_probs": {},
            "msg": "collecting..."
        }

        self.history = []

    def process(self, frame_rgb):
        now = time.monotonic() - self.t0

        timestamp_ms = int(now * 1000)

        if timestamp_ms <= self.last_ts:
            timestamp_ms = self.last_ts + 1

        self.last_ts = timestamp_ms

        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_rgb)
        )

        result = self.landmarker.detect_for_video(
            image,
            timestamp_ms
        )

        landmarks = None

        if result.pose_landmarks and len(result.pose_landmarks[0]) >= 33:
            landmarks = np.array(
                [
                    [p.x, p.y, p.z, p.visibility]
                    for p in result.pose_landmarks[0]
                ],
                dtype=float
            )

        fps = float(self.cfg["analysis_fps"])
        threshold = shoulder_threshold(self.cfg)

        if (
            landmarks is not None
            and shoulders_ok(landmarks[None], threshold)[0]
            and now - self.last_append >= (1.0 / fps) - 1e-3
        ):
            self.buf_t.append(now)
            self.buf_lm.append(landmarks)
            self.last_append = now

        window_seconds = float(self.cfg["own"]["window_s"])

        while (
            self.buf_t
            and now - self.buf_t[0] > window_seconds
        ):
            self.buf_t.pop(0)
            self.buf_lm.pop(0)

        live_cfg = self.cfg["live"]

        if now - self.last_pred >= live_cfg["predict_every_s"]:
            self.last_pred = now
            self._predict(now)

        return landmarks, dict(self.state)

    def _predict(self, now):
        span = (
            self.buf_t[-1] - self.buf_t[0]
            if len(self.buf_t) > 1
            else 0.0
        )

        minimum_frames = int(self.cfg["own"]["min_window_frames"])
        minimum_buffer = float(self.cfg["live"]["min_buffer_s"])

        if (
            len(self.buf_t) < minimum_frames
            or span < minimum_buffer
        ):
            self.state["msg"] = (
                f"collecting... {span:.0f}s of "
                f"{minimum_buffer:.0f}s needed (stay in view)"
            )
            return

        times = np.asarray(self.buf_t, dtype=float)
        landmarks = np.asarray(self.buf_lm, dtype=float)

        row = window_feature_row(
            times,
            landmarks,
            self.cfg,
            self.models.cd_model,
            self.models.cd_features
        )

        cd_label, cd_probabilities = self.models.cd_label(row)

        self.state.update({
            "cd_label": cd_label,
            "cd_probs": cd_probabilities,
            "msg": f"last {span:.0f}s"
        })

        if self.models.own is not None:
            feature_df = pd.DataFrame([row])
            probabilities = self.models.own_probs(feature_df).iloc[0]

            probability_dict = {
                column.replace("p_", "", 1): float(value)
                for column, value in probabilities.items()
            }

            label = max(
                probability_dict,
                key=probability_dict.get
            )

            self.state.update({
                "label": label,
                "probs": probability_dict
            })

            self.history.append({
                "t": now,
                "label": label,
                **probability_dict
            })

    def annotate(self, frame_bgr, landmarks):
        draw_pose(frame_bgr, landmarks)

        state = self.state

        color = CLASS_COLORS_BGR.get(
            state["label"] or state["cd_label"],
            (255, 255, 255)
        )

        return put_lines(
            frame_bgr,
            status_lines(
                state["label"],
                state["probs"],
                state["cd_label"],
                state["cd_probs"],
                state["msg"]
            ),
            color
        )

    def summary(self):
        if not self.history:
            return {}

        history_df = pd.DataFrame(self.history)

        probability_columns = [
            c for c in history_df.columns
            if c not in ("t", "label")
        ]

        if not probability_columns:
            return {}

        mean_probabilities = history_df[probability_columns].mean()

        return {
            "overall_label": (
                mean_probabilities.idxmax()
            ),
            "mean_probabilities": {
                c: round(float(mean_probabilities[c]), 3)
                for c in probability_columns
            },
            "predictions": int(len(history_df))
        }

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
