
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT
from diarize import (
    split_windows,
    cluster_two,
    smooth_labels,
    merge_turns,
    absorb_short_turns,
)

SR = 16000


class Embedder:
    def __init__(self, device="cpu"):
        import torch

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier

        from speechbrain.utils.fetching import LocalStrategy

        self.torch = torch
        self.device = device

        self.clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=os.path.join(ROOT, "models", "spkrec-ecapa"),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )

    def embed(self, audio, windows):
        out = []

        for s, e in windows:
            start = int(s * SR)
            end = int(e * SR)

            segment = audio[start:end]

            if len(segment) == 0:
                continue

            wav = (
                self.torch.tensor(segment, dtype=self.torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )

            with self.torch.no_grad():
                v = self.clf.encode_batch(wav).squeeze().cpu().numpy()

            v = v / (np.linalg.norm(v) + 1e-9)
            out.append(v)

        if not out:
            return np.empty((0, 0))

        return np.asarray(out)


def merge_intervals(intervals, gap):
    out = []

    for s, e in sorted(intervals):
        s = float(s)
        e = float(e)

        if e <= s:
            continue

        if out and s - out[-1][1] <= gap:
            out[-1] = (
                out[-1][0],
                max(out[-1][1], e),
            )
        else:
            out.append((s, e))

    return out


def speech_windows(audio, window_s=2.0):
    from faster_whisper.vad import (
        get_speech_timestamps,
        VadOptions,
    )

    ts = get_speech_timestamps(
        audio,
        VadOptions(
            min_silence_duration_ms=300,
            speech_pad_ms=100,
        ),
    )

    speech = [
        (t["start"] / SR, t["end"] / SR)
        for t in ts
    ]

    windows = split_windows(
        speech,
        win_s=window_s,
        min_win_s=window_s / 2,
    )

    return speech, windows


def participant_intervals(
    video_path,
    cfg,
    embedder,
    participant_speaks="more",
    force_speakers=None,
    smooth=5,
    window_s=2.0,
):
    info = {
        "n_speakers": 1,
        "similarity": None,
        "participant_speaks": participant_speaks,
        "note": "",
    }

    try:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(
            video_path,
            sampling_rate=SR,
        )

    except Exception as e:
        info["note"] = (
            f"audio decoding failed ({type(e).__name__}); "
            "using all frames"
        )

        return {
            "intervals": None,
            "turns": [],
            "info": info,
            "duration_s": None,
        }

    duration = len(audio) / SR
    info["duration_s"] = duration

    if duration < 1.0:
        info["note"] = "audio too short; using all frames"

        return {
            "intervals": None,
            "turns": [],
            "info": info,
            "duration_s": duration,
        }

    speech, windows = speech_windows(
        audio,
        window_s=window_s,
    )

    if len(windows) < 2:
        info["note"] = "insufficient speech; using all frames"

        return {
            "intervals": None,
            "turns": [],
            "info": info,
            "duration_s": duration,
        }

    emb = embedder.embed(audio, windows)

    if len(emb) < 2:
        info["note"] = "insufficient speaker embeddings; using all frames"

        return {
            "intervals": None,
            "turns": [],
            "info": info,
            "duration_s": duration,
        }

    labels = cluster_two(emb)

    sim = None

    if len(set(labels.tolist())) == 2:
        c0 = emb[labels == 0].mean(axis=0)
        c1 = emb[labels == 1].mean(axis=0)

        sim = float(
            np.dot(c0, c1)
            / (
                np.linalg.norm(c0)
                * np.linalg.norm(c1)
                + 1e-9
            )
        )

    info["similarity"] = sim

    threshold = cfg["own"]["speaker_sim_threshold"]

    single = (
        force_speakers == 1
        or (
            force_speakers is None
            and (sim is None or sim >= threshold)
        )
    )

    if single:
        info["n_speakers"] = 1

        intervals = merge_intervals(
            speech,
            gap=1.5,
        )

        turns = [
            {
                "speaker": 0,
                "start": s,
                "end": e,
                "role": "participant",
            }
            for s, e in intervals
        ]

        return {
            "intervals": intervals,
            "turns": turns,
            "info": info,
            "duration_s": duration,
        }

    info["n_speakers"] = 2

    if smooth and smooth > 1:
        labels = smooth_labels(labels, smooth)

    turns = absorb_short_turns(
        merge_turns(windows, labels)
    )

    speaker_seconds = {}

    for turn in turns:
        speaker = turn["speaker"]

        speaker_seconds[speaker] = (
            speaker_seconds.get(speaker, 0.0)
            + turn["end"]
            - turn["start"]
        )

    if len(speaker_seconds) < 2:
        info["note"] = (
            "only one speaker remained after clustering; "
            "using detected speech intervals"
        )

        intervals = merge_intervals(speech, gap=1.5)

        return {
            "intervals": intervals,
            "turns": turns,
            "info": info,
            "duration_s": duration,
        }

    if participant_speaks == "less":
        participant = min(
            speaker_seconds,
            key=speaker_seconds.get,
        )

    elif participant_speaks == "first":
        participant = turns[0]["speaker"]

    else:
        participant = max(
            speaker_seconds,
            key=speaker_seconds.get,
        )

    for turn in turns:
        turn["role"] = (
            "participant"
            if turn["speaker"] == participant
            else "other"
        )

    info["speaker_seconds"] = {
        str(k): round(v, 1)
        for k, v in speaker_seconds.items()
    }

    intervals = merge_intervals(
        [
            (turn["start"], turn["end"])
            for turn in turns
            if turn["speaker"] == participant
        ],
        gap=1.5,
    )

    return {
        "intervals": intervals,
        "turns": turns,
        "info": info,
        "duration_s": duration,
    }


def plot_turns(turns, duration, path, title):
    fig, ax = plt.subplots(figsize=(12, 2.4))

    for turn in turns:
        y = (
            0
            if turn.get("role") == "participant"
            else 1
        )

        ax.barh(
            y,
            turn["end"] - turn["start"],
            left=turn["start"],
            height=0.7,
            color=(
                "tab:blue"
                if y == 0
                else "tab:orange"
            ),
        )

    ax.set_yticks([0, 1])

    ax.set_yticklabels([
        "participant (analysed)",
        "other voice",
    ])

    if duration:
        ax.set_xlim(0, duration)

    ax.set_xlabel("seconds")
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
