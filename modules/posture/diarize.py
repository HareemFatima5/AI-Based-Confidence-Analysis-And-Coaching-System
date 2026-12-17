
import numpy as np


def split_windows(speech, win_s=3.0, min_s=1.0):
    if win_s <= 0 or min_s < 0:
        raise ValueError(
            "win_s must be positive and min_s cannot be negative."
        )

    output = []

    for interval in speech:
        if len(interval) != 2:
            continue

        start, end = map(float, interval)

        if not np.isfinite([start, end]).all():
            continue

        if end <= start:
            continue

        current = start

        while end - current > 1e-9:
            window_end = min(current + win_s, end)
            length = window_end - current

            if length < min_s:
                if (
                    output
                    and abs(output[-1][1] - current) < 1e-9
                ):
                    output[-1] = (
                        output[-1][0],
                        window_end
                    )
                elif length >= 0.5:
                    output.append((current, window_end))

                break

            output.append((current, window_end))
            current = window_end

    return output


def cluster_two(emb, min_share=0.08, seed=42):
    emb = np.asarray(emb, dtype=float)

    if emb.ndim != 2:
        raise ValueError(
            "Speaker embeddings must be a 2D array."
        )

    if not 0 <= min_share <= 0.5:
        raise ValueError(
            "min_share must be between 0 and 0.5."
        )

    if len(emb) == 0:
        return np.array([], dtype=int)

    if len(emb) == 1:
        return np.zeros(1, dtype=int)

    if not np.isfinite(emb).all():
        raise ValueError(
            "Speaker embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        emb,
        axis=1,
        keepdims=True
    )

    emb = emb / np.maximum(norms, 1e-9)

    from sklearn.cluster import KMeans, SpectralClustering

    labels = KMeans(
        n_clusters=2,
        n_init=20,
        random_state=seed
    ).fit_predict(emb)

    share = min(
        np.mean(labels == 0),
        np.mean(labels == 1)
    )

    if share < min_share and len(emb) >= 6:
        neighbors = min(10, len(emb) - 1)

        try:
            alternative = SpectralClustering(
                n_clusters=2,
                affinity="nearest_neighbors",
                n_neighbors=neighbors,
                random_state=seed
            ).fit_predict(emb)

            alternative_share = min(
                np.mean(alternative == 0),
                np.mean(alternative == 1)
            )

            if alternative_share > share:
                labels = alternative

        except Exception:
            pass

    return np.asarray(labels, dtype=int)


def smooth_labels(labels, k=5):
    labels = np.asarray(labels, dtype=int)

    if labels.ndim != 1:
        raise ValueError(
            "Speaker labels must be one-dimensional."
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(
            "Speaker labels must contain only 0 and 1."
        )

    if k < 1:
        raise ValueError("k must be at least 1.")

    output = labels.copy()
    half = k // 2

    for i in range(len(labels)):
        start = max(0, i - half)
        end = min(len(labels), i + half + 1)

        counts = np.bincount(
            labels[start:end],
            minlength=2
        )

        if counts[0] != counts[1]:
            output[i] = int(counts.argmax())

    return output


def absorb_short_turns(turns, min_s=2.5, gap_s=3.0):
    if min_s < 0 or gap_s < 0:
        raise ValueError(
            "min_s and gap_s cannot be negative."
        )

    turns = [dict(turn) for turn in turns]

    for turn in turns:
        if not all(
            key in turn
            for key in ("start", "end", "speaker")
        ):
            raise ValueError(
                "Every turn needs start, end and speaker."
            )

        turn["start"] = float(turn["start"])
        turn["end"] = float(turn["end"])

        if (
            not np.isfinite([
                turn["start"],
                turn["end"]
            ]).all()
            or turn["end"] < turn["start"]
        ):
            raise ValueError(
                "Invalid turn boundaries."
            )

    turns.sort(
        key=lambda turn: turn["start"]
    )

    changed = True

    while changed:
        changed = False

        for i in range(1, len(turns) - 1):
            current = turns[i]
            previous = turns[i - 1]
            following = turns[i + 1]

            short_turn = (
                current["end"] - current["start"] < min_s
            )

            same_outer_speaker = (
                previous["speaker"] == following["speaker"]
            )

            nearby = (
                following["start"] - previous["end"]
                <= min_s + gap_s
            )

            if short_turn and same_outer_speaker and nearby:
                previous["end"] = max(
                    previous["end"],
                    following["end"]
                )

                del turns[i:i + 2]

                changed = True
                break

    return turns


def pick_interviewer(windows, labels):
    if len(windows) != len(labels):
        raise ValueError(
            "The number of windows and speaker labels must match."
        )

    if len(labels) == 0:
        raise ValueError(
            "No speaker labels are available."
        )

    durations = {}

    for (start, end), label in zip(windows, labels):
        duration = float(end) - float(start)

        if duration <= 0:
            continue

        durations[label] = (
            durations.get(label, 0.0) + duration
        )

    if not durations:
        raise ValueError(
            "No valid speaker durations found."
        )

    return min(
        durations,
        key=durations.get
    )


def merge_turns(windows, labels, gap_s=2.0):
    if gap_s < 0:
        raise ValueError(
            "gap_s cannot be negative."
        )

    if len(windows) != len(labels):
        raise ValueError(
            "The number of windows and speaker labels must match."
        )

    turns = []

    for (start, end), label in zip(windows, labels):
        start = float(start)
        end = float(end)

        if not np.isfinite([start, end]).all():
            continue

        if end <= start:
            continue

        if (
            turns
            and turns[-1]["speaker"] == label
            and start - turns[-1]["end"] <= gap_s
        ):
            turns[-1]["end"] = max(
                turns[-1]["end"],
                end
            )

        else:
            turns.append({
                "speaker": int(label),
                "start": start,
                "end": end
            })

    return turns
