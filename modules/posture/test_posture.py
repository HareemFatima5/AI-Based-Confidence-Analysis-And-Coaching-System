
import numpy as np
import pandas as pd
import pytest

from common import (
    load_config,
    wrap_angle_90,
    cohens_kappa,
    blocked_folds
)

from features import (
    segment_features,
    shoulder_tilt_deg,
    torso_lean_deg,
    upper_body_frame_features,
    L_SHOULDER,
    R_SHOULDER,
    L_HIP,
    R_HIP,
    NOSE,
    L_EYE,
    R_EYE
)

from extract import build_segment_rows

from diarize import (
    split_windows,
    cluster_two,
    pick_interviewer,
    merge_turns,
    smooth_labels,
    absorb_short_turns
)


cfg = load_config()
cfg["min_segment_s"] = 20
FPS = cfg["analysis_fps"]


def base_landmarks(n, hips=True):
    lm = np.zeros((n, 33, 4))
    lm[:, :, 3] = 1.0

    lm[:, L_SHOULDER, :2] = [0.6, 0.5]
    lm[:, R_SHOULDER, :2] = [0.4, 0.5]
    lm[:, NOSE, :2] = [0.5, 0.3]
    lm[:, L_EYE, :2] = [0.54, 0.28]
    lm[:, R_EYE, :2] = [0.46, 0.28]
    lm[:, L_HIP, :2] = [0.58, 0.9]
    lm[:, R_HIP, :2] = [0.42, 0.9]

    if not hips:
        lm[:, L_HIP, 3] = 0.0
        lm[:, R_HIP, 3] = 0.0

    return lm


def seg(lm, detected=None, expected=None):
    n = len(lm)
    t = np.arange(n) / FPS

    det = (
        np.ones(n, dtype=bool)
        if detected is None
        else detected
    )

    hip = (
        np.minimum(
            lm[:, L_HIP, 3],
            lm[:, R_HIP, 3]
        )
        >= cfg["hip_visibility_threshold"]
    )

    return segment_features(
        t,
        lm,
        det,
        hip,
        expected or n,
        cfg
    )


def test_wrap_angle():
    assert wrap_angle_90(176.0) == pytest.approx(-4.0)
    assert wrap_angle_90(-179.0) == pytest.approx(1.0)
    assert wrap_angle_90(45.0) == pytest.approx(45.0)
    assert wrap_angle_90(90.0) == pytest.approx(-90.0)


def test_shoulder_tilt_known():
    lm = base_landmarks(50)

    lm[:, L_SHOULDER, 1] = (
        0.5 + 0.2 * np.tan(np.radians(10))
    )

    assert np.allclose(
        shoulder_tilt_deg(lm),
        10.0,
        atol=1e-6
    )

    assert seg(lm)["shoulder_tilt_deg"] == pytest.approx(
        10.0,
        abs=1e-6
    )


def test_shoulder_tilt_swapped_sides_wraps():
    lm = base_landmarks(50)

    lm[:, L_SHOULDER, :2] = [0.4, 0.5]

    lm[:, R_SHOULDER, :2] = [
        0.6,
        0.5 + 0.2 * np.tan(np.radians(10))
    ]

    assert seg(lm)["shoulder_tilt_deg"] == pytest.approx(
        10.0,
        abs=1e-6
    )


def test_level_shoulders_zero_tilt_zero_instability():
    res = seg(base_landmarks(60))

    assert res["shoulder_tilt_deg"] == pytest.approx(
        0.0,
        abs=1e-9
    )

    assert res["shoulder_instability"] == pytest.approx(
        0.0,
        abs=1e-9
    )

    assert res["movement_speed"] == pytest.approx(
        0.0,
        abs=1e-9
    )


def test_movement_speed_known():
    n = 60
    lm = base_landmarks(n)

    shift = 0.02 * np.arange(n)

    for idx in (
        L_SHOULDER,
        R_SHOULDER,
        NOSE,
        L_EYE,
        R_EYE,
        L_HIP,
        R_HIP
    ):
        lm[:, idx, 0] += shift

    res = seg(lm)
    expected = 0.02 * FPS / 0.2

    assert res["movement_speed"] == pytest.approx(
        expected,
        rel=1e-6
    )


def test_head_height_ratio_known():
    res = seg(base_landmarks(40))

    assert res["head_height_ratio"] == pytest.approx(
        (0.5 - 0.3) / 0.2,
        rel=1e-6
    )


def test_torso_lean_known():
    lm = base_landmarks(40)

    dx = 0.4 * np.tan(np.radians(15))

    lm[:, L_SHOULDER, 0] += dx
    lm[:, R_SHOULDER, 0] += dx

    assert np.allclose(
        torso_lean_deg(lm),
        15.0,
        atol=1e-6
    )

    assert seg(lm)["torso_lean_deg"] == pytest.approx(
        15.0,
        abs=1e-6
    )


def test_torso_lean_empty_when_hips_hidden():
    res = seg(base_landmarks(40, hips=False))

    assert np.isnan(res["torso_lean_deg"])
    assert not np.isnan(res["shoulder_tilt_deg"])


def test_detection_rate():
    n = 100

    det = np.zeros(n, dtype=bool)
    det[:50] = True

    res = seg(
        base_landmarks(n),
        detected=det,
        expected=n
    )

    assert res["detection_rate"] == pytest.approx(0.5)
    assert res["n_frames"] == 50


def test_upper_body_features_known():
    f = upper_body_frame_features(
        base_landmarks(5)
    )

    assert f["shoulder_span"][0] == pytest.approx(0.2)
    assert f["eye_distance"][0] == pytest.approx(0.08)
    assert f["eye_distance_ratio"][0] == pytest.approx(0.4)

    assert f["eye_shoulder_y_ratio"][0] == pytest.approx(
        (0.28 - 0.5) / 0.2
    )

    assert f["nose_eye_center_offset_x"][0] == pytest.approx(0.0)
    assert f["shoulder_y_diff"][0] == pytest.approx(0.0)

    assert np.allclose(
        f["shoulder_slope"],
        f["shoulder_y_diff"]
    )

    assert f["head_tilt_angle"][0] == pytest.approx(0.0)


def test_segment_rows_returns_one_whole_interview():
    n = 1200

    t = np.arange(n) / FPS
    lm = base_landmarks(n, hips=False)
    det = np.ones(n, dtype=bool)

    meta = {
        "duration_s": float(n / FPS),
        "fps": 30.0,
        "n_sampled": n
    }

    rows = build_segment_rows(
        "P01",
        "interview",
        t,
        lm,
        det,
        meta,
        pd.DataFrame(),
        cfg
    )

    assert len(rows) == 1
    assert rows[0]["segment"] == "full_interview"
    assert rows[0]["duration_s"] == pytest.approx(120.0)
    assert "torso_lean_empty_hips_hidden" in rows[0]["note"]


def test_blocked_folds_are_contiguous_and_disjoint():
    folds = list(blocked_folds(103, 10))

    seen = np.concatenate([
        te for _, te in folds
    ])

    assert sorted(seen) == list(range(103))

    for tr, te in folds:
        assert np.all(np.diff(te) == 1)
        assert not set(tr) & set(te)


def test_kappa():
    a = np.array([1, 1, 0, 0, 1, 0])

    assert cohens_kappa(a, a) == pytest.approx(1.0)
    assert cohens_kappa(a, 1 - a) == pytest.approx(-1.0)


def test_split_windows_cover_speech_without_tiny_pieces():
    w = split_windows([
        (0.0, 7.5),
        (10.0, 10.3)
    ])

    assert w[0][0] == 0.0
    assert all(e - s >= 0.5 for s, e in w)

    assert abs(
        sum(e - s for s, e in w) - 7.5
    ) < 1e-6


def test_cluster_two_separates_two_voices():
    rng = np.random.default_rng(0)

    a = rng.normal(
        [1, 0, 0, 0],
        0.05,
        (20, 4)
    )

    b = rng.normal(
        [0, 1, 0, 0],
        0.05,
        (30, 4)
    )

    lab = cluster_two(
        np.vstack([a, b])
    )

    assert len(set(lab[:20])) == 1
    assert len(set(lab[20:])) == 1
    assert lab[0] != lab[-1]


def test_pick_interviewer_uses_shorter_speaker():
    windows = [
        (0, 3),
        (3, 6),
        (6, 9),
        (9, 10)
    ]

    labels = [1, 1, 1, 0]

    assert pick_interviewer(
        windows,
        labels
    ) == 0


def test_merge_turns_combines_consecutive_speaker_windows():
    windows = [
        (0, 3),
        (3, 6),
        (6, 9),
        (9, 10)
    ]

    labels = [1, 1, 0, 0]

    turns = merge_turns(
        windows,
        labels,
        gap_s=2.0
    )

    assert len(turns) == 2

    assert turns[0]["speaker"] == 1
    assert turns[0]["start"] == 0
    assert turns[0]["end"] == 6

    assert turns[1]["speaker"] == 0
    assert turns[1]["start"] == 6
    assert turns[1]["end"] == 10


def test_smooth_labels_removes_single_flips():
    lab = np.array([
        0, 0, 0, 1, 0, 0, 0,
        1, 1, 1, 0, 1, 1, 1
    ])

    sm = smooth_labels(lab, 5)

    assert list(sm[:7]) == [0] * 7
    assert list(sm[8:]) == [1] * 6


def test_absorb_short_turns_merges_blips():
    turns = [
        {"speaker": 0, "start": 0.0, "end": 10.0},
        {"speaker": 1, "start": 10.5, "end": 11.5},
        {"speaker": 0, "start": 12.0, "end": 30.0},
        {"speaker": 1, "start": 31.0, "end": 35.0}
    ]

    out = absorb_short_turns(turns)

    assert len(out) == 2
    assert out[0]["start"] == 0.0
    assert out[0]["end"] == 30.0
