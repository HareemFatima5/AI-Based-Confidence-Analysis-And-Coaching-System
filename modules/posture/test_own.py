import json
import os
import numpy as np
import pandas as pd
import pytest
import cv2
from common import load_config
from labels_logic import final_label, icc_two_way, pairwise_agreement, normalize_label
from features import L_SHOULDER, R_SHOULDER, NOSE, L_EYE, R_EYE, L_HIP, R_HIP
from window_features import make_windows, window_feature_row, all_feature_names, inside_mask
import own_training
import infer

cfg = load_config()
FPS = cfg["analysis_fps"]


def landmarks(n, hips=False, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    lm = np.zeros((n, 33, 4))
    lm[:, :, 3] = 1.0
    lm[:, L_SHOULDER, :2] = [0.6, 0.6]
    lm[:, R_SHOULDER, :2] = [0.4, 0.6]
    lm[:, NOSE, :2] = [0.5, 0.35]
    lm[:, L_EYE, :2] = [0.54, 0.32]
    lm[:, R_EYE, :2] = [0.46, 0.32]
    lm[:, L_HIP, :2] = [0.58, 0.95]
    lm[:, R_HIP, :2] = [0.42, 0.95]
    if not hips:
        lm[:, L_HIP, 3] = 0.0
        lm[:, R_HIP, 3] = 0.0
    lm[:, :, :2] += rng.normal(0, noise, (n, 33, 2))
    return lm


def test_label_rules_from_reviewer_guide():
    assert final_label(["Low", "Low", "Neutral"]) == ("Low", "majority")
    assert final_label(["Confident"] * 3) == ("Confident", "unanimous")
    assert final_label(["Low", "Neutral", "Confident"]) == ("Neutral", "all_differ")
    assert final_label(["Unusable", "Unusable", "Low"])[0] == "Unusable"
    assert normalize_label("High") == "Confident" and normalize_label("medium") == "Neutral"
    with pytest.raises(ValueError):
        normalize_label("great")


def test_icc_perfect_and_poor():
    perfect = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [1, 1, 1], [2, 2, 2]])
    assert icc_two_way(perfect)["icc_single"] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    noise = rng.integers(1, 4, (30, 3))
    assert icc_two_way(noise)["icc_single"] < 0.4
    assert pairwise_agreement([["Low", "Low", "Neutral"], ["Low", "Low", "Low"]]) == pytest.approx((1 + 3) / 6)


def test_window_features_still_and_moving():
    n = 200
    t = np.arange(n) / FPS
    still = window_feature_row(t, landmarks(n), cfg)
    assert still["movement_speed"] == pytest.approx(0.0, abs=1e-9)
    assert still["head_motion"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(still["torso_lean_deg"])
    assert still["eye_shoulder_ratio_mean"] == pytest.approx((0.32 - 0.6) / 0.2)
    lm = landmarks(n)
    lm[:, :, 0] += 0.02 * np.arange(n)[:, None]
    mov = window_feature_row(t, lm, cfg)
    assert mov["movement_speed"] == pytest.approx(0.02 * FPS / 0.2, rel=1e-6)
    assert mov["head_motion"] == pytest.approx(0.02 * FPS / 0.2, rel=1e-6)


def test_make_windows_counts_and_speech_coverage():
    n = 300
    t = np.arange(n) / FPS
    lm = landmarks(n, noise=0.002)
    det = np.ones(n, dtype=bool)
    rows = make_windows(t, lm, det, None, cfg)
    assert len(rows) == 5
    assert all(r["valid"] for r in rows)
    rows2 = make_windows(t, lm, det, [(0.0, 12.0)], cfg)
    valid = [r["valid"] for r in rows2]
    assert valid[0] and valid[1] and not any(valid[3:])
    det2 = det.copy()
    det2[100:200] = False
    lm2 = lm.copy()
    lm2[~det2] = np.nan
    rows3 = make_windows(t, lm2, det2, None, cfg)
    assert not rows3[2].get("valid") or rows3[2]["detection_rate"] >= cfg["own"]["min_window_detection"]
    assert not rows3[1]["valid"]


def test_inside_mask():
    t = np.arange(0, 10, 0.5)
    m = inside_mask(t, [(1.0, 2.0), (5.0, 6.0)])
    assert m.sum() == 4
    assert inside_mask(t, None).all()


def synthetic_windows(n_part=12, per=20, seed=0):
    rng = np.random.default_rng(seed)
    classes = ["Low", "Neutral", "Confident"]
    rows = []
    for p in range(n_part):
        lab = classes[p % 3]
        shift = {"Low": 1.0, "Neutral": 0.0, "Confident": -1.0}[lab]
        for w in range(per):
            r = {"participant": f"P{p:02d}", "label": lab, "video": "x", "w_start": 5.0 * w, "w_end": 5.0 * w + 10,
                 "valid": True, "coverage": 1.0, "detection_rate": 1.0, "n_frames": 100}
            for k in all_feature_names(cfg):
                r[k] = rng.normal(0.3 * shift + p * 0.01, 1.0) if not k.startswith("cd_") else np.nan
            r["torso_lean_deg"] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def test_training_pipeline_cv_runs_and_beats_chance():
    df = synthetic_windows()
    sets = own_training.feature_sets(df, cfg)
    assert "base" in sets and "torso_lean_deg" not in sets["base"]
    res, win, vid, cm = own_training.evaluate_config(df, sets["base"], "logreg", cfg["own"]["classes"], 42, 50)
    assert res["n_videos"] == 12 and len(vid) == 12
    assert res["video_macro_f1"] >= res["majority_video_macro_f1"]
    assert np.array(cm).sum() == 12


def test_xgb_wrapper_if_installed():
    pytest.importorskip("xgboost")
    df = synthetic_windows(6, 10)
    feats = own_training.feature_sets(df, cfg)["base"]
    m = own_training.make_model("xgb", 42)
    m.fit(df[feats].values, df["label"].values)
    p = m.predict_proba(df[feats].values[:5])
    assert p.shape == (5, 3) and np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    m.named_steps["clf"].to_cpu()
    assert m.named_steps["clf"].device == "cpu"


def test_end_to_end_video_analysis_with_stubbed_detector(tmp_path, monkeypatch):
    df = synthetic_windows()
    feats = own_training.feature_sets(df, cfg)["base"]
    model = own_training.make_model("logreg", 42)
    model.fit(df[feats].values, df["label"].values)
    models = infer.Models.__new__(infer.Models)
    models.cfg, models.cd_model, models.cd_features = cfg, None, None
    models.own = model
    models.own_meta = {"features": feats, "classes": [str(c) for c in model.classes_]}

    vpath = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(300):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()

    def fake_detect(path, cfg_, use_gpu=False, max_seconds=None):
        t = np.arange(0, 30, 0.1)
        return t, landmarks(len(t), noise=0.003), np.ones(len(t), dtype=bool), {"fps": 10.0, "duration_s": 30.0, "n_sampled": len(t)}

    monkeypatch.setattr(infer, "detect_video", fake_detect)
    result, tl = infer.analyze_video(vpath, models, cfg, str(tmp_path / "out"), annotate=True)
    s = result["summary"]
    assert s["n_valid_windows"] >= 3
    assert s["overall_label"] in models.classes
    assert abs(sum(s["overall_probabilities"].values()) - 1.0) < 1e-3
    for k in ("timeline_csv", "plot_png", "annotated_mp4", "summary_json"):
        assert os.path.exists(result["files"][k]), k
    assert os.path.getsize(result["files"]["annotated_mp4"]) > 1000
    saved = json.load(open(result["files"]["summary_json"]))
    assert saved["summary"]["overall_label"] == s["overall_label"]


class _P:
    def __init__(self, a):
        self.x, self.y, self.z, self.visibility = a


class _Res:
    def __init__(self, lm):
        self.pose_landmarks = [[_P(p) for p in lm]] if lm is not None else []


class _StubLandmarker:
    def __init__(self):
        self.lm = landmarks(1, noise=0.0)[0]
        self.rng = np.random.default_rng(1)

    def detect_for_video(self, img, ts):
        lm = self.lm.copy()
        lm[:, :2] += self.rng.normal(0, 0.004, (33, 2))
        return _Res(lm)

    def close(self):
        pass


def test_live_session_predicts_after_buffer_fills(monkeypatch):
    df = synthetic_windows()
    feats = own_training.feature_sets(df, cfg)["base"]
    model = own_training.make_model("logreg", 42)
    model.fit(df[feats].values, df["label"].values)
    models = infer.Models.__new__(infer.Models)
    models.cfg, models.cd_model, models.cd_features = cfg, None, None
    models.own = model
    models.own_meta = {"features": feats, "classes": [str(c) for c in model.classes_]}
    clock = {"t": 0.0}
    monkeypatch.setattr(infer.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(infer, "create_landmarker", lambda c, g=False: _StubLandmarker())
    sess = infer.LiveSession(models, cfg)
    first_msg = None
    for i in range(400):
        clock["t"] += 0.05
        frame = np.zeros((48, 64, 3), np.uint8)
        lm, state = sess.process(frame)
        out = sess.annotate(frame.copy(), lm)
        assert out.shape == frame.shape
        if i == 20:
            first_msg = state["msg"]
    assert "collecting" in first_msg
    assert sess.state["label"] in models.classes
    s = sess.summary()
    assert s["predictions"] >= 5 and s["overall_label"] in models.classes
    assert max(t for t in sess.buf_t) - min(sess.buf_t) <= cfg["own"]["window_s"] + 0.2


def test_confidetect_baseline_scores_agreement_and_handles_ties():
    df = synthetic_windows(9, 6)
    sc = {"Low": (0.7, 0.2, 0.1), "Neutral": (0.2, 0.6, 0.2), "Confident": (0.1, 0.2, 0.7)}
    for lab, v in sc.items():
        m = df["label"] == lab
        df.loc[m, "cd_p_low"], df.loc[m, "cd_p_neutral"], df.loc[m, "cd_p_confident"] = v
    res, table, cm = own_training.confidetect_baseline(df, cfg["own"]["classes"], 20, 42)
    assert res["confidetect_video_macro_f1"] == pytest.approx(1.0)
    assert res["spearman_score_vs_label"] == pytest.approx(1.0)
    assert res["mean_class_distance"] == 0.0
    assert np.array(cm).trace() == 9
    flat = df.copy()
    flat["cd_p_low"] = flat["cd_p_neutral"] = flat["cd_p_confident"] = 1 / 3
    res2, _, _ = own_training.confidetect_baseline(flat, cfg["own"]["classes"], 20, 42)
    assert np.isnan(res2["spearman_score_vs_label"])


def test_lopo_ceiling_matches_layout():
    from evaluation import lopo_ceiling, majority_lopo_predictions, single_video_classes
    labels = ["Neutral", "Neutral", "Low", "Neutral", "Confident"]
    classes = ["Low", "Neutral", "Confident"]
    assert abs(lopo_ceiling(labels, classes) - 1 / 3) < 1e-6
    assert single_video_classes(labels) == ["Confident", "Low"]
    assert majority_lopo_predictions(labels, classes) == ["Neutral"] * 5


def test_full_report_perfect():
    from evaluation import full_report
    c = ["Low", "Neutral", "Confident"]
    r = full_report(["Low", "Neutral", "Confident"], ["Low", "Neutral", "Confident"], c)
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0


def test_fusion_format():
    import pandas as pd
    from common import load_config
    from fusion import to_fusion_format
    cfg = load_config()
    tl = pd.DataFrame({"w_start": [0.0, 5.0], "w_end": [10.0, 15.0], "valid": [True, False],
                       "p_Low": [0.1, 0.3], "p_Neutral": [0.2, 0.3], "p_Confident": [0.7, 0.4]})
    out = to_fusion_format(tl, "P01", "P01_interview", cfg, "Neutral")
    assert out.loc[0, "predicted_class"] == "Confident"
    assert pd.isna(out.loc[1, "predicted_class"])
    assert list(out.columns[:3]) == ["participant_id", "video_id", "window_start_s"]


def _run(proj, *a):
    import subprocess, sys
    return subprocess.run([sys.executable, *a], cwd=proj, capture_output=True, text=True)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    import synth_project
    d = str(tmp_path_factory.mktemp("proj"))
    synth_project.build(os.path.join(d, "p"), with_tie=True)
    proj = os.path.join(d, "p")
    r = _run(proj, "14_train_own_model.py", "--cpu", "--n-boot", "20", "--model", "logreg")
    assert r.returncode == 0, r.stdout + r.stderr
    return proj


def test_two_model_families_are_separate(synth):
    import json
    a = json.load(open(os.path.join(synth, "models", "posture_own_v1", "model_meta.json")))
    b = json.load(open(os.path.join(synth, "models", "posture_own_v1_confidetect", "model_meta.json")))
    assert not any(f.startswith("cd_") for f in a["features"]) and a["uses_confidetect_inputs"] is False
    assert any(f.startswith("cd_") for f in b["features"]) and b["uses_confidetect_inputs"] is True


def test_evaluation_uses_identical_windows(synth):
    import json
    r = _run(synth, "20_evaluate.py", "--n-boot", "20")
    assert r.returncode == 0, r.stdout + r.stderr
    notes = json.load(open(os.path.join(synth, "outputs", "posture", "eval_notes.json")))
    n = notes["window_identity"]["windows_used_for_every_system"]
    sm = pd.read_csv(os.path.join(synth, "outputs", "posture", "eval_summary.csv"))
    w = sm[sm["level"] == "window"]
    assert len(w) == 4 and set(w["n"]) == {n}


def test_evaluation_intersects_mismatched_windows(synth):
    import json
    p = os.path.join(synth, "outputs", "posture", "own_cv_predictions_windows_confidetect_based.csv")
    d = pd.read_csv(p)
    backup = d.copy()
    d.iloc[7:].to_csv(p, index=False)
    try:
        r = _run(synth, "20_evaluate.py", "--n-boot", "20", "--tag", "")
        assert r.returncode == 0, r.stdout + r.stderr
        notes = json.load(open(os.path.join(synth, "outputs", "posture", "eval_notes.json")))
        ident = notes["window_identity"]
        assert ident["windows_used_for_every_system"] == len(backup) - 7
        sm = pd.read_csv(os.path.join(synth, "outputs", "posture", "eval_summary.csv"))
        assert set(sm[sm["level"] == "window"]["n"]) == {len(backup) - 7}
    finally:
        backup.to_csv(p, index=False)


def test_fusion_export_validates(synth):
    r = _run(synth, "21_export_fusion.py")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FAIL" not in r.stdout
    out = pd.read_csv(os.path.join(synth, "outputs", "posture", "posture_fusion_oof_independent.csv"))
    assert out["prob_low"].notna().sum() == out["predicted_class"].notna().sum()


def test_fusion_export_rejects_leaked_or_shuffled_predictions(synth):
    p = os.path.join(synth, "outputs", "posture", "own_cv_predictions_windows_independent.csv")
    good = pd.read_csv(p)
    bad = good.copy()
    pc = [c for c in bad.columns if c.startswith("p_")]
    bad[pc] = bad[pc].sample(frac=1.0, random_state=1).values
    bad.to_csv(p, index=False)
    try:
        r = _run(synth, "21_export_fusion.py")
        assert r.returncode == 1 and "FAIL each_participant_predicted_by_a_model_that_never_saw_them" in r.stdout
        gone = good.iloc[3:]
        gone.to_csv(p, index=False)
        r = _run(synth, "21_export_fusion.py")
        assert r.returncode == 1 and "FAIL every_evaluation_window_has_oof" in r.stdout
    finally:
        good.to_csv(p, index=False)
