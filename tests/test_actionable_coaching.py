import unittest
from modules.coaching.report import build_report
from modules.coaching.metrics import summarize

def window(t=0, rate=140, fillers=1, gaze=.8, yaw=3, pitch=2, variability=.02,
           tilt=4, quality=.95, speech_span=8, words=20):
    return {"w_start":t,"w_end":t+10,"audio_status":"features_only",
            "audio_feature_speech_span_s":speech_span,"audio_feature_word_count":words,
            "audio_feature_speech_rate_wpm":rate,"audio_feature_fillers_per_min":fillers,
            "audio_feature_pause_mean_s":.4,"audio_feature_pause_ratio":.15,
            "facial_detection_rate":quality,"facial_feature_eye_contact_ratio":gaze,
            "facial_feature_yaw_std_deg":yaw,"facial_feature_pitch_std_deg":pitch,
            "facial_feature_gaze_variability":variability,
            "posture_detection_rate":quality,"posture_feature_shoulder_tilt_deg":tilt}

def report(rows,baseline=None):
    return build_report(summarize(rows),rows,baseline)

class ActionableCoachingTests(unittest.TestCase):
    def setUp(self):
        self.usual=summarize([window(t) for t in (0,5,10)])
    def test_head_and_gaze_plain_language_exercises(self):
        rows=[window(t,gaze=.30,yaw=17,pitch=15,variability=.12) for t in (0,5,10)]
        r=report(rows,self.usual)
        tips={p["group"]:p for p in r["practice_tips"]}
        self.assertIn("head",tips);self.assertIn("gaze",tips)
        self.assertEqual(sum(p["group"]=="head" for p in r["practice_tips"]),1)
        self.assertEqual(sum(p["group"]=="gaze" for p in r["practice_tips"]),1)
        self.assertEqual(tips["head"]["basis"],"personal_baseline")
        self.assertIn("head movement",tips["head"]["title"])
        self.assertTrue(tips["head"]["exercise_steps"] and tips["gaze"]["target"])
        self.assertEqual(tips["head"]["moments"][0]["start_s"],0)
        self.assertEqual(tips["head"]["moments"][0]["end_s"],20)
    def test_first_session_gets_review_prompts_without_personal_claim(self):
        rows=[window(t,rate=195,fillers=9,gaze=.30,yaw=14) for t in (0,5,10)]
        r=report(rows)
        self.assertFalse(r["baseline_available"])
        self.assertTrue(r["practice_tips"])
        self.assertTrue(all(p["basis"]=="starter_review" for p in r["practice_tips"]))
        self.assertTrue(all(p["baseline"] is None for p in r["practice_tips"]))
        self.assertIn("head", [t["group"] for t in r["practice_tips"]])
    def test_invalid_data_is_not_negative_coaching(self):
        rows=[window(t,gaze=.01,yaw=50,rate=220,fillers=20,tilt=45,quality=.2,speech_span=.5,words=0) for t in (0,5,10)]
        r=report(rows,self.usual)
        self.assertEqual(r["practice_tips"],[])
        self.assertEqual(r["events"],[])
        self.assertFalse(r["quality"]["facial"]["available"])
    def test_no_regression_for_better_gaze_or_fewer_fillers(self):
        base=summarize([window(t,gaze=.55,fillers=6) for t in (0,5,10)])
        rows=[window(t,gaze=.95,fillers=1) for t in (0,5,10)]
        tips=report(rows,base)["practice_tips"]
        self.assertFalse(any(t["group"] in ("gaze","fillers") for t in tips))
    def test_pace_opposing_baseline_and_absolute_is_not_contradictory(self):
        base=summarize([window(t,rate=240) for t in (0,5,10)])
        rows=[window(t,rate=185) for t in (0,5,10)]
        p=next(t for t in report(rows,base)["practice_tips"] if t["group"]=="pace")
        self.assertEqual(p["direction"],"high")
    def test_localized_segment_does_not_generalize(self):
        rows=[window(0,yaw=20),window(15,yaw=3),window(30,yaw=3)]
        p=next(t for t in report(rows)["practice_tips"] if t["group"]=="head")
        self.assertTrue(p["segment_only"])
        self.assertIn("marked moment",p["simple_observation"])
        self.assertEqual(p["moments"][0]["start_s"],0)
    def test_new_sparse_head_pose_samples_are_not_coached(self):
        rows=[window(t,yaw=30,gaze=.2) for t in (0,5,10)]
        for r in rows:
            r.update(facial_valid_frames=5,facial_gaze_frames=5,facial_yaw_frames=4,facial_pitch_frames=4)
        out=report(rows)
        self.assertFalse(any(t["mode"]=="facial" for t in out["practice_tips"]))
        self.assertFalse(out["quality"]["facial"]["available"])

    def test_separate_audio_no_facial_invention(self):
        audio=[window(t,rate=200,fillers=8) for t in (0,5,10)]
        r=build_report(summarize([],audio),[],None,separate_audio=True,audio_rows=audio)
        self.assertTrue(r["practice_tips"])
        self.assertTrue(all(t["mode"]=="audio" for t in r["practice_tips"]))
        self.assertTrue(all(e["timeline"]=="separate_audio" for e in r["events"]))
        self.assertFalse(r["quality"]["facial"]["available"])

if __name__=="__main__":unittest.main()
