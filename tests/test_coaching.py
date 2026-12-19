import unittest
from modules.coaching.questions import questions, lookup_question
from modules.coaching.metrics import summarize, compare, baseline_usable
from modules.coaching.report import build_report


def window(start, rate=140, filler=2, gaze=.8, tilt=4, quality=.95):
    return {"w_start":start,"w_end":start+10,
            "audio_status":"no_prediction","audio_feature_speech_span_s":8,
            "audio_feature_word_count":20,"audio_feature_speech_rate_wpm":rate,
            "audio_feature_fillers_per_min":filler,"audio_feature_pause_mean_s":.5,
            "facial_detection_rate":quality,"facial_feature_eye_contact_ratio":gaze,
            "posture_detection_rate":quality,"posture_feature_shoulder_tilt_deg":tilt}


class TestCoaching(unittest.TestCase):
    def setUp(self):
        self.baseline=summarize([window(i) for i in (0,5,10)])

    def test_curated_questions(self):
        q=questions("interview","data-science")
        self.assertEqual(len(q),5)
        self.assertEqual(lookup_question("interview",q[0]["id"]),q[0])
        with self.assertRaises(ValueError): lookup_question("viva",q[0]["id"])
        with self.assertRaises(ValueError): questions("invalid")

    def test_feature_only_and_median(self):
        s=summarize([window(0,rate=120),window(5,rate=140),window(10,rate=210)])
        self.assertEqual(s["modalities"]["audio"]["speech_rate_wpm"]["value"],140)
        self.assertTrue(baseline_usable(s))
        self.assertNotIn("word_count",s["modalities"]["audio"])

    def test_short_silent_low_quality(self):
        w=window(0,quality=.1)
        w["audio_feature_speech_span_s"]=1
        w["audio_feature_word_count"]=0
        s=summarize([w])
        self.assertIsNone(s["modalities"]["audio"]["speech_rate_wpm"]["value"])
        self.assertIsNone(s["modalities"]["facial"]["eye_contact_ratio"]["value"])
        self.assertIsNone(s["modalities"]["posture"]["shoulder_tilt_deg"]["value"])
        self.assertFalse(baseline_usable(s))

    def test_baseline_comparison_and_event_merge(self):
        rows=[window(i,rate=180) for i in (0,5,10)]
        s=summarize(rows)
        report=build_report(s,rows,self.baseline,"interview")
        self.assertEqual(report["comparisons"]["audio.speech_rate_wpm"]["difference"],40)
        events=[e for e in report["events"] if e["key"]=="speech_rate_wpm"]
        self.assertEqual(len(events),1)
        self.assertEqual((events[0]["start_s"],events[0]["end_s"]),(0,20))
        self.assertTrue(report["baseline_available"])
        self.assertTrue(report["next_goal"])

    def test_no_baseline_no_claims(self):
        rows=[window(0)]
        report=build_report(summarize(rows),rows,None)
        self.assertFalse(report["baseline_available"])
        self.assertEqual(report["events"],[])
        self.assertEqual(report["observations"],[])

    def test_wrong_version_not_compared(self):
        self.assertEqual(compare(self.baseline,{"version":"old","modalities":{}}),{})

    def test_separate_audio_has_own_clock(self):
        visual=[window(0)]
        audio=[window(i,rate=190) for i in (0,5,10)]
        report=build_report(summarize(visual,audio),visual,self.baseline,
                            separate_audio=True,audio_rows=audio)
        self.assertTrue(any(e["timeline"]=="separate_audio" for e in report["events"]))

    def test_missing_transcript_not_zero(self):
        w=window(0)
        w["audio_feature_word_count"]=0
        s=summarize([w])
        self.assertIsNone(s["modalities"]["audio"]["fillers_per_min"]["value"])


if __name__=="__main__":
    unittest.main()
