import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.evaluation.manifest import read_manifest, read_annotations, normalized_to_class
from modules.evaluation.statistics import classification, regression, edit_counts, cluster_ci, agreement
from modules.evaluation.inference import extract_result, class_from_scores
from modules.evaluation.reporting import score_records, write_reports
from modules.evaluation.__main__ import main, run_inference, load_cache, parser, inspect_dataset
from modules.evaluation.prepare_manifest import prepare
from modules.evaluation.inference import mux_pair, infer_record

FIELDS=["recording_id","participant_id","media_path","audio_path","sync_confirmed","context","split","baseline_id","confidence_label","confidence_rating","rater_1","rater_2","reference_transcript"]

class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.manifest=self.root/"manifest.csv"
        self.samples=[
            {"recording_id":"r1","participant_id":"p1","media_path":"a.mp4","audio_path":"a.wav","sync_confirmed":"yes","rater_1":"1","rater_2":"1","reference_transcript":"hello world"},
            {"recording_id":"r2","participant_id":"p2","media_path":"b.mp4","rater_1":"2","rater_2":"2"},
            {"recording_id":"r3","participant_id":"p3","media_path":"c.wav","rater_1":"3","rater_2":"3"},
            {"recording_id":"r4","participant_id":"p3","media_path":"d.mp4","confidence_label":"High"},
        ]
        for name in ("a.mp4","a.wav","b.mp4","c.wav","d.mp4","base.mp4"):
            (self.root/name).write_bytes(name.encode())
        self.write_manifest(self.samples)
    def tearDown(self):self.tmp.cleanup()
    def write_manifest(self,rows):
        with self.manifest.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(rows)
    def test_consensus_and_missing(self):
        rows=read_manifest(self.manifest)
        self.assertEqual([r.confidence_class for r in rows],["Low","Medium","High","High"])
        self.assertEqual(rows[0].rating,1)
        self.assertIsNone(rows[3].rating)
        self.assertTrue(rows[0].sync_confirmed)
        self.assertEqual(normalized_to_class(1.5),"Medium")
        self.assertEqual(normalized_to_class(2.5),"High")
        self.assertEqual(agreement(rows)["pairwise_exact_agreement"],1)
        self.assertAlmostEqual(agreement(rows,True)["icc_2_1"],1)
    def test_unsure_and_rating_scale(self):
        r=self.samples[0].copy();r.update(rater_1="0",rater_2="3")
        self.write_manifest([r]);self.assertIsNone(read_manifest(self.manifest,unsure_value=0)[0].rating)
        with self.assertRaises(ValueError):read_manifest(self.manifest)
        r.update(rater_1="1",rater_2="5")
        self.write_manifest([r]);self.assertEqual(read_manifest(self.manifest,rating_min=1,rating_max=5)[0].rating,2)
    def test_participant_and_baseline_leakage(self):
        self.samples[3]["split"]="development";self.write_manifest(self.samples)
        with self.assertRaisesRegex(ValueError,"multiple splits"):read_manifest(self.manifest)
        self.samples[3]["split"]="test";self.samples[0]["baseline_id"]="r2";self.write_manifest(self.samples)
        with self.assertRaisesRegex(ValueError,"same participant"):read_manifest(self.manifest)
    def test_class_and_regression_metrics(self):
        m=classification(["Low","Medium","High"],["Low","High","High"])
        self.assertAlmostEqual(m["accuracy"],2/3)
        self.assertEqual(m["confusion_matrix"],[[1,0,0],[0,0,1],[0,0,1]])
        self.assertAlmostEqual(m["macro_f1"],(1+0+2/3)/3)
        self.assertAlmostEqual(regression([1,2,3],[2,2,2])["mae"],2/3)
        self.assertEqual(class_from_scores({"Low":0,"Neutral":.2,"Confident":.8}),"High")
        self.assertIsNone(class_from_scores({"Low":0,"Medium":0,"High":0}))
    def test_wer(self):
        r=edit_counts("Hello, WORLD!","hello word extra")
        self.assertEqual((r["words"],r["substitutions"],r["insertions"],r["wer"]),(2,1,1,1))
        self.assertEqual(edit_counts("one two","one")["deletions"],1)
        self.assertIsNone(edit_counts("","one"))
    def test_bootstrap_groups(self):
        self.assertIsNone(cluster_ci([("p",1,1),("p",2,2)],lambda y,p:1.,iterations=10))
        ci=cluster_ci([("p",1,1),("q",2,2)],lambda y,p:1.,iterations=10)
        self.assertEqual((ci["low"],ci["high"],ci["participants"]),(1,1,2))
    def test_audio_only_and_coverage(self):
        result={"fusion_status":"unavailable","final_level":"Low","audio":{"status":"development","prediction":2.8,"level_scores":{"Low":0,"Neutral":.2,"Confident":.8}},"behavioral_metrics":{"modalities":{"audio":{"speech_rate_wpm":{"value":185,"valid_windows":2,"total_windows":2}}}}}
        v=extract_result(result,{"practice_tips":[{"group":"pace","basis":"starter_review"}],"comparisons":{}},kind="audio")
        self.assertIsNone(v["classes"]["app_fusion"]);self.assertEqual(v["classes"]["audio"],"High")
        self.assertTrue(v["coaching_flags"]["pace"]);self.assertNotIn("gaze",v["coaching_flags"])
    def test_report_missing_predictions_not_negatives(self):
        rows=read_manifest(self.manifest)
        cache={
            "r1":{"status":"ok","classes":{"app_fusion":"Low","audio":"Medium","posture":"Low"},"audio_rating":1.4,"coaching_flags":{"head":True},"asr":{"status":"ok",**edit_counts("hello world","hello word")}},
            "r2":{"status":"ok","classes":{"app_fusion":"High","audio":"Medium","posture":"Medium"},"audio_rating":2.,"coaching_flags":{"head":False}},
            "r3":{"status":"ok","classes":{"audio":"High"},"audio_rating":2.8,"coaching_flags":{}},
            "r4":{"status":"failed","error":"synthetic failure"},
        }
        annotations=[("r1","head",True),("r2","head",False),("r4","head",True)]
        report=score_records(rows,cache,annotations,iterations=20,independent=True)
        self.assertEqual(report["classification"]["app_fusion"]["evaluated_recordings"],2)
        self.assertAlmostEqual(report["classification"]["app_fusion"]["label_coverage"],2/3)
        self.assertEqual(report["coaching"]["head"]["metrics"]["n"],2)
        self.assertAlmostEqual(report["coaching"]["head"]["coverage"],2/3)
        self.assertEqual(report["asr"]["corpus_wer"],.5)
        self.assertEqual(report["paired_comparisons"]["app_fusion_vs_audio"]["n"],2)
        write_reports(self.root/"out",report,rows,cache,annotations)
        self.assertTrue((self.root/"out"/"summary.md").is_file())
        saved=json.loads((self.root/"out"/"evaluation.json").read_text())
        self.assertEqual(saved["scope"]["recordings"],4)
        self.assertNotIn("hello world",(self.root/"out"/"predictions.csv").read_text())
    def test_duplicate_bytes_and_sync_guard(self):
        rows=read_manifest(self.manifest)
        args=parser().parse_args(["check","--manifest",str(self.manifest),"--mux-synchronized-pairs"])
        rows[0].sync_confirmed=False
        with self.assertRaisesRegex(ValueError,"sync_confirmed=yes"):inspect_dataset(rows,args)
        rows[0].sync_confirmed=True
        rows[1].path.write_bytes(rows[0].path.read_bytes())
        with self.assertRaisesRegex(ValueError,"Identical media contents"):inspect_dataset(rows,args)
    def test_prepare_manifest_refuses_ambiguous_media_and_overwrite(self):
        data=self.root/"participants";p=data/"student1";p.mkdir(parents=True)
        (p/"video.mp4").write_bytes(b"video");(p/"audio.wav").write_bytes(b"audio")
        dest=self.root/"prepared.csv"
        self.assertEqual(prepare(data,dest),1)
        rows=read_manifest(dest)
        self.assertEqual(rows[0].participant,"P0001")
        self.assertFalse(rows[0].sync_confirmed)
        self.assertIsNone(rows[0].confidence_class)
        with self.assertRaises(ValueError):prepare(data,dest)
        (p/"another.mp4").write_bytes(b"video2")
        with self.assertRaisesRegex(ValueError,"Multiple media"):prepare(data,self.root/"ambiguous.csv")
    def test_mux_requires_confirmation(self):
        r=read_manifest(self.manifest)[0];r.sync_confirmed=False
        with self.assertRaisesRegex(ValueError,"sync_confirmed"):mux_pair(r,self.root/"out.mkv",.5)

    def test_existing_inference_adapter_video_and_asr(self):
        r=read_manifest(self.manifest)[0]
        def fake_video(src,rid,out,*args):
            self.assertEqual(src,r.path)
            self.assertEqual(args[-1],r.audio)
            path=out/"windows.csv"
            path.write_text("w_start,w_end\n0,10\n")
            return {"window_output_csv":str(path),"fusion_status":"experimental","final_level":"Low",
                    "behavioral_metrics":{"version":"behavior-v1","modalities":{}},"model_contributions":{"facial":{"scores":{"Low":.4,"Medium":.4,"High":.2}}}}
        with patch("modules.fusion.multimodal_fusion.predict_video",side_effect=fake_video),patch("modules.coaching.transcription.transcribe_answer",return_value={"status":"ok","text":"hello word","language":"en"}) as asr:
            result=infer_record(r,None)
        self.assertEqual(result["classes"]["app_fusion"],"Low")
        self.assertEqual(result["classes"]["facial_binary_high"],"Not high")
        self.assertEqual(result["pair_mode"],"separate_not_fused")
        self.assertEqual(result["asr"]["wer"],.5)
        asr.assert_called_once_with(r.audio)
    def test_existing_inference_adapter_audio_only(self):
        r=read_manifest(self.manifest)[2]
        result={"audio":{"status":"development","experimental":True,"prediction":2.8,"level_scores":{"Low":0,"Neutral":.2,"Confident":.8}},"fusion_status":"unavailable","behavioral_metrics":{"version":"behavior-v1","modalities":{}}}
        with patch("modules.coaching.audio_practice.analyze_audio_only",return_value=(result,[])):
            v=infer_record(r,None,experimental=True)
        self.assertEqual(v["classes"]["audio"],"High")
        self.assertIsNone(v["classes"]["app_fusion"])
        self.assertTrue(v["audio_experimental"])

    def test_cache_resume_and_score(self):
        rows=read_manifest(self.manifest)
        args=parser().parse_args(["infer","--manifest",str(self.manifest),"--output",str(self.root/"out")])
        fake={"classes":{"app_fusion":"Medium"},"measurements":{},"asr":{"status":"no_reference"}}
        with patch("modules.evaluation.__main__.infer_record",return_value=fake) as infer,patch("modules.evaluation.__main__.settings",return_value={"mock":True}):
            cache=run_inference(rows,args);self.assertEqual(infer.call_count,4)
            args.resume=True;run_inference(rows,args);self.assertEqual(infer.call_count,4)
        self.assertEqual(len(load_cache(rows,args.output)),4)
        rc=main(["score","--manifest",str(self.manifest),"--output",str(args.output),"--bootstrap","0"])
        self.assertEqual(rc,0)
        rows[0].path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"Cached input changed"):load_cache(rows,args.output)

if __name__=="__main__":unittest.main()
