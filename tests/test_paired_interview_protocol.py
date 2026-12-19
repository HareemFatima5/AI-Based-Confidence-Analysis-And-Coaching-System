import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from modules.evaluation.manifest import read_manifest
from modules.evaluation.prepare_manifest import prepare_paired
from modules.evaluation.protocol import validate_pairs, protocol_audit, rater_details, paired_behavior
from modules.evaluation.__main__ import main
from modules.coaching.metrics import SPECS

def measurement(v,n=4,total=4,version="behavior-v1"):
    return {"version":version,"modalities":{"audio":{"speech_rate_wpm":{"label":"Speaking pace","unit":"WPM","value":v,"valid_windows":n,"total_windows":total}}}}

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.rootdata=self.root/"recordings";self.rootdata.mkdir()
        for pid in ("P001","P002","P003"):
            path=self.rootdata/pid;path.mkdir()
            for name in ("baseline.mp4","interview.mp4","baseline.wav","interview.wav"):
                (path/name).write_bytes((pid+name).encode())
        self.csv=self.root/"manifest.csv"
        self.assertEqual(prepare_paired(self.rootdata,self.csv),6)
        with self.csv.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f);self.fields=reader.fieldnames;self.data=list(reader)
        votes={"P001":(1,1,1),"P002":(1,2,3),"P003":(3,3,2)}
        for r in self.data:
            if r["context"]=="interview":r.update(dict(zip(("rater_1","rater_2","rater_3"),votes[r["participant_id"]])))
        self.write()
    def tearDown(self):self.tmp.cleanup()
    def write(self):
        with self.csv.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,self.fields);w.writeheader();w.writerows(self.data)
    def pairs(self):
        return validate_pairs(read_manifest(self.csv,min_raters=3))
    def test_complete_and_unrated_baseline(self):
        pairs=self.pairs()
        self.assertEqual(len(pairs),3)
        for b,i in pairs:
            self.assertIsNone(b.confidence_class);self.assertEqual(i.baseline_id,b.id)
        self.assertEqual([i.confidence_class for b,i in pairs],["Low","Medium","High"])
        self.assertEqual(protocol_audit(pairs,probe=lambda path:120 if path.stem=="baseline" else 300)["human_ratings"],9)
        self.assertEqual(protocol_audit(pairs,probe=lambda path:120 if path.stem=="baseline" else 300)["duration_metadata_available"],6)
        with self.assertRaisesRegex(ValueError,"Expected 20"):
            validate_pairs(read_manifest(self.csv,min_raters=3),expected_participants=20)
    def test_reject_missing_rater(self):
        self.data[1]["rater_3"]="";self.write()
        with self.assertRaisesRegex(ValueError,"three integer"):self.pairs()
    def test_reject_fractional_rating(self):
        self.data[1]["rater_3"]="1.5";self.write()
        with self.assertRaisesRegex(ValueError,"three integer"):self.pairs()
    def test_reject_rated_baseline(self):
        self.data[0]["rater_1"]="1";self.write()
        with self.assertRaisesRegex(ValueError,"unrated"):self.pairs()
    def test_reject_class_override(self):
        self.data[1]["confidence_label"]="High";self.write()
        with self.assertRaisesRegex(ValueError,"derive them"):self.pairs()
    def test_reject_mislinked_or_missing_pair(self):
        self.data[1]["baseline_id"]="";self.write()
        with self.assertRaisesRegex(ValueError,"baseline_id"):self.pairs()
        del self.data[1];self.write()
        with self.assertRaisesRegex(ValueError,"exactly one"):self.pairs()
    def test_strict_generator_and_no_overwrite(self):
        with self.assertRaisesRegex(ValueError,"overwrite"):
            prepare_paired(self.rootdata,self.csv)
        (self.rootdata/"P001"/"unknown.mp4").write_bytes(b"unknown")
        with self.assertRaisesRegex(ValueError,"unexpected media"):
            prepare_paired(self.rootdata,self.root/"other.csv")
    def test_rater_agreement(self):
        s=rater_details(self.pairs())
        self.assertEqual((s["unanimous"],s["two_agree"],s["all_different"]),(1,1,1))
        self.assertAlmostEqual(s["fleiss_observed_agreement"],4/9)
        self.assertIsInstance(s["fleiss_kappa"],float)
        p=self.pairs()
        for _,i in p:i.raw_raters={k:1 for k in i.raw_raters}
        self.assertIsNone(rater_details(p)["fleiss_kappa"])
    def test_paired_quality_and_medians(self):
        pairs=self.pairs();cache={}
        for j,(b,i) in enumerate(pairs):
            cache[b.id]={"status":"ok","measurements":measurement(100+j*20,n=2 if j==2 else 4)}
            cache[i.id]={"status":"ok","measurements":measurement(160+j*10)}
        report=paired_behavior(pairs,cache,iterations=10)
        self.assertEqual(len(report["detail"]),3*sum(map(len,SPECS.values())))
        pace=next(r for r in report["summary"] if r["feature"]=="speech_rate_wpm")
        self.assertEqual(pace["valid_pairs"],2)
        self.assertAlmostEqual(pace["coverage"],2/3)
        self.assertEqual(pace["median_paired_difference"],55)
        self.assertEqual(pace["increase"],2)
        self.assertIsNone(next(r for r in report["detail"] if r["participant_id"]=="P003" and r["feature"]=="speech_rate_wpm")["difference_interview_minus_baseline"])
    def test_cli_run_caches_baseline_and_excludes_from_accuracy(self):
        dest=self.root/"output"
        argv=["run","--manifest",str(self.csv),"--protocol","paired-interview","--expected-participants","3","--output",str(dest),"--bootstrap","2","--same-raters"]
        def infer(r,base,**kwargs):
            if r.context=="interview":self.assertIsNotNone(base)
            else:self.assertIsNone(base)
            return {"measurements":measurement(150 if r.context=="interview" else 120),"classes":{"app_fusion":"Medium"}}
        with patch("modules.evaluation.__main__.preflight",return_value={"missing_required_files":[],"missing_python_modules":[]}),patch("modules.evaluation.__main__.protocol_audit",side_effect=lambda pairs:protocol_audit(pairs,probe=lambda p:120 if p.stem=="baseline" else 300)),patch("modules.evaluation.__main__.settings",return_value={}),patch("modules.evaluation.__main__.infer_record",side_effect=infer) as mock:
            self.assertEqual(main(argv),0)
            self.assertEqual(mock.call_count,6)
            self.assertEqual(main(argv+["--resume"]),0)
            self.assertEqual(mock.call_count,6)
        report=json.loads((dest/"evaluation.json").read_text())
        self.assertEqual(report["scope"]["recordings"],3)
        self.assertEqual(report["classification"]["app_fusion"]["evaluated_recordings"],3)
        self.assertEqual(report["paired_protocol"]["baseline_recordings"],3)
        self.assertEqual(report["rater_agreement"]["within_recording_pairs"],9)
        for name in ("protocol_recordings.csv","protocol_rater_consensus.csv","paired_behavioral_changes.csv","paired_behavioral_summary.csv"):
            self.assertTrue((dest/name).is_file())
        with (dest/"predictions.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))),3)
        with (dest/"paired_behavioral_changes.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))),45)
        score=argv.copy();score[0]="score"
        with patch("modules.evaluation.__main__.protocol_audit",side_effect=lambda pairs:protocol_audit(pairs,probe=lambda p:120 if p.stem=="baseline" else 300)):
            self.assertEqual(main(score),0)
            general=score[:];index=general.index("--protocol");del general[index:index+2];index=general.index("--expected-participants");del general[index:index+2]
            self.assertEqual(main(general),2)
if __name__ == "__main__":
    unittest.main()
