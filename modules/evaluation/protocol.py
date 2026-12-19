"""Strict paired Pakistani-student protocol and descriptive within-student reports.

No model training or cutoff fitting. One baseline and one rated interview per
student; the four interview prompts are not independent ground-truth examples.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from statistics import median
import math
from .manifest import CLASSES, finite, normalized_to_class
from .statistics import cluster_ci, ratio
from modules.coaching.metrics import SPECS, compare

PROTOCOL = "paired-interview"
RATERS = {"rater_1", "rater_2", "rater_3"}
PLANNED_SECONDS = {"baseline": 120, "interview": 300}
QUESTIONS = (
    {"id":"B1","question":"Tell me about yourself.","construct":"Ability","follow_up":None,"target_seconds":75},
    {"id":"B2","question":"What is one of your strengths?","construct":"Ability","follow_up":"Can you give an example?","target_seconds":75},
    {"id":"B3","question":"Tell me about a mistake you made.","construct":"Assurance","follow_up":"What did you learn from it?","target_seconds":75},
    {"id":"B4","question":"Tell me about a time you worked with other people.","construct":"Willing engagement","follow_up":"What was your part?","target_seconds":75},
)


def validate_pairs(records, *, split="test", expected_participants=None):
    """Reject incomplete/ambiguous experimental units before doing inference.

    The check covers ALL manifest partitions; an intentionally exposed
    participant can be marked train/development, but may not straddle splits.
    """
    grouped = defaultdict(list)
    for r in records:
        grouped[r.participant].append(r)
    selected = []
    for person, rows in sorted(grouped.items()):
        baseline = [r for r in rows if r.context == "baseline"]
        interview = [r for r in rows if r.context == "interview"]
        if len(rows) != 2 or len(baseline) != 1 or len(interview) != 1:
            raise ValueError(f"{person}: paired protocol needs exactly one baseline and one full interview")
        b, i = baseline[0], interview[0]
        if b.kind != "video" or i.kind != "video":
            raise ValueError(f"{person}: both protocol recordings must be video (separate audio is optional)")
        if b.split != i.split or i.baseline_id != b.id or b.baseline_id:
            raise ValueError(f"{person}: link interview baseline_id to its own unrated baseline in the same split")
        if b.raw_raters or b.rating is not None or b.confidence_class is not None or any(b.modality_labels.values()):
            raise ValueError(f"{person}: relaxed baseline must be completely unrated")
        if set(i.raw_raters) != RATERS or any(v not in (1, 2, 3) for v in i.raw_raters.values()):
            raise ValueError(f"{person}: full interview needs three integer 1–3 ratings in rater_1, rater_2, rater_3")
        mean = sum(i.raw_raters.values()) / 3
        if i.raw_rating is None or i.rating is None or not math.isclose(i.raw_rating,mean,rel_tol=0,abs_tol=1e-9) or not math.isclose(i.rating,mean,rel_tol=0,abs_tol=1e-9) or i.confidence_class != normalized_to_class(mean):
            raise ValueError(f"{person}: leave confidence_rating/confidence_label blank; derive them from the three ratings")
        if any(i.modality_labels.values()):
            raise ValueError(f"{person}: this protocol has only overall ratings, not modality-specific labels")
        if b.split == split:
            selected.append((b, i))
    if not selected:
        raise ValueError("No complete baseline/interview pairs in selected split")
    if expected_participants is not None and len(selected) != expected_participants:
        raise ValueError(f"Expected {expected_participants} participants in {split}, found {len(selected)}")
    return selected


def protocol_audit(pairs, probe=None):
    """Optional metadata-only duration audit; no automatic trimming/exclusion."""
    from .inference import _probe_duration
    if probe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            probe = lambda path: _probe_duration(exe, path)
        except Exception:
            probe = None
    def duration(path):
        if path is None or probe is None:
            return None
        try:
            result = finite(probe(path))
            return round(result, 3) if result is not None and result >= 0 else None
        except (RuntimeError, ValueError, OSError, TimeoutError):
            return None
        except Exception:
            # ffmpeg may fail for containers without duration metadata.
            return None
    records = []
    for b, i in pairs:
        for r in (b, i):
            video_s = duration(r.path)
            audio_s = duration(r.audio)
            planned = PLANNED_SECONDS[r.context]
            records.append({
                "participant_id":r.participant,"recording_id":r.id,"context":r.context,
                "planned_duration_s":planned,"video_duration_s":video_s,
                "video_minus_planned_s":round(video_s-planned,3) if video_s is not None else None,
                "separate_audio_duration_s":audio_s,
                "audio_minus_video_s":round(audio_s-video_s,3) if audio_s is not None and video_s is not None else None,
                "duration_status":"available" if video_s is not None else "unavailable",
                "sync_confirmed":r.sync_confirmed,
            })
    return {"name":PROTOCOL,"participant_pairs":len(pairs),"baseline_recordings":len(pairs),
            "rated_interviews":len(pairs),"human_ratings":3*len(pairs),
            "planned_baseline_seconds":120,"planned_interview_seconds":300,
            "planned_questions_per_interview":4,"question_protocol":list(QUESTIONS),"baseline_rated":False,
            "protocol_note":"Question sequence and recording conditions are researcher-reported; code does not verify question content, pressure, or same-sitting collection.",
            "duration_metadata_available":sum(r["duration_status"]=="available" for r in records),
            "duration_audit":records,
            "duration_note":"Planned lengths are protocol targets; actual container durations may vary or be unavailable. No arbitrary tolerance, trimming or exclusion is applied.",
            "independence_note":"Fixed question order, different speaking task, duration and order may also influence baseline/interview differences."}


def rater_details(pairs):
    """Complete-case 3-rater agreement, separate from model accuracy."""
    counts = Counter()
    rows = []
    category_totals = Counter()
    p_i = []
    for b, r in pairs:
        votes = [int(r.raw_raters[f"rater_{j}"]) for j in range(1,4)]
        c = Counter(votes)
        category_totals.update(votes)
        pattern = "unanimous" if len(c)==1 else "two_agree" if len(c)==2 else "all_different"
        counts[pattern]+=1
        p_i.append(sum(n*(n-1) for n in c.values())/6)
        rows.append({"participant_id":r.participant,"baseline_id":b.id,"interview_id":r.id,
                     "rater_1":votes[0],"rater_2":votes[1],"rater_3":votes[2],
                     "mean_rating":r.rating,"overall_label":r.confidence_class,
                     "agreement_pattern":pattern,"rater_range":max(votes)-min(votes)})
    expected=sum((category_totals[j]/(3*len(pairs)))**2 for j in (1,2,3)) if pairs else None
    observed=sum(p_i)/len(p_i) if p_i else None
    kappa=(observed-expected)/(1-expected) if expected is not None and expected<1 else None
    return {"n_interviews":len(pairs),"unanimous":counts["unanimous"],"two_agree":counts["two_agree"],
            "all_different":counts["all_different"],"unanimous_fraction":ratio(counts["unanimous"],len(pairs)),
            "fleiss_kappa":kappa,"fleiss_observed_agreement":observed,"fleiss_expected_agreement":expected,
            "note":"Fleiss' kappa uses nominal categories, all three ratings per interview; undefined if every vote is the same category globally. ICC remains optional under same-rater/interval assumptions.",
            "rows":rows}


def paired_behavior(pairs, cache, *, iterations=1000, seed=42):
    """Compute interview minus baseline for each participant using app quality gates."""
    detail=[]
    for b,i in pairs:
        bc=cache.get(b.id,{})
        ic=cache.get(i.id,{})
        bm=(bc.get("measurements") or {}) if bc.get("status")=="ok" else {}
        im=(ic.get("measurements") or {}) if ic.get("status")=="ok" else {}
        differences=compare(im,bm) if bm and im else {}
        for modality, features in SPECS.items():
            for feature,(_,label,unit) in features.items():
                # Keep invalid features in the denominator; preserve coverage counts.
                x=bm.get("modalities",{}).get(modality,{}).get(feature,{})
                y=im.get("modalities",{}).get(modality,{}).get(feature,{})
                diff=differences.get(f"{modality}.{feature}")
                detail.append({"participant_id":i.participant,"baseline_id":b.id,"interview_id":i.id,
                               "human_label":i.confidence_class,"human_mean_rating":i.rating,
                               "modality":modality,"feature":feature,"label":label,"unit":unit,
                               "baseline_value":finite(x.get("value")),"interview_value":finite(y.get("value")),
                               "baseline_valid_windows":x.get("valid_windows"),"baseline_total_windows":x.get("total_windows"),
                               "interview_valid_windows":y.get("valid_windows"),"interview_total_windows":y.get("total_windows"),
                               "difference_interview_minus_baseline":diff["difference"] if diff is not None else None,
                               "status":"paired" if diff is not None else "unavailable",
                               "baseline_inference_status":bc.get("status","missing"),"interview_inference_status":ic.get("status","missing")})
    groups=defaultdict(list)
    for row in detail:groups[(row["modality"],row["feature"])].append(row)
    summaries=[]
    for (modality,feature),rows in groups.items():
        included=[r for r in rows if r["status"]=="paired"]
        deltas=[r["difference_interview_minus_baseline"] for r in included]
        ci=cluster_ci([(r["participant_id"],0.,r["difference_interview_minus_baseline"]) for r in included],
                      lambda _y,p:median(p),iterations=iterations,seed=seed)
        summaries.append({"modality":modality,"feature":feature,"label":rows[0]["label"],"unit":rows[0]["unit"],
                          "participants_expected":len(rows),"valid_pairs":len(included),"coverage":ratio(len(included),len(rows)),
                          "median_baseline":median(r["baseline_value"] for r in included) if included else None,
                          "median_interview":median(r["interview_value"] for r in included) if included else None,
                          "median_paired_difference":median(deltas) if deltas else None,
                          "median_difference_ci_low":ci["low"] if ci else None,"median_difference_ci_high":ci["high"] if ci else None,
                          "increase":sum(d>0 for d in deltas),"decrease":sum(d<0 for d in deltas),"unchanged":sum(d==0 for d in deltas)})
    return {"detail":detail,"summary":summaries,
            "note":"Median of per-participant differences; same version, at least three usable baseline windows and at least 50% coverage in both recordings. Unavailable values are not zeros. All changes are descriptive, not causal pressure effects or validated confidence/behavior thresholds."}


def attach_protocol(report, pairs, cache, audit, *, iterations=1000, seed=42):
    report["paired_protocol"]={**audit,"rater_details":rater_details(pairs),
                               "paired_behavior":paired_behavior(pairs,cache,iterations=iterations,seed=seed)}
    report["limitations"].extend([
        "The four interview questions are one rated five-minute protocol recording, not four independent labels. Baselines are deliberately unrated.",
        "Baseline/interview comparisons are descriptive; fixed order, task, duration, and interviewer speech may confound interpretation. Review speech source before interpreting audio.",
        "Three overall ratings cannot independently validate the ability, assurance or willingness constructs, or determine the need for a specific coaching exercise."
    ])


def write_protocol_reports(out, report):
    from .reporting import write_csv
    data=report["paired_protocol"]
    write_csv(out/"protocol_recordings.csv",data["duration_audit"],
              ["participant_id","recording_id","context","planned_duration_s","video_duration_s","video_minus_planned_s","separate_audio_duration_s","audio_minus_video_s","duration_status","sync_confirmed"])
    write_csv(out/"protocol_rater_consensus.csv",data["rater_details"]["rows"],
              ["participant_id","baseline_id","interview_id","rater_1","rater_2","rater_3","mean_rating","overall_label","agreement_pattern","rater_range"])
    for filename,rows in (("paired_behavioral_changes.csv",data["paired_behavior"]["detail"]),
                          ("paired_behavioral_summary.csv",data["paired_behavior"]["summary"])):
        # Strict protocol always contains ≥1 pair, so both tables have rows.
        write_csv(out/filename,rows,list(rows[0]))
    notes=["","## Paired baseline/interview protocol","",
           f"Complete participant pairs: {data['participant_pairs']}; rated interviews: {data['rated_interviews']}; individual ratings: {data['human_ratings']}.",
           f"Unrated baselines: {data['baseline_recordings']}; target durations: 120 s baseline and 300 s interview.",
           "Four fixed questions belong to a single overall-rated interview.",
           f"Rater agreement patterns: {data['rater_details']['unanimous']} unanimous, {data['rater_details']['two_agree']} two agree, {data['rater_details']['all_different']} all different.",
           "Fleiss kappa: "+("N/A" if data["rater_details"]["fleiss_kappa"] is None else f"{data['rater_details']['fleiss_kappa']:.3f}")+".",
           "",data["duration_note"],data["paired_behavior"]["note"],
           "See protocol_recordings.csv, protocol_rater_consensus.csv, paired_behavioral_changes.csv and paired_behavioral_summary.csv."]
    with (out/"summary.md").open("a",encoding="utf-8") as f:f.write("\n".join(notes)+"\n")
