"""Score independent labels against cached predictions and produce local reports."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from .manifest import CLASSES, GROUPS
from .statistics import classification, regression, cluster_ci, agreement, ratio
from collections import Counter

CLASS_STREAMS=("audio","facial_3class_heuristic","facial_binary_high","posture","visual_fusion","app_fusion","full_multimodal_fusion")

def _prediction(cache,r,key):
    return cache.get(r.id,{}).get("classes",{}).get(key)

def _class_eval(rows,cache,key,truth_fn,iterations,seed,labels=CLASSES):
    labeled=[r for r in rows if truth_fn(r) is not None]
    pairs=[(r.participant,truth_fn(r),_prediction(cache,r,key)) for r in labeled if _prediction(cache,r,key) in labels]
    y=[t for _,t,_ in pairs]; p=[v for _,_,v in pairs]
    metrics=classification(y,p,labels)
    baseline="Medium" if labels==CLASSES else "Not high"
    return {"eligible_recordings":len(rows),"labeled_recordings":len(labeled),"predicted_all_recordings":sum(_prediction(cache,r,key) in labels for r in rows),
            "evaluated_recordings":len(pairs),"label_coverage":ratio(len(pairs),len(labeled)),
            "all_recording_coverage":ratio(sum(_prediction(cache,r,key) in labels for r in rows),len(rows)),
            "labeled_support":dict(Counter(truth_fn(r) for r in labeled)),"metrics":metrics,
            "fixed_baseline":baseline,"fixed_baseline_metrics":classification(y,[baseline]*len(y),labels),
            "macro_f1_ci_95":cluster_ci(pairs,lambda y,p:classification(y,p,labels)["macro_f1"],iterations=iterations,seed=seed),
            "accuracy_ci_95":cluster_ci(pairs,lambda y,p:classification(y,p,labels)["accuracy"],iterations=iterations,seed=seed)}

def _paired(rows,cache,a,b,iterations,seed):
    pairs=[(r.participant,r.confidence_class,(_prediction(cache,r,a),_prediction(cache,r,b))) for r in rows
           if r.confidence_class in CLASSES and _prediction(cache,r,a) in CLASSES and _prediction(cache,r,b) in CLASSES]
    if not pairs:return {"n":0}
    y=[v[1] for v in pairs]; aa=[v[2][0] for v in pairs]; bb=[v[2][1] for v in pairs]
    def delta(y,p):
        return classification(y,[v[0] for v in p])["macro_f1"]-classification(y,[v[1] for v in p])["macro_f1"]
    ma,mb=classification(y,aa),classification(y,bb)
    return {"n":len(y),"participants":len({v[0] for v in pairs}),"first":ma,"second":mb,
            "macro_f1_difference_first_minus_second":ma["macro_f1"]-mb["macro_f1"],
            "paired_difference_ci_95":cluster_ci(pairs,delta,iterations=iterations,seed=seed)}

def score_records(rows,cache,annotations,*,rating_min=1.,rating_max=3.,same_raters=False,iterations=1000,seed=42,split="test",independent=False):
    rows=[r for r in rows if r.split==split and r.context!="baseline"]
    if not rows: raise ValueError("No non-baseline recordings in selected split")
    ids={r.id:r for r in rows}
    cls={}
    for key in CLASS_STREAMS:
        eligible=rows if key=="audio" else [r for r in rows if r.kind=="video"]
        truth=(lambda r:None if not r.confidence_class else "High" if r.confidence_class=="High" else "Not high") if key=="facial_binary_high" else (lambda r:r.confidence_class)
        labels=("Not high","High") if key=="facial_binary_high" else CLASSES
        cls[key]=_class_eval(eligible,cache,key,truth,iterations,seed,labels)
    specific={}
    for key,mod in [("audio","audio"),("facial_3class_heuristic","facial"),("posture","posture")]:
        eligible=rows if mod=="audio" else [r for r in rows if r.kind=="video"]
        if any(r.modality_labels.get(mod) for r in eligible):
            specific[key]=_class_eval(eligible,cache,key,lambda r:r.modality_labels.get(mod),iterations,seed)
    paired={f"{a}_vs_{b}":_paired(rows,cache,a,b,iterations,seed) for a,b in [("app_fusion","audio"),("app_fusion","posture"),("app_fusion","facial_3class_heuristic"),("full_multimodal_fusion","visual_fusion")]}
    rated=[r for r in rows if r.rating is not None]
    regpairs=[(r.participant,r.rating,cache[r.id]["audio_rating"]) for r in rated if cache.get(r.id,{}).get("audio_rating") is not None]
    y=[v[1] for v in regpairs];p=[v[2] for v in regpairs]
    raw=lambda v:rating_min+(v-1)*(rating_max-rating_min)/2
    audio_reg={"labeled_recordings":len(rated),"evaluated_recordings":len(y),"coverage":ratio(len(y),len(rated)),
               "normalized_1_to_3":regression(y,p),"original_rating_scale":regression([raw(v) for v in y],[raw(v) for v in p]),
               "fixed_midpoint_baseline":regression(y,[2.]*len(y)),
               "mae_ci_95":cluster_ci(regpairs,lambda y,p:regression(y,p)["mae"],iterations=iterations,seed=seed)}
    asr=[(r.participant,cache.get(r.id,{}).get("asr",{})) for r in rows if r.reference]
    asrok=[(g,a) for g,a in asr if a.get("status")=="ok" and a.get("words",0)>0]
    refwords=sum(a["words"] for _,a in asrok); edits=sum(a["edits"] for _,a in asrok)
    asr_report={"reference_recordings":len(asr),"evaluated_recordings":len(asrok),"coverage":ratio(len(asrok),len(asr)),
                "reference_words":refwords,"substitutions":sum(a["substitutions"] for _,a in asrok),"deletions":sum(a["deletions"] for _,a in asrok),"insertions":sum(a["insertions"] for _,a in asrok),
                "corpus_wer":ratio(edits,refwords),"wer_ci_95":cluster_ci([(g,a["words"],a["edits"]) for g,a in asrok],lambda y,p:ratio(sum(p),sum(y)),iterations=iterations,seed=seed),
                "status_counts":dict(Counter(a.get("status","unavailable") for _,a in asr))}
    coach={}
    for group in sorted(GROUPS):
        relevant=[(rid,y) for rid,g,y in annotations if g==group and rid in ids]
        pairs=[(ids[rid].participant,y,cache[rid]["coaching_flags"][group]) for rid,y in relevant if group in cache.get(rid,{}).get("coaching_flags",{})]
        y=[x[1] for x in pairs];p=[x[2] for x in pairs]
        metrics=classification(y,p,(False,True))
        coach[group]={"annotated_recordings":len(relevant),"evaluated_recordings":len(pairs),"coverage":ratio(len(pairs),len(relevant)),"metrics":metrics,
                      "positive_f1_ci_95":cluster_ci(pairs,lambda y,p:classification(y,p,(False,True))["per_class"][True]["f1"],iterations=iterations,seed=seed)}
    return {"scope":{"split":split,"independent_test_attested":bool(independent and split=="test"),
                     "recordings":len(rows),"participants":len({r.participant for r in rows}),"media_counts":dict(Counter(r.kind for r in rows)),
                     "inference_status_counts":dict(Counter(cache.get(r.id,{}).get("status","missing") for r in rows)),
                     "pair_modes":dict(Counter(cache.get(r.id,{}).get("pair_mode","unavailable") for r in rows)),
                     "active_stream_combinations":dict(Counter("+".join(cache.get(r.id,{}).get("active_streams",[])) or "none" for r in rows)),
                     "experimental_audio_recordings":sum(bool(cache.get(r.id,{}).get("audio_experimental")) for r in rows),
                     "audio_status_counts":dict(Counter(cache.get(r.id,{}).get("audio_status") or "unavailable" for r in rows)),
                     "rating_min":rating_min,"rating_max":rating_max,"bootstrap_iterations":iterations,"seed":seed},
            "rater_agreement":agreement(rows,same_raters),"classification":cls,"modality_specific_labels":specific,
            "paired_comparisons":paired,"audio_regression":audio_reg,"asr":asr_report,"coaching":coach,
            "limitations":["Labels represent human-perceived confidence, not internal confidence.",
                           "Independent test attestation is a researcher assertion; the script cannot verify overlap with unknown original training participants.",
                           "Three-class macro metrics include all three classes; absent classes contribute zero to macro precision/recall/F1. Balanced accuracy averages present classes.",
                           "Missing or withheld predictions are excluded from metric denominators and explicitly reported as lost coverage. Compare models on paired subsets.",
                           "Facial three-class outputs split the non-high class heuristically; the binary high-vs-not-high evaluation is closer to the original facial task.",
                           "Audio confidence and fixed fusion are experimental until independently validated; no pass/fail certification or probability calibration is inferred.",
                           "Behavioral coaching evaluation compares existing user-facing flag groups with independent 0/1 annotations; no new threshold is fitted.",
                           "Participant bootstrap resamples all recordings for each participant. Intervals can be unstable with few participants.",
                           "WER uses reference-word denominator, casefolding and punctuation removal; it is not a pronunciation or confidence score."]}

def write_csv(path,rows,columns):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore");writer.writeheader();writer.writerows(rows)

def write_reports(out,report,rows,cache,annotations):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"evaluation.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    selected=[r for r in rows if r.split==report["scope"]["split"] and r.context!="baseline"]
    preds=[];measures=[];flags=[];errors=[]
    ann={(rid,group):v for rid,group,v in annotations}
    for r in selected:
        v=cache.get(r.id,{})
        pred={"recording_id":r.id,"participant_id":r.participant,"context":r.context,"media_kind":r.kind,"confidence_label":r.confidence_class,
              "human_rating_raw":r.raw_rating,"human_rating_1_to_3":r.rating,"status":v.get("status","missing"),"audio_rating_1_to_3":v.get("audio_rating"),
              "audio_status":v.get("audio_status"),"audio_experimental":v.get("audio_experimental"),"streams":"+".join(v.get("active_streams",[])),
              "pair_mode":v.get("pair_mode"),"asr_status":v.get("asr",{}).get("status"),"wer":v.get("asr",{}).get("wer"),**v.get("classes",{})}
        preds.append(pred)
        for mode,fields in v.get("measurements",{}).get("modalities",{}).items():
            for key,m in fields.items(): measures.append({"recording_id":r.id,"participant_id":r.participant,"modality":mode,"feature":key,**m})
        for group in sorted(GROUPS):
            if (r.id,group) in ann or group in v.get("coaching_flags",{}):
                flags.append({"recording_id":r.id,"participant_id":r.participant,"behavior_group":group,"human_needs_coaching":ann.get((r.id,group)),
                              "app_needs_coaching":v.get("coaching_flags",{}).get(group),"basis":v.get("coaching_basis",{}).get(group)})
        if v.get("status")!="ok": errors.append({"recording_id":r.id,"status":v.get("status","missing"),"error":v.get("error")})
    cols=["recording_id","participant_id","context","media_kind","confidence_label","human_rating_raw","human_rating_1_to_3","status",*CLASS_STREAMS,"audio_rating_1_to_3","audio_status","audio_experimental","streams","pair_mode","asr_status","wer"]
    write_csv(out/"predictions.csv",preds,cols)
    write_csv(out/"behavioral_measurements.csv",measures,["recording_id","participant_id","modality","feature","label","value","unit","valid_windows","total_windows","statistic"])
    write_csv(out/"coaching_flags.csv",flags,["recording_id","participant_id","behavior_group","human_needs_coaching","app_needs_coaching","basis"])
    write_csv(out/"errors.csv",errors,["recording_id","status","error"])
    summary=[];matrices=[]
    for key,v in report["classification"].items():
        m=v["metrics"] or {}
        summary.append({"model":key,"eligible":v["eligible_recordings"],"labeled":v["labeled_recordings"],"evaluated":v["evaluated_recordings"],"coverage":v["label_coverage"],
                        "accuracy":m.get("accuracy"),"balanced_accuracy":m.get("balanced_accuracy"),"macro_f1":m.get("macro_f1"),
                        "macro_f1_ci_low":(v["macro_f1_ci_95"] or {}).get("low"),"macro_f1_ci_high":(v["macro_f1_ci_95"] or {}).get("high")})
        for i,a in enumerate(m.get("class_order",[])):
            for j,b in enumerate(m["class_order"]): matrices.append({"model":key,"actual":a,"predicted":b,"count":m["confusion_matrix"][i][j]})
    write_csv(out/"classification_summary.csv",summary,["model","eligible","labeled","evaluated","coverage","accuracy","balanced_accuracy","macro_f1","macro_f1_ci_low","macro_f1_ci_high"])
    write_csv(out/"confusion_matrices.csv",matrices,["model","actual","predicted","count"])
    coaching=[]
    for key,v in report["coaching"].items():
        m=v["metrics"] or {};pos=m.get("per_class",{}).get(True,{})
        coaching.append({"behavior_group":key,"annotated":v["annotated_recordings"],"evaluated":v["evaluated_recordings"],"coverage":v["coverage"],"precision":pos.get("precision"),"recall":pos.get("recall"),"f1":pos.get("f1")})
    write_csv(out/"coaching_summary.csv",coaching,["behavior_group","annotated","evaluated","coverage","precision","recall","f1"])
    asr_rows=[{"recording_id":r.id,"participant_id":r.participant,**cache.get(r.id,{}).get("asr",{})} for r in selected if r.reference]
    write_csv(out/"asr_summary.csv",asr_rows,["recording_id","participant_id","status","language","words","edits","substitutions","deletions","insertions","wer"])
    def fmt(v):return "N/A" if v is None else f"{v:.3f}"
    scope=report["scope"];reg=report["audio_regression"];wer=report["asr"]
    lines=["# ConfiCoach external dataset evaluation","",f"Split: {scope['split']} | Recordings: {scope['recordings']} | Participants: {scope['participants']}",
           f"Researcher attested independent test set: {scope['independent_test_attested']}",
           f"Experimental audio predictions: {scope['experimental_audio_recordings']}.", "",
           "## Classification (human-perceived confidence)", "", "| Model | N labeled | N evaluated | Coverage | Accuracy | Macro F1 |","|---|---:|---:|---:|---:|---:|"]
    for r in summary: lines.append(f"| {r['model']} | {r['labeled']} | {r['evaluated']} | {fmt(r['coverage'])} | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} |")
    lines+=["","## Continuous audio rating",f"Evaluated: {reg['evaluated_recordings']}/{reg['labeled_recordings']}; MAE: {fmt((reg['normalized_1_to_3'] or {}).get('mae'))}; RMSE: {fmt((reg['normalized_1_to_3'] or {}).get('rmse'))} (1–3 scale).",
            "", "## Speech recognition", f"Evaluated: {wer['evaluated_recordings']}/{wer['reference_recordings']}; corpus WER: {fmt(wer['corpus_wer'])}.",
            "", "## Behavior coaching", "", "| Group | Annotated | Evaluated | Precision | Recall | F1 |","|---|---:|---:|---:|---:|---:|"]
    for c in coaching:lines.append(f"| {c['behavior_group']} | {c['annotated']} | {c['evaluated']} | {fmt(c['precision'])} | {fmt(c['recall'])} | {fmt(c['f1'])} |")
    lines+=["","For confidence intervals, paired comparisons, class supports, rater agreement and original-scale regression, see evaluation.json.","","## Limitations",*["- "+x for x in report["limitations"]]]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
