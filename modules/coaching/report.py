"""Evidence-based, descriptive coaching. Review triggers are prototype heuristics,
not validated normative standards, confidence thresholds, or clinical judgments.
"""
from .metrics import compare, metric_value, SPECS, baseline_usable, finite

# Each direction has its own message, a simple action and an achievable drill.
# Absolute triggers are deliberately limited to directly interpretable units
# for first-time users. Scale-dependent signals use personal baselines only.
# Neither source establishes that a person's behavior is intrinsically bad.
def rule(group, direction, title, usual, initial, why, tip, exercise, steps,
         target, duration, change, absolute=None, relative=None):
    return dict(group=group, direction=direction, title=title, usual=usual,
                initial=initial, why=why, recommendation=tip, exercise=exercise,
                steps=steps, target=target, duration_s=duration, change=change,
                absolute=absolute, relative=relative)

RULES = {
    ("audio", "speech_rate_wpm"): (
        rule("pace","high","Slow down slightly",
             "You spoke faster than your usual pace.",
             "Your measured speaking pace was fast in this recording.",
             "A little more time between ideas can help a listener follow your explanation.",
             "Say one idea at a time and take a short breath before the next.",
             "One idea, one pause",
             ["Choose a familiar topic.", "Explain it in three short sentences.", "Pause briefly between sentences; repeat the answer naturally."],
             "Try a slightly slower pace than this answer, without stretching words.", 30, 30, 180),
        rule("pace","low","Keep your explanation flowing",
             "You spoke more slowly than your usual pace.",
             "Your measured speaking pace was slow in this recording.",
             "A steady flow can make an answer easier to follow, while thoughtful pauses are fine.",
             "Group your thoughts into short phrases instead of speeding through individual words.",
             "Three-point answer",
             ["Write three keywords.", "Explain each keyword in a complete sentence.", "Join the sentences with simple transitions."],
             "Aim for a slightly more continuous answer while staying comfortable.", 30, 30, 95),
    ),
    ("audio","fillers_per_min"): (
        rule("fillers","high","Replace filler words with short pauses",
             "More filler words were detected than in your usual practice.",
             "Several filler words were detected per minute.",
             "Frequent 'um' or 'uh' can distract from your main point. Speech recognition can miss or misidentify fillers.",
             "When you need time to think, pause quietly instead of filling the gap.",
             "Silent-pause drill",
             ["Pick a simple interview question.", "Answer it once in 30 seconds.", "Repeat it, replacing any 'um' or 'uh' you notice with a brief silent pause."],
             "Try fewer detected fillers per minute on the next comparable answer, not zero fillers.", 60, 3, 5),
    ),
    ("audio","pause_mean_s"): (
        rule("pauses","high","Make pauses more intentional",
             "Your detected pauses were longer than your usual pauses.",
             "Some detected pauses were relatively long.",
             "Thoughtful pauses are useful; long gaps within a phrase can interrupt the thread of an answer.",
             "Pause between complete ideas rather than stopping repeatedly mid-sentence.",
             "Pause at the full stop",
             ["Prepare two short points.", "Say each point in a complete sentence.", "Take a comfortable breath between points and continue."],
             "Aim for more intentional pauses; review the marked moment rather than eliminating silence.", 30, .4, 1.2),
    ),
    ("audio","pause_ratio"): (
        rule("pauses","high","Keep your thoughts connected",
             "You spent more of your speaking span in detected pauses than usual.",
             "A large share of the speaking span was detected as pauses.",
             "A simple answer structure can help you resume after a pause.",
             "Use a short outline: answer, example, conclusion.",
             "Answer-example-conclusion",
             ["Choose an interview question.", "Give a direct answer.", "Add one example and finish with the main takeaway."],
             "Try a more connected response, with comfortable pauses between ideas.", 45, .15, .40),
    ),
    ("audio","f0_std_semitones"): (
        rule("voice","low","Give key words a little emphasis",
             "Your pitch varied less than it usually does.",
             None,
             "Natural emphasis can help listeners notice important parts of a sentence.",
             "Emphasize the key word in each idea without forcing your pitch.",
             "Emphasize the key word",
             ["Choose three short sentences.", "Underline the important word in each.", "Read them with comfortable, natural emphasis."],
             "Listen for a clearer key-word emphasis, rather than aiming at a particular pitch.", 30, 1.5),
        rule("voice","high","Use a comfortable speaking tone",
             "Your pitch varied more than it usually does.",
             None,
             "Intentional emphasis can be more useful than constantly changing tone.",
             "Keep your everyday speaking voice and emphasize only the key point.",
             "Natural-tone replay",
             ["Say a short answer as if speaking to a friend.", "Repeat and emphasize one key idea.", "Listen back for a comfortable, natural sound."],
             "Compare the two answers for clarity; pitch variation itself is not a problem.", 30, 1.5),
    ),
    ("audio","energy_std_db"): (
        rule("volume","high","Keep a consistent speaking volume",
             "Your measured audio level changed more than usual.",
             None,
             "Changes in microphone distance or room noise can affect recorded volume as well as your voice.",
             "Keep a comfortable distance from the microphone and speak naturally.",
             "Consistent mic-distance drill",
             ["Check that the microphone is positioned comfortably.", "Say three sentences at your everyday volume.", "Replay and listen for distracting jumps in recorded loudness."],
             "Try a steadier recording level using the same microphone setup, without forcing your voice.", 30, 3),
    ),
    ("facial","eye_contact_ratio"): (
        rule("gaze","low","Return your gaze toward the camera",
             "You appeared to look toward the camera less than usual.",
             "You appeared to spend much of this recording looking away from the camera.",
             "Occasional camera-facing gaze can help a remote listener feel addressed. Looking away to think is normal.",
             "Put the interviewer near your camera and return your gaze when sharing the main point.",
             "Look, think, return",
             ["Place a small reminder near your webcam.", "Answer a question, letting your eyes move naturally while thinking.", "Return your gaze toward the camera for the key sentence."],
             "Try a little more camera-facing gaze at key moments; no need to stare at the camera.", 30, .20, .45),
    ),
    ("facial","gaze_variability"): (
        rule("gaze","high","Reduce unnecessary gaze shifts",
             "Your gaze appeared to shift more than usual.",
             None,
             "Changes in camera-relative gaze can suggest a moment to review; this is not a count of eye movements.",
             "Keep your main point of focus near the interviewer, allowing natural breaks.",
             "Look, think, return",
             ["Place a reminder near the webcam.", "Answer one question and look away naturally to think.", "Return toward the webcam for your final sentence."],
             "Try a steadier gaze during the main point, then review the next camera-facing estimate.", 30, .03, relative=.50),
    ),
    ("facial","yaw_std_deg"): (
        rule("head","high","Reduce unnecessary side-to-side head movement",
             "Your head appeared to move from side to side more than usual.",
             "Your head appeared to turn from side to side during the recording.",
             "Movement can be expressive, but repeated or unnecessary turns may make a video answer harder to follow.",
             "Face the interviewer for the main idea; let natural nods and gestures happen.",
             "Face-forward explanation",
             ["Set your camera at a comfortable eye level.", "Explain a familiar idea in 30 seconds.", "Replay and notice whether you repeatedly turn away during important sentences."],
             "Try slightly less side-to-side variation on the next comparable recording, without holding your head rigid.", 30, 6, 12),
    ),
    ("facial","pitch_std_deg"): (
        rule("head","high","Reduce unnecessary up-and-down head movement",
             "Your head appeared to move up and down more than usual.",
             "Your head angle changed up and down during the recording.",
             "Natural nods are fine. Review whether frequent changes in head angle distract from your main point.",
             "Keep your camera at a comfortable height and let your head settle between gestures.",
             "Comfortable head-position drill",
             ["Adjust the screen to a comfortable height.", "Explain one point in a short answer.", "Replay, noticing when moving your head supports or distracts from that point."],
             "Try slightly less up-and-down variation during your key sentences, not perfect stillness.", 30, 6, 10),
    ),
    ("posture","shoulder_instability"): (
        rule("body_motion","high","Settle into a comfortable posture",
             "Your shoulder position varied more than usual.",
             None,
             "Repeated shifting may be distracting, though movement and accessibility needs are normal.",
             "Choose a supported seated or standing position and move naturally when emphasizing ideas.",
             "Comfortable-position drill",
             ["Adjust your chair or standing position.", "Relax your shoulders and answer a short question.", "Replay and check whether any repeated shifts distract from your explanation."],
             "Try fewer unnecessary posture shifts using the same camera framing.", 30, .03, relative=.50),
    ),
    ("posture","movement_speed"): (
        rule("body_motion","high","Use more intentional body movement",
             "Your upper body appeared to move around more than usual.",
             None,
             "Movement can support your message; review whether repeated shifting draws attention away from it.",
             "Use natural gestures for important points and return to a comfortable resting position.",
             "One gesture, one idea",
             ["Choose three short ideas.", "Use a comfortable gesture when it helps explain an idea.", "Return to a comfortable position between ideas."],
             "Look for fewer distracting repeated shifts, not reduced movement at all costs.", 45, .05, relative=.50),
    ),
    ("posture","shoulder_tilt_deg"): (
        rule("alignment","high","Check your shoulder position and camera",
             "Your estimated shoulder angle differed from your usual position.",
             "Your estimated shoulders appeared noticeably angled in the camera view.",
             "Camera angle, body position and individual differences all affect this measurement.",
             "Check camera level and choose a comfortable supported posture.",
             "Comfortable camera alignment",
             ["Level your camera if possible.", "Settle into a position that feels natural.", "Answer a short question and review the framing."],
             "Check whether the next comparable recording shows a comfortable setup. Do not force symmetry.", 30, 8, 15),
    ),
    ("posture","head_tilt_abs"): (
        rule("alignment","high","Check your head position and camera",
             "Your estimated head tilt was greater than usual.",
             "Your estimated head angle was noticeably tilted in the camera view.",
             "Camera position and natural head posture can influence this estimate.",
             "Adjust the camera if needed and use a comfortable head position.",
             "Camera-height check",
             ["Place the screen at a comfortable height.", "Say a few sentences naturally.", "Review your framing and adjust only if comfortable."],
             "Aim for a comfortable, consistent camera setup, not a fixed head angle.", 30, 8, 18),
    ),
    ("posture","torso_lean_deg"): (
        rule("alignment","high","Check how you are positioned",
             "Your estimated torso angle was greater than usual.",
             "Your estimated torso appeared tilted in the camera view.",
             "Camera alignment and seating position influence the measured angle.",
             "Choose a supported, comfortable posture and center the camera on your upper body.",
             "Supported-position practice",
             ["Set your camera to show your upper body.", "Sit or stand in a comfortable supported position.", "Explain one point and review how the framing looks."],
             "Use a consistent camera setup and a comfortable body position on your next recording.", 30, 8, 18),
    ),
}

def _candidate(mode, key, value, ref, definition):
    value = finite(value)
    if value is None:
        return None
    direction = definition["direction"]
    sign = 1 if direction == "high" else -1
    baseline = finite((ref or {}).get("baseline"))
    # These position angles may be signed. Magnitude is the relevant signal.
    if mode == "posture" and key in ("shoulder_tilt_deg","torso_lean_deg","head_tilt_abs"):
        measurement = abs(value)
        reference = abs(baseline) if baseline is not None else None
    else:
        measurement, reference = value, baseline
    threshold = definition["change"]
    if reference is not None and definition["relative"]:
        threshold = max(threshold, abs(reference) * definition["relative"])
    delta = sign * (measurement-reference) if reference is not None else None
    absolute = definition["absolute"]
    personal = delta is not None and delta >= threshold
    starter = absolute is not None and sign*(measurement-absolute) >= 0
    # Personal deviations and absolute review triggers are distinct evidence.
    if not personal and not starter:
        return None
    basis = "personal_baseline" if personal else "starter_review"
    _, label, unit = SPECS[mode][key]
    if personal:
        change = measurement-reference
        if unit == "ratio":
            difference = f"{abs(change)*100:.0f} percentage points"
        else:
            difference = f"{abs(change):.1f} {unit}"
        evidence = f"{label} was {difference} {'higher' if change>0 else 'lower'} than your baseline."
        if measurement != value or reference != baseline:
            evidence = f"{label} magnitude was {difference} {'higher' if change>0 else 'lower'} than your baseline."
        strength = delta/max(threshold,1e-9)
    else:
        evidence = f"{label}: {value*100:.0f}%" if unit=="ratio" else f"{label}: {value:.2f} {unit}"
        strength = 1 + max(0,sign*(measurement-absolute))/max(abs(absolute),1e-9)
    return {
        "mode":mode,"key":key,"label":label,"value":value,"baseline":baseline,"unit":unit,
        "observation":evidence,"simple_observation":definition["usual"] if personal else definition["initial"],
        "title":definition["title"],"why":definition["why"],"recommendation":definition["recommendation"],
        "exercise":definition["exercise"],"exercise_steps":definition["steps"],"target":definition["target"],
        "duration_s":definition["duration_s"],"group":definition["group"],"basis":basis,
        "threshold":threshold if personal else absolute,"direction":direction,"review_priority":round(strength,3),
    }

def _best(mode,key,value,ref):
    candidates=[p for d in RULES.get((mode,key),()) if (p:=_candidate(mode,key,value,ref,d))]
    if not candidates:
        return None
    # A very fast current pace should not receive "speed up" merely because
    # the baseline was even faster (and vice versa). Resolve opposing signals
    # using the observed starter band, while retaining the baseline comparison.
    if key == "speech_rate_wpm" and len(candidates)>1:
        if value >= 180:
            candidates=[c for c in candidates if c["direction"]=="high"]
        elif value <= 95:
            candidates=[c for c in candidates if c["direction"]=="low"]
    return max(candidates,key=lambda p:p["review_priority"]) if candidates else None

def observation(mode,key,value,baseline):
    """Compatibility helper: produce a directional, grounded review prompt."""
    return _best(mode,key,value,{"baseline":baseline} if baseline is not None else None)

def _covered(metric):
    valid=metric.get("valid_windows",0) or 0
    total=metric.get("total_windows",0) or 0
    return valid>0 and total>0 and valid/total>=.5 and finite(metric.get("value")) is not None

def build_report(summary, rows, baseline=None, context="general", separate_audio=False, audio_rows=None):
    comparisons=compare(summary,baseline)
    observations,events=[],[]
    modalities=summary.get("modalities",{})
    for mode,key in RULES:
        m=modalities.get(mode,{}).get(key,{})
        # Avoid highlighting a shaky estimate from predominantly missing windows.
        if not _covered(m):
            continue
        c=comparisons.get(f"{mode}.{key}")
        reference=(baseline or {}).get("modalities",{}).get(mode,{}).get(key,{})
        if not _covered(reference):
            c=None
        item=_best(mode,key,m["value"],c)
        source=audio_rows if mode=="audio" and audio_rows is not None else rows
        last=None
        for row in source:
            v=metric_value(row,mode,key)
            ev=_best(mode,key,v,c)
            start,end=finite(row.get("w_start")),finite(row.get("w_end"))
            if not ev or start is None or end is None or end<=start:
                last=None
                continue
            if last and last["end_s"]>=start and last["direction"]==ev["direction"] and last["basis"]==ev["basis"]:
                last["end_s"]=max(last["end_s"],end)
                last["observation"]=f"{ev['label']} met the review rule throughout this combined interval."
                continue
            last={**ev,"start_s":start,"end_s":end,"higher":ev["direction"]=="high",
                  "timeline":"separate_audio" if mode=="audio" and separate_audio else "video"}
            events.append(last)
        own=[e for e in events if e["mode"]==mode and e["key"]==key]
        # Not every useful moment dominates the session median. Show an isolated
        # measured segment as a review moment, without generalizing to the person.
        if item is None and own:
            best=max(own,key=lambda e:e["review_priority"])
            item={**best,"simple_observation":"At a marked moment: "+(best["simple_observation"] or "").lower(),
                  "segment_only":True}
        if item:
            item["valid_windows"]=m["valid_windows"];item["total_windows"]=m["total_windows"]
            item["moments"]=[{"start_s":e["start_s"],"end_s":e["end_s"],"timeline":e["timeline"]}
                             for e in own if e["direction"]==item["direction"]][:3]
            observations.append(item)
    events.sort(key=lambda e:(e["timeline"],e["start_s"],e["key"]))
    observations.sort(key=lambda x:(bool(x.get("segment_only")), -x["review_priority"], x["mode"], x["key"]))
    # Different measured signals can describe the same coaching goal. Show the
    # strongest one per target instead of repeating head or gaze instructions.
    tips=[]
    for item in observations:
        if any(t["group"]==item["group"] for t in tips):
            continue
        tips.append(item)
    context_tips={
        "interview":"Answer the question directly, then give a concrete example and result.",
        "viva":"Explain the method, justification, evidence and limitation.",
        "presentation":"State the main message, explain supporting evidence, then summarize.",
        "baseline":"Use the same microphone, camera and speaking setup when possible.",
    }
    quality={}
    for mode,measurements in modalities.items():
        quality[mode]={"available":any(_covered(m) for m in measurements.values()),
                       "valid_measurements":sum(_covered(m) for m in measurements.values()),
                       "total_measurements":len(measurements)}
    return {
        "version":"actionable-coaching-v2",
        "method":"Local descriptive coaching v2; personal comparisons and illustrative starter review triggers, not scientific confidence cut-offs.",
        "baseline_available":bool(comparisons),"baseline_usable":baseline_usable(summary),
        "comparisons":comparisons,"observations":observations,"events":events,"practice_tips":tips,
        "quality":quality,
        "context_tip":context_tips.get(context,"Speak naturally and review the recording for clarity."),
        "next_goal":tips[0]["recommendation"] if tips else "Record another response naturally and review clarity and comfort.",
        "limitations":"Measures observable behavior only. ASR, camera-facing gaze, head and posture are estimates, not counts of movements or evidence of internal confidence. Review rules are illustrative; adapt advice to your needs and context.",
    }
