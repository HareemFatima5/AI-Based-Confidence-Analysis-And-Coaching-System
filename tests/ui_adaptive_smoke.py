"""Browser smoke test with deterministic mock API; no actual LLM or model inference."""
import os
import json
import sys
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.coaching.interviewer import generate_questions, answer_feedback
from modules.coaching.metrics import summarize
from modules.coaching.report import build_report

GENDER = os.getenv("TEST_INTERVIEWER_GENDER", "female")
assert GENDER in ("female", "male")
EXPECTED_VOICE = "Microsoft David" if GENDER == "male" else "Microsoft Zira"
OTHER_VOICE = "Microsoft Zira" if GENDER == "male" else "Microsoft David"
TOPIC = "Model evaluation and data leakage"
TRANSCRIPT = "I would compare the F1 score with a majority class baseline and keep the test set separate."
BANK = generate_questions("interview", TOPIC, "advanced", 3, chat=lambda *_: {"questions": [
    {"text": "How would you evaluate a classifier on an imbalanced dataset?", "tip": "Discuss metrics and baselines."},
    {"text": "What is target leakage and how would you detect it?", "tip": "Describe train and test separation."},
    {"text": "How would you design a trustworthy held-out evaluation?", "tip": "Describe your splitting strategy."},
]})
LLM_RESPONSE = {
    "strength": "You described a baseline and separate test set.",
    "improvement": "Explain how class imbalance affects the metric.",
    "evidence": "the F1 score with a majority class baseline",
    "follow_up": "Why is macro F1 useful when classes are imbalanced?",
    "tip": "Explain how each class contributes.",
}
FOLLOWUP = answer_feedback("interview", TOPIC, "advanced", BANK[0], TRANSCRIPT,
                           BANK, chat=lambda *_: LLM_RESPONSE)["follow_up_question"]
metrics = summarize([])
results = {}
submissions = []
user = {"id": 1, "full_name": "Demo learner", "email": "demo@example.invalid", "practice_goal": "interview"}


def handler(route):
    req = route.request
    path = req.url.split("/api/")[1]
    if path == "me":
        out = user
    elif path == "baseline":
        out = None
    elif path == "sessions":
        out = {"items": list(results.values())}
    elif path == "practice/interviewer":
        out = {"enabled": True, "provider": "Ollama (local)", "model": "llama3.2:3b"}
    elif path == "practice/runs":
        data = req.post_data_json
        assert data == {"mode": "interview", "topic": TOPIC, "difficulty": "advanced", "count": 3, "consent": True}, data
        out = {"id": "adaptive-run-1", "items": BANK, "topic": TOPIC, "difficulty": "advanced", "model": "llama3.2:3b"}
    elif path == "sessions/analyze":
        body = req.post_data_buffer.decode("utf8", "replace")
        assert "adaptive-run-1" in body
        q = next(q for q in [*BANK, FOLLOWUP] if q["id"] in body)
        submissions.append(q["id"])
        is_audio = "answer.wav" in body
        sid = "answer-" + str(len(submissions))
        review = answer_feedback("interview", TOPIC, "advanced", q, TRANSCRIPT, BANK, chat=lambda *_: LLM_RESPONSE)
        if q["id"] == BANK[0]["id"]:
            review["follow_up_question"] = FOLLOWUP
        if q["id"] in (BANK[1]["id"], BANK[2]["id"]):
            review.pop("follow_up_question", None)
        results[sid] = {"id": sid, "session_type": "interview", "question_text": q["text"],
                        "status": "completed", "practice_run_id": "adaptive-run-1", "media_kind": "audio" if is_audio else "video",
                        "created_at": "2026-12-19T12:00:00Z", "result": {
                            "interview": {"topic": TOPIC, "difficulty": "advanced", "model": "llama3.2:3b"},
                            "transcript": {"status": "ok", "text": TRANSCRIPT}, "content_feedback": review,
                            "behavioral_metrics": metrics, "coaching": build_report(metrics, [], context="interview"),
                            "audio_aligned": True, "fusion_validated": False}}
        out = {"id": sid, "status": "queued"}
    elif path.endswith("/media"):
        return route.fulfill(status=404, body="")
    elif path.startswith("sessions/"):
        out = results[path.split("/")[1]]
    else:
        return route.fulfill(status=404, body="{}")
    route.fulfill(json=out)


server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(ROOT / "frontend/dist")))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"), headless=True, args=["--no-sandbox", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    # Deterministic browser speech events; not a test of installed voices.
    page.add_init_script("""
        window.__spoken = [];
        window.__cameraCalls = 0; window.__voiceNames = [];
        window.__voices = [{name:"Microsoft David",lang:"en-US",voiceURI:"david",localService:true},{name:"Microsoft Zira",lang:"en-US",voiceURI:"zira",localService:true},{name:"Unknown English voice",lang:"en-US",voiceURI:"unknown",localService:true}];
        let current;
        Object.defineProperty(window, 'speechSynthesis', {value: {
            speak(u) { current = u; window.__spoken.push(u.text); window.__voiceNames.push(u.voice?.name); u.onstart?.(); },
            cancel() { current = null; },
            getVoices() { return window.__voices; }
        }});
        Object.defineProperty(window, 'SpeechSynthesisUtterance', {
            value: class { constructor(text) { this.text = text; } }
        });
        window.finishVoice = () => current?.onend?.();
        if (navigator.mediaDevices) {
            const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = (...args) => {
                window.__cameraCalls++;
                return real(...args);
            };
        }
    """)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**/api/**", handler)
    page.goto(f"http://127.0.0.1:{server.server_port}")
    page.get_by_role("button", name="Start practice →").click()
    # Switching profiles filters the matching voices; unknown voices never play.
    opposite = "female" if GENDER == "male" else "male"
    page.get_by_role("radio", name=opposite.capitalize() + " interviewer", exact=True).check()
    opposite_options = page.get_by_label(opposite.capitalize() + " interviewer voice").locator("option").all_text_contents()
    assert any(OTHER_VOICE in option for option in opposite_options)
    assert not any(EXPECTED_VOICE in option for option in opposite_options)
    page.get_by_role("button", name="Preview " + opposite + " voice", exact=True).click()
    page.wait_for_function("window.__voiceNames.length === 1")
    assert page.evaluate("window.__voiceNames[0]") == OTHER_VOICE
    # Switching mid-preview stops the old voice and clears the selection.
    page.get_by_role("radio", name=GENDER.capitalize() + " interviewer", exact=True).check()
    filtered_options = page.get_by_label(GENDER.capitalize() + " interviewer voice").locator("option").all_text_contents()
    assert any(EXPECTED_VOICE in option for option in filtered_options)
    assert not any(OTHER_VOICE in option or "Unknown English voice" in option for option in filtered_options)
    # If the chosen voice disappears, do not speak with the opposite profile.
    page.evaluate("(name)=>{window.__allVoices=window.__voices;window.__voices=window.__voices.filter(v=>v.name!==name)}", EXPECTED_VOICE)
    page.get_by_role("button", name="Preview " + GENDER + " voice", exact=True).click()
    page.get_by_text("No recognized English " + GENDER + " voice is installed.",exact=False).wait_for()
    assert page.evaluate("window.__voiceNames.length")==1
    page.evaluate("window.__voices=window.__allVoices;window.__spoken=[];window.__voiceNames=[]")
    page.get_by_label("Interviewer type").select_option("adaptive")
    page.get_by_label("Topic to prepare").fill(TOPIC)
    page.get_by_label("Difficulty").select_option("advanced")
    page.get_by_text("I consent to local speech transcription and storage of my transcript and AI content feedback.").click()
    page.get_by_text("I consent to automatically upload, store and analyze each answer",exact=False).click()
    page.get_by_role("button", name="Generate topic questions →").click()
    page.get_by_text(BANK[0]["text"], exact=True).wait_for()
    page.get_by_text("Asking question…", exact=True).wait_for()
    assert page.evaluate("window.__spoken") == [BANK[0]["text"]]
    assert page.evaluate("window.__voiceNames") == [EXPECTED_VOICE]
    page.get_by_alt_text(GENDER.capitalize()+" virtual ConfiCoach interviewer").wait_for()
    assert page.get_by_role("button", name="Start answer").is_disabled()
    assert page.evaluate("window.__cameraCalls") == 1
    assert page.locator(".call-self video").evaluate("(v)=>v.srcObject.getAudioTracks().every(t=>!t.enabled)")
    screenshots = os.getenv("SMOKE_SCREENSHOT_DIR")
    # Main tile is the user's live preview; interviewer is in the upper-right.
    def check_live_layout():
        main = page.locator(".call-video").bounding_box()
        learner = page.locator(".call-self").bounding_box()
        avatar = page.locator(".call-interviewer").bounding_box()
        assert main and learner and avatar
        assert abs(learner["width"] - main["width"]) < 2
        assert abs(learner["height"] - main["height"]) < 2
        assert avatar["width"] < main["width"] * .4
        assert avatar["x"] > main["x"] + main["width"] * .5
        assert abs(avatar["y"] - main["y"]) < 20
    check_live_layout()
    if screenshots:
        page.screenshot(path=str(Path(screenshots) / (GENDER+"-live-call.png")))
    page.set_viewport_size({"width": 390, "height": 844})
    check_live_layout()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if screenshots:
        page.screenshot(path=str(Path(screenshots) / (GENDER+"-live-call-mobile.png")), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 900})
    assert page.evaluate("window.__cameraCalls") == 1
    page.evaluate("window.finishVoice()")
    page.get_by_role("button", name="Finish answer").wait_for()
    assert page.locator(".call-self video").evaluate("(v)=>v.srcObject.getAudioTracks().every(t=>t.enabled)")
    page.get_by_role("button", name="Switch to dark mode").click()
    assert page.locator('html').get_attribute('data-theme') == 'dark'
    assert page.evaluate("window.__cameraCalls") == 1
    assert page.locator(".call-self video").evaluate("(v)=>v.srcObject.getAudioTracks().every(t=>t.enabled)")
    page.get_by_role("button", name="Finish answer").wait_for()
    # Record live and automatically upload. Existing analysis has a 10s minimum.
    page.wait_for_timeout(10200)
    page.get_by_role("button", name="Finish answer").click()
    page.get_by_text("Question 1 of 3 · Follow-up").wait_for()
    page.get_by_text(FOLLOWUP["text"], exact=True).wait_for()
    page.get_by_text("Asking question…", exact=True).wait_for()
    assert page.evaluate("window.__cameraCalls") == 1
    assert page.locator(".call-self video").evaluate("(v)=>v.srcObject.getAudioTracks().every(t=>!t.enabled)")
    assert page.get_by_role("heading",name="Answer content & follow-up").count()==0
    # Switch to recorded answer within the *same call*; select audio and
    # video files and verify automatic submission with no per-answer CTA.
    page.get_by_role("button",name="Use recorded answer").click()
    assert page.locator(".live-layout").count() == 0
    main = page.locator(".call-video").bounding_box()
    avatar = page.locator(".call-interviewer").bounding_box()
    assert main and avatar and abs(main["width"] - avatar["width"]) < 2
    page.get_by_label("Choose video or audio").set_input_files({"name":"answer.wav","mimeType":"audio/wav","buffer":b"fake audio"})
    page.get_by_text(BANK[1]["text"], exact=True).wait_for()
    page.get_by_label("Choose video or audio").set_input_files({"name":"answer.webm","mimeType":"video/webm","buffer":b"fake video"})
    page.get_by_text(BANK[2]["text"], exact=True).wait_for()
    page.get_by_label("Choose video or audio").set_input_files({"name":"answer.webm","mimeType":"video/webm","buffer":b"fake video"})
    page.get_by_text("You recorded 4 answers.", exact=False).wait_for()
    assert submissions == [BANK[0]["id"], FOLLOWUP["id"], BANK[1]["id"], BANK[2]["id"]], submissions
    assert page.evaluate("window.__spoken") == [BANK[0]["text"], FOLLOWUP["text"], BANK[1]["text"], BANK[2]["text"]]
    assert page.evaluate("window.__voiceNames") == [EXPECTED_VOICE]*4
    assert page.evaluate("window.__cameraCalls") == 1
    page.get_by_role("button",name="Answer 2 Review recording and coaching").click()
    page.get_by_role("heading",name="Answer content & follow-up").wait_for()
    page.get_by_role("heading", name="Estimate not available yet").wait_for()
    assert "Missing results are not interpreted as low confidence" in page.get_by_label("Confidence outlook").inner_text()
    assert page.locator(".media-panel audio").count()==1
    page.get_by_text("View automatic answer transcript").click()
    page.get_by_text(TRANSCRIPT,exact=True).wait_for()
    assert not errors, errors
    page.get_by_role("button", name="History & progress").click()
    page.get_by_role("heading", name="Behavioral trends").wait_for()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    browser.close()
server.shutdown()
print("PASS "+GENDER+": profile matching and fallback, custom topic, model plan, transcript, grounded follow-up, 4 answers, next planned questions, history, mobile, automatic speech, hands-free recording, automatic continuation (mock API/voice and fake devices)")
