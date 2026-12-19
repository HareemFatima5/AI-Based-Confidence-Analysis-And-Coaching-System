import unittest
from unittest.mock import patch
from modules.coaching import interviewer


TOPIC = "Multimodal confidence analysis"
TRANSCRIPT = "I used a Ridge regression model and compared it against a mean baseline."
QUESTION = {"id": "ai-1", "text": "How did you evaluate the model?", "kind": "planned"}


def proposed(*_):
    return {"strength": "You described a comparison baseline.",
            "improvement": "Explain the evaluation split and metrics.",
            "follow_up": "Which metric did you use to compare Ridge against the baseline?",
            "evidence": "compared it against a mean baseline",
            "tip": "Give the metric and your reasoning."}


class TestLocalInterviewer(unittest.TestCase):
    def test_topic_plan_high_yield_and_unique_ids(self):
        prompts = []
        def mock(prompt, schema, model):
            prompts.append(prompt)
            return {"questions": [{"text": x, "tip": "Explain with an example."} for x in (
                "What is the main goal of the confidence analysis project?",
                "How did you combine the modalities?",
                "How did you validate the confidence model?")]}
        out = interviewer.generate_questions("viva", TOPIC, "advanced", 3, chat=mock)
        self.assertEqual(len(out), 3)
        self.assertEqual(len({q["id"] for q in out}), 3)
        self.assertIn(TOPIC, prompts[0])
        self.assertTrue(all(q["kind"] == "planned" for q in out))

    def test_invalid_or_repeated_questions_rejected(self):
        with self.assertRaises(interviewer.InterviewerError):
            interviewer.generate_questions("viva", TOPIC, "advanced", 3,
                                          chat=lambda *_: {"questions": []})
        with self.assertRaises(interviewer.InterviewerError):
            interviewer.generate_questions("viva", TOPIC, "advanced", 3,
                                          chat=lambda *_: {"questions": [{"text": "What is Ridge regression?", "tip": "Define it"}]*3})

    def test_grounded_follow_up(self):
        result = interviewer.answer_feedback("viva", TOPIC, "advanced", QUESTION, TRANSCRIPT, chat=proposed)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["follow_up_question"]["parent_id"], QUESTION["id"])
        self.assertIn(result["follow_up_question"]["evidence"], TRANSCRIPT)
        self.assertEqual(result["follow_up_question"]["kind"], "follow_up")

    def test_invented_evidence_is_rejected(self):
        def bogus(*args):
            return {**proposed(), "evidence": "I used random forest instead"}
        result = interviewer.answer_feedback("viva", TOPIC, "advanced", QUESTION, TRANSCRIPT, chat=bogus)
        self.assertNotIn("follow_up_question", result)
        self.assertIn("follow_up_note", result)

    def test_repeat_rejected(self):
        prior = {"text": proposed()["follow_up"]}
        result = interviewer.answer_feedback("viva", TOPIC, "advanced", QUESTION, TRANSCRIPT,
                                            [prior], chat=proposed)
        self.assertNotIn("follow_up_question", result)

    def test_follow_up_one_level_only(self):
        result = interviewer.answer_feedback("viva", TOPIC, "advanced",
                                             {**QUESTION, "kind": "follow_up"}, TRANSCRIPT, chat=proposed)
        self.assertNotIn("follow_up_question", result)

    def test_insufficient_speech_skips_model(self):
        def never(*_): self.fail("LLM should not be called")
        self.assertEqual(interviewer.answer_feedback("viva", TOPIC, "advanced", QUESTION,
                                                    "um", chat=never)["status"], "insufficient_speech")

    def test_provider_error_keeps_delivery_independent(self):
        def failure(*_): raise interviewer.InterviewerError("Local model unavailable")
        self.assertEqual(interviewer.answer_feedback("viva", TOPIC, "advanced", QUESTION,
                                                    TRANSCRIPT, chat=failure)["status"], "unavailable")

    @patch.dict("os.environ", {"INTERVIEW_LLM_ENABLED": "0"}, clear=False)
    def test_disabled_default(self):
        self.assertFalse(interviewer.info()["enabled"])
        with self.assertRaises(interviewer.InterviewerError):
            interviewer.generate_questions("viva", TOPIC, "advanced", 3)

    @patch.dict("os.environ", {"INTERVIEW_LLM_MODEL": "example:cloud"}, clear=False)
    def test_cloud_model_rejected(self):
        self.assertFalse(interviewer.info()["enabled"])
        with self.assertRaises(interviewer.InterviewerError):
            interviewer.model_name()


class TestLocalTransport(unittest.TestCase):
    def test_structured_request_to_loopback(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        received = {}
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                payload = json.dumps({"message": {"content": json.dumps({"value": "valid"})}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            def log_message(self, *args):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict("os.environ", {"INTERVIEW_LLM_ENABLED": "1", "INTERVIEW_LLM_MODEL": "llama3.2:3b"}), \
                    patch.object(interviewer, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}/api/chat"):
                self.assertEqual(interviewer._chat("test data", {"type": "object"}), {"value": "valid"})
            self.assertEqual(received["model"], "llama3.2:3b")
            self.assertFalse(received["stream"])
            self.assertEqual(received["format"], {"type": "object"})
            self.assertEqual(received["messages"][1]["content"], "test data")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
