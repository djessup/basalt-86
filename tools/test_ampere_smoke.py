import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from tools import ampere_smoke


class FakeHandler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *args):
        pass

    def respond(self, body, status=200):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            self.respond({"data": [{"id": "fixture"}]})
        elif self.path == "/metrics":
            self.respond({"engine": {"version": "test", "commit": "fixture"}})
        else:
            self.respond({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.respond({"error": "not found"}, 404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        type(self).calls += 1
        if "response_format" in body:
            content = json.dumps({"a": 1, "b": "xyz"})
        elif prompt.startswith("Reply with exactly:"):
            content = "Ampere smoke test"
        else:
            content = "Example response."
        self.respond({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                      "usage": {"completion_tokens": 3, "prompt_tokens": 10}})


class SmokeTests(unittest.TestCase):
    def setUp(self):
        FakeHandler.calls = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.base = "http://127.0.0.1:" + str(self.server.server_port)

    def test_end_to_end_fixture(self):
        result = ampere_smoke.run(self.base, None, 3)
        self.assertEqual(result["model"], "fixture")
        self.assertTrue(result["exact_smoke"])
        self.assertTrue(result["deterministic"])
        self.assertTrue(result["json_ok"])
        self.assertEqual(FakeHandler.calls, 8)
        self.assertEqual(len(result["speed"]), 4)
        self.assertEqual(len(result["repeated"][0]["content_sha256"]), 64)
        self.assertGreater(result["speed"][0]["wall_completion_tokens_per_second"], 0)

    def test_cli_writes_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            with patch("sys.argv", ["ampere_smoke", "--base-url", self.base, "--out", str(out)]):
                self.assertEqual(ampere_smoke.main(), 0)
            self.assertTrue(json.loads(out.read_text())["json_ok"])

    def test_bad_model_list(self):
        with patch.object(ampere_smoke, "request_json", return_value={"data": []}):
            with self.assertRaises(ValueError):
                ampere_smoke.run(self.base, None, 3)

    def test_bad_response_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            with patch.object(ampere_smoke, "run", side_effect=ValueError("bad fixture")):
                with patch("sys.argv", ["ampere_smoke", "--out", str(out)]):
                    self.assertEqual(ampere_smoke.main(), 1)
            self.assertEqual(json.loads(out.read_text())["error"], "bad fixture")


if __name__ == "__main__":
    unittest.main()
