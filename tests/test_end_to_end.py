"""Whole-pipeline tests: the real CLI and HTTP service in a subprocess, the real
Groq SDK pointed at a local fake API, and real tools reading local sources."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAGE = (
    b"<html><head><meta charset='utf-8'><title>Glacier facts</title></head><body>"
    b"<h1>Glaciers</h1><p>Glaciers store about 69 percent of the world's fresh water.</p>"
    b"</body></html>"
)


class FakeGroq:
    """Speaks just enough of the OpenAI chat completions API for the Groq SDK."""

    def __init__(self):
        self.requests = []
        self.failures = {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/page":
                    self._reply(200, PAGE, "text/html")
                else:
                    self._reply(404, b"missing", "text/plain")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body})
                if self.path != "/openai/v1/chat/completions":
                    self._reply(404, b"{}", "application/json")
                    return
                model = body["model"]
                pending = fake.failures.get(model)
                if pending:
                    status, error = pending.pop(0)
                    payload = {"error": {"message": error, "type": "invalid_request_error", "code": error}}
                    self._reply(status, json.dumps(payload).encode(), "application/json")
                    return
                system = body["messages"][0]["content"]
                user = body["messages"][-1]["content"]
                if isinstance(user, list):
                    user = user[0]["text"]
                name = system.split(",")[0].replace("You are ", "")
                content = f"<think>private reasoning</think>{name} read: {user}"
                completion = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                self._reply(200, json.dumps(completion).encode(), "application/json")

            def _reply(self, status, raw, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.groq = FakeGroq()
        self.addCleanup(self.groq.close)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        self.env.update({
            "GROQ_API_KEY": "test-key",
            "GROQ_BASE_URL": self.groq.url,
            "PYTHONWARNINGS": "ignore",
        })

    def write_spec(self, model="fake-model", **overrides):
        csv_path = self.dir / "notes.csv"
        csv_path.write_text("topic,note\nglacier,ice sheets hold fresh water\n", encoding="utf-8")
        spec = {
            "model": {"name": model},
            "num_rounds": 1,
            "agents": [
                {
                    "name": "Researcher",
                    "role": "research specialist",
                    "work": "gather glacier facts",
                    "tools": [{"type": "web_scraping", "url": f"{self.groq.url}/page"}],
                    "give_to": ["FactChecker"],
                },
                {
                    "name": "FactChecker",
                    "role": "fact checker",
                    "work": "verify glacier facts",
                    "tools": [{"name": "notes", "type": "rag", "file_paths": [str(csv_path)]}],
                    "give_to": ["Writer"],
                },
                {"name": "Writer", "role": "writer", "work": "write a brief"},
            ],
        }
        spec.update(overrides)
        path = self.dir / "pipeline.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def cli(self, *args, timeout=300):
        return subprocess.run(
            [sys.executable, "-m", "ensembleai", *args],
            cwd=ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def test_cli_run_carries_every_handoff_through_the_real_sdk(self):
        spec = self.write_spec()

        done = self.cli("run", str(spec))

        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["order"], ["Researcher", "FactChecker", "Writer"])
        researcher, checker, writer = (item["output"] for item in result["rounds"][0]["agents"])
        self.assertIn("69 percent", researcher)
        self.assertIn("ice sheets hold fresh water", checker)
        self.assertIn("From Researcher (research specialist)", checker)
        self.assertIn("From FactChecker (fact checker)", writer)
        for output in (researcher, checker, writer):
            self.assertNotIn("private reasoning", output)
        self.assertEqual(len(self.groq.requests), 3)
        self.assertIn("Researcher (research specialist) is starting", done.stderr)

    def test_rate_limit_is_retried_and_a_bad_model_fails_the_run_with_exit_1(self):
        self.groq.failures["flaky-model"] = [(429, "rate_limit_exceeded")]
        spec = self.write_spec(model="flaky-model")
        done = self.cli("run", str(spec))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(self.groq.requests), 4)

        self.groq.requests.clear()
        self.groq.failures["gone-model"] = [(404, "model_not_found")] * 3
        spec = self.write_spec(model="gone-model")
        output = self.dir / "result.json"
        done = self.cli("run", str(spec), "--output", str(output))
        self.assertEqual(done.returncode, 1)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertFalse(result["ok"])
        self.assertEqual([item["agent"] for item in result["errors"]], ["Researcher", "FactChecker", "Writer"])
        self.assertEqual(len(self.groq.requests), 3)
        self.assertIn("model_not_found", done.stderr)

    def test_missing_key_missing_file_and_broken_pipeline_exit_1_without_a_model_call(self):
        env = dict(self.env)
        env.pop("GROQ_API_KEY")
        spec = self.write_spec()
        done = subprocess.run([sys.executable, "-m", "ensembleai", "run", str(spec)],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 1)
        self.assertIn("GROQ_API_KEY", done.stderr)

        done = self.cli("run", str(self.dir / "nope.json"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("No such file", done.stderr)

        broken = self.write_spec(agents=[{"name": "A", "role": "r", "work": "w", "give_to": ["Ghost"]}])
        done = self.cli("run", str(broken))
        self.assertEqual(done.returncode, 1)
        self.assertIn("unknown agent 'Ghost'", done.stderr)
        self.assertEqual(done.stdout, "")
        self.assertEqual(self.groq.requests, [])

        done = self.cli("--help")
        self.assertEqual(done.returncode, 0)
        self.assertIn("serve", done.stdout)

    def test_service_answers_health_and_run_then_stops_on_ctrl_c(self):
        spec = self.write_spec()
        port = free_port()
        process = subprocess.Popen(
            [sys.executable, "-m", "ensembleai", "serve", str(spec), "--port", str(port)],
            cwd=ROOT, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(lambda: process.poll() is None and process.kill())
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 120
        while True:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as response:
                    self.assertEqual(json.loads(response.read()), {"status": "ok"})
                    break
            except (urllib.error.URLError, ConnectionError):
                if process.poll() is not None or time.monotonic() > deadline:
                    self.fail(f"service did not start: {process.communicate()[1]}")
                time.sleep(0.5)

        request = urllib.request.Request(f"{base}/run", data=b'{"num_rounds": 2}', method="POST")
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read())
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(len(result["rounds"]), 2)
        self.assertIn("Your previous output", result["rounds"][1]["agents"][2]["output"])

        with urllib.request.urlopen(urllib.request.Request(f"{base}/run", data=b"{}", method="POST"),
                                    timeout=120) as response:
            self.assertEqual(len(json.loads(response.read())["rounds"]), 1)

        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertIn("Stopped", stdout)
        self.assertNotIn("Traceback", stderr)

    def test_service_refuses_to_start_on_a_cyclic_pipeline(self):
        spec = self.write_spec(agents=[
            {"name": "A", "role": "r", "work": "w", "give_to": ["B"]},
            {"name": "B", "role": "r", "work": "w", "give_to": ["A"]},
        ])
        done = self.cli("serve", str(spec), "--port", str(free_port()), timeout=120)
        self.assertEqual(done.returncode, 1)
        self.assertIn("Cycle detected in agent pipeline: A -> B -> A", done.stderr)
        self.assertNotIn("listening", done.stdout)


if __name__ == "__main__":
    unittest.main()
