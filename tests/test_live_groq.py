"""Live tests against the real Groq API. They run only when GROQ_API_KEY is set.

They spend a small amount of quota. Set GROQ_MODEL to choose the model; the
default is the model the README uses. Accounts with a low per-minute output
limit should also set LIVE_MAX_TOKENS (default 400) so replies fit the limit.
"""

import base64
import contextlib
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
import zlib
from pathlib import Path

from ensembleai.agents.agents import Agent
from ensembleai.environments.environment import Environment
from ensembleai.models.llm_model import LLMModel
from ensembleai.tools.image_analysis_tool import ImageAnalysisTool

ROOT = Path(__file__).resolve().parent.parent
KEY = os.environ.get("GROQ_API_KEY")
MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
LIVE_MAX_TOKENS = int(os.environ.get("LIVE_MAX_TOKENS", "400"))


def png_data_url(width, height, rgb):
    """A solid-colour PNG as a data URL, so the image test needs no network or files."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@unittest.skipUnless(KEY, "GROQ_API_KEY is not set")
class LiveGroqTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def env(self, key=KEY):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.pop("GROQ_BASE_URL", None)
        env["GROQ_API_KEY"] = key
        env["PYTHONWARNINGS"] = "ignore"
        return env

    def pipeline(self, agents, model=MODEL, **extra):
        spec = {"model": {"name": model, "max_tokens": LIVE_MAX_TOKENS}, "agents": agents}
        spec.update(extra)
        path = self.dir / "pipeline.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def test_model_replies_and_reasoning_is_stripped(self):
        model = LLMModel(name=MODEL, max_tokens=LIVE_MAX_TOKENS)
        reply = model.generate("Tester", MODEL, "reply with the single word pong", "assistant", "ping")
        self.assertIn("pong", reply.lower())
        self.assertNotIn("<think>", reply.lower())

    def test_image_analysis_describes_the_picture(self):
        model = LLMModel(name=MODEL, max_tokens=LIVE_MAX_TOKENS)
        viewer = Agent(name="ImageAnalyst", model_instance=model,
                       role="image interpreter", work="name the main colour of the image")
        viewer.add_tool("image_analysis", ImageAnalysisTool(
            text="What is the main colour of this image? Answer in one short sentence.",
            url=png_data_url(64, 64, (255, 0, 0)),
        ))
        with contextlib.redirect_stdout(io.StringIO()):
            result = Environment([viewer]).start()
        self.assertTrue(result["ok"], result["errors"])
        self.assertIn("red", result["rounds"][0]["agents"][0]["output"].lower())

    def test_rag_over_a_local_csv_feeds_a_live_answer(self):
        notes = self.dir / "notes.csv"
        notes.write_text("topic,fact\nglaciers,ice sheets hold most of the world's fresh water\n"
                         "volcanoes,lava is molten rock\n", encoding="utf-8")
        path = self.pipeline([
            {"name": "Researcher", "role": "researcher", "work": "state what the notes say about glaciers",
             "give_to": ["FactChecker"]},
            {"name": "FactChecker", "role": "fact checker",
             "work": "check the glacier claim against the notes",
             "tools": [{"name": "notes", "type": "rag", "file_paths": [str(notes)]}]},
        ])
        done = subprocess.run([sys.executable, "-m", "ensembleai", "run", str(path)],
                              cwd=ROOT, env=self.env(), capture_output=True, text=True, timeout=900)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        result = json.loads(done.stdout)
        self.assertEqual(result["errors"], [])
        checker = result["rounds"][0]["agents"][1]["output"].lower()
        self.assertTrue("fresh water" in checker or "glacier" in checker, checker[:300])

    def test_cli_runs_a_three_agent_pipeline_with_web_and_wikipedia_sources(self):
        path = self.pipeline([
            {"name": "Researcher", "role": "research specialist", "work": "gather information about climate change",
             "tools": [
                 {"name": "wikipedia", "type": "wikipedia", "topic": "climate change"},
                 {"name": "web_scraping", "type": "web_scraping",
                  "url": "https://science.nasa.gov/climate-change/"},
             ],
             "give_to": ["FactChecker"]},
            {"name": "FactChecker", "role": "fact checking specialist",
             "work": "verify information and identify potential inaccuracies", "give_to": ["Writer"]},
            {"name": "Writer", "role": "content writer", "work": "write a short brief from the verified research"},
        ])
        output = self.dir / "result.json"
        done = subprocess.run([sys.executable, "-m", "ensembleai", "run", str(path), "--output", str(output)],
                              cwd=ROOT, env=self.env(), capture_output=True, text=True, timeout=900)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["order"], ["Researcher", "FactChecker", "Writer"])
        for item in result["rounds"][0]["agents"]:
            self.assertTrue(item["output"].strip(), item["name"])
            self.assertNotIn("<think>", item["output"].lower())
        self.assertIn("Research", done.stderr)

    def test_a_wrong_key_fails_fast_and_is_not_retried(self):
        path = self.pipeline([{"name": "Solo", "role": "r", "work": "say hello"}])
        started = time.monotonic()
        done = subprocess.run([sys.executable, "-m", "ensembleai", "run", str(path)],
                              cwd=ROOT, env=self.env(key="gsk_definitely_not_a_real_key"),
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 1)
        self.assertIn("401", done.stderr)
        self.assertLess(time.monotonic() - started, 120)

    def test_an_unknown_model_fails_the_run_without_retrying(self):
        path = self.pipeline([{"name": "Solo", "role": "r", "work": "say hello"}],
                             model="no-such-provider/no-such-model")
        started = time.monotonic()
        done = subprocess.run([sys.executable, "-m", "ensembleai", "run", str(path)],
                              cwd=ROOT, env=self.env(), capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 1)
        self.assertIn("404", done.stderr)
        self.assertLess(time.monotonic() - started, 120)

    def test_service_serves_a_live_multi_round_run(self):
        path = self.pipeline([
            {"name": "Researcher", "role": "r", "work": "name one fact about glaciers", "give_to": ["Writer"]},
            {"name": "Writer", "role": "w", "work": "turn the fact into one sentence"},
        ])
        port = free_port()
        process = subprocess.Popen(
            [sys.executable, "-m", "ensembleai", "serve", str(path), "--port", str(port)],
            cwd=ROOT, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(lambda: process.poll() is None and process.kill())
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2):
                    break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    self.fail(f"service did not start: {process.communicate()[1]}")
                time.sleep(0.3)

        request = urllib.request.Request(f"{base}/run", data=b'{"num_rounds": 2}', method="POST")
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.loads(response.read())
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(len(result["rounds"]), 2)
        self.assertTrue(result["rounds"][1]["agents"][1]["output"].strip())

        process.send_signal(2)  # SIGINT, the same as Ctrl+C
        stdout, stderr = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertNotIn("Traceback", stderr)


if __name__ == "__main__":
    unittest.main()
