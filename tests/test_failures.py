import http.client
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from ensembleai.agents.agents import Agent
from ensembleai.cli import main
from ensembleai.environments.environment import Environment
from ensembleai.models.prompt import user_message
from ensembleai.models.retry import run_with_retry
from ensembleai.service import compile_agents, create_server
from ensembleai.tools.image_analysis_tool import ImageAnalysisTool
from ensembleai.tools.loaders import collect_documents
from ensembleai.tools.query import retrieval_query
from ensembleai.tools.tools import ToolResult
from ensembleai.tools.transcript import assemble_transcript
from ensembleai.tools.wiki_text import format_wikipedia_page
from tests.fakes import FakeModel


def agent(name, model, role="role", work="do the work"):
    return Agent(name=name, model_instance=model, role=role, work=work)


class FailModel:
    def __init__(self):
        self.name = "fail-model"
        self.seen = []

    def generate(self, name, llm, work, role, context=""):
        self.seen.append((name, context))
        if name == "Researcher":
            raise RuntimeError("groq down")
        return f"{name} continued"


class SoftFail:
    def use(self, agent, context=""):
        return ToolResult("missing page", error="missing page")


class FailureTests(unittest.TestCase):
    def test_model_failure_is_recorded_and_the_next_agent_still_runs(self):
        model = FailModel()
        researcher = agent("Researcher", model)
        writer = agent("Writer", model)
        researcher.give_to(writer)

        result = Environment(agents=[researcher, writer]).start()

        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"], [
            {"round": 1, "agent": "Researcher", "error": "groq down"}
        ])
        self.assertIn("Agent 'Researcher' failed: groq down", result["rounds"][0]["agents"][0]["output"])
        self.assertEqual(model.seen[1][0], "Writer")
        self.assertIn("groq down", model.seen[1][1])
        self.assertEqual(result["rounds"][0]["agents"][1]["output"], "Writer continued")

    def test_tool_error_is_reported_on_every_round(self):
        model = FakeModel()
        worker = agent("Worker", model)
        worker.add_tool("wikipedia", SoftFail())

        result = Environment(agents=[worker], num_rounds=2).start()

        self.assertFalse(result["ok"])
        self.assertEqual(len(result["errors"]), 2)
        self.assertEqual(result["errors"][1]["round"], 2)
        self.assertIn("missing page", model.calls[1]["context"])

    def test_self_cycle_duplicate_tool_and_bad_link_raise(self):
        model = FakeModel()
        worker = agent("Worker", model)
        worker.give_to(worker)
        with self.assertRaises(ValueError) as raised:
            Environment(agents=[worker]).start()
        self.assertIn("Cycle detected", str(raised.exception))
        self.assertEqual(model.calls, [])

        other = agent("Other", model)
        other.add_tool("notes", SoftFail())
        with self.assertRaises(ValueError) as dup:
            other.add_tool("notes", SoftFail())
        self.assertIn("already attached", str(dup.exception))

        with self.assertRaises(ValueError):
            other.give_to(None)
        with self.assertRaises(ValueError):
            Environment(agents=[agent("Worker", model)], num_rounds=True)

    def test_wikipedia_transcript_loader_and_retry_edges(self):
        text, error = format_wikipedia_page("Missing", False, "", "", 100)
        self.assertEqual(text, error)
        self.assertIn("does not exist", text)
        page, problem = format_wikipedia_page("Climate", True, "Climate", "x" * 20, 10)
        self.assertIsNone(problem)
        self.assertTrue(page.endswith("...."))

        self.assertEqual(assemble_transcript("T", "abc", [{"text": ""}, "nope"], 100), "")
        long = assemble_transcript("T", "abc", [{"text": "y" * 30}], 10)
        self.assertIn("Video ID: abc", long)
        self.assertTrue(long.endswith("...[truncated]"))

        def read_text(path):
            if path == "gone.pdf":
                raise FileNotFoundError("missing")
            return {"ok.pdf": "body", "skip.txt": None, "blank.pdf": "  "}.get(path)

        texts, skipped, errors = collect_documents(
            ["ok.pdf", "skip.txt", "gone.pdf", "blank.pdf"],
            read_text,
        )
        self.assertEqual(texts, ["body"])
        self.assertEqual(skipped, ["skip.txt"])
        self.assertEqual(errors, ["gone.pdf: missing", "blank.pdf: file is empty"])

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise TimeoutError("later")
            return "done"

        slept = []
        self.assertEqual(
            run_with_retry(flaky, 3, lambda exc: isinstance(exc, TimeoutError), slept.append),
            "done",
        )
        self.assertEqual(slept, [1.0, 2.0])
        with self.assertRaises(RuntimeError):
            run_with_retry(lambda: (_ for _ in ()).throw(RuntimeError("nope")), 3, lambda exc: False, slept.append)
        with self.assertRaises(TimeoutError):
            run_with_retry(lambda: (_ for _ in ()).throw(TimeoutError("still")), 2, lambda exc: True, lambda delay: None)
        with self.assertRaises(ValueError):
            run_with_retry(lambda: "x", 0, lambda exc: True, lambda delay: None)

        self.assertEqual(user_message(None, "write"), "Begin your task: write.")
        self.assertEqual(user_message("   ", "write"), "Begin your task: write.")
        self.assertEqual(retrieval_query(None, None), "")

    def test_image_failure_and_long_context_are_contained(self):
        class Vision:
            def __init__(self):
                self.name = "vision"
                self.messages = None
                self.calls = []

            def complete(self, messages, llm=None, **kwargs):
                self.messages = messages
                raise RuntimeError("vision down")

            def generate(self, name, llm, work, role, context=""):
                self.calls.append(context)
                return "answered from the failure"

        model = Vision()
        upstream = agent("Upstream", model)
        analyst = agent("ImageAnalyst", model, role="image interpreter", work="describe the image")
        analyst.add_tool("image_analysis", ImageAnalysisTool(text="What is here?", url="https://example.com/a.jpg"))
        upstream.give_to(analyst)

        result = Environment(agents=[upstream, analyst]).start()

        self.assertFalse(result["ok"])
        self.assertIn("vision down", result["errors"][0]["error"])
        self.assertIn("answered from the failure", result["rounds"][0]["agents"][1]["output"])
        prompt = model.messages[0]["content"][0]["text"]
        self.assertIn("image interpreter", prompt)
        self.assertIn("From Upstream", prompt)

    def test_long_image_context_is_truncated(self):
        class Vision:
            def __init__(self):
                self.name = "vision"
                self.prompt = ""

            def complete(self, messages, llm=None, **kwargs):
                self.prompt = messages[0]["content"][0]["text"]
                return "a glacier"

            def generate(self, name, llm, work, role, context=""):
                return "final"

        model = Vision()
        upstream = agent("Upstream", model, work="x" * 5000)
        analyst = agent("ImageAnalyst", model, role="image interpreter", work="describe the image")
        analyst.add_tool("image_analysis", ImageAnalysisTool(text="What is here?", url="https://example.com/a.jpg"))
        upstream.give_to(analyst)
        model.generate = lambda name, llm, work, role, context="": "y" * 5000 if name == "Upstream" else "final"

        Environment(agents=[upstream, analyst]).start()

        self.assertIn("...[truncated]", model.prompt)
        self.assertLess(len(model.prompt), 5000)

    def test_pipeline_shape_errors_fail_before_a_tool_import(self):
        model = FakeModel()
        with self.assertRaises(ValueError):
            compile_agents({"agents": {}}, model)
        with self.assertRaises(ValueError):
            compile_agents({"agents": [{"name": "A"}]}, model)
        with self.assertRaises(ValueError) as chars:
            compile_agents({
                "agents": [{
                    "name": "A",
                    "role": "r",
                    "work": "w",
                    "tools": [{"type": "wikipedia", "topic": "climate", "max_chars": "many"}],
                }]
            }, model)
        self.assertIn("max_chars", str(chars.exception))
        with self.assertRaises(ValueError) as paths:
            compile_agents({
                "agents": [{
                    "name": "A",
                    "role": "r",
                    "work": "w",
                    "tools": [{"type": "rag", "file_paths": "notes.pdf"}],
                }]
            }, model)
        self.assertIn("file_paths", str(paths.exception))


class ServiceFailureTests(unittest.TestCase):
    def _server(self, spec, model=None):
        server = create_server(spec, model=model or FakeModel(), host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def _stop(self, server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    def test_http_rejects_bad_requests_and_reports_agent_failure(self):
        spec = {
            "agents": [
                {"name": "Researcher", "role": "r", "work": "w", "give_to": ["Writer"]},
                {"name": "Writer", "role": "w", "work": "write"},
            ]
        }
        server, thread = self._server(spec, model=FailModel())
        port = server.server_address[1]
        try:
            with self.assertRaises(urllib.error.HTTPError) as missing:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/missing", timeout=5)
            self.assertEqual(missing.exception.code, 404)

            health_post = urllib.request.Request(f"http://127.0.0.1:{port}/health", data=b"{}", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as posted:
                urllib.request.urlopen(health_post, timeout=5)
            self.assertEqual(posted.exception.code, 404)

            broken = urllib.request.Request(
                f"http://127.0.0.1:{port}/run",
                data=b"{",
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as bad_json:
                urllib.request.urlopen(broken, timeout=5)
            self.assertEqual(bad_json.exception.code, 400)

            listed = urllib.request.Request(
                f"http://127.0.0.1:{port}/run",
                data=b"[]",
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as bad_list:
                urllib.request.urlopen(listed, timeout=5)
            self.assertEqual(bad_list.exception.code, 400)

            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("POST", "/run", body=b"", headers={"Content-Length": "abc"})
            length_response = connection.getresponse()
            self.assertEqual(length_response.status, 400)
            connection.close()

            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("POST", "/run", body=b"", headers={"Content-Length": "2000000"})
            huge = connection.getresponse()
            self.assertEqual(huge.status, 400)
            self.assertIn("too large", huge.read().decode())
            connection.close()

            failed = urllib.request.Request(f"http://127.0.0.1:{port}/run", data=b"{}", method="POST")
            with self.assertRaises(urllib.error.HTTPError) as run_failed:
                urllib.request.urlopen(failed, timeout=5)
            self.assertEqual(run_failed.exception.code, 502)
            body = json.loads(run_failed.exception.read().decode())
            self.assertFalse(body["ok"])
            self.assertEqual(body["errors"][0]["agent"], "Researcher")
            self.assertEqual(body["rounds"][0]["agents"][1]["output"], "Writer continued")

            with patch("ensembleai.service.run_spec", side_effect=RuntimeError("explode")):
                exploded = urllib.request.Request(f"http://127.0.0.1:{port}/run", data=b"{}", method="POST")
                with self.assertRaises(urllib.error.HTTPError) as crash:
                    urllib.request.urlopen(exploded, timeout=5)
            self.assertEqual(crash.exception.code, 500)
            self.assertIn("explode", crash.exception.read().decode())

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                self.assertEqual(response.status, 200)
        finally:
            self._stop(server, thread)

    def test_cli_reports_missing_bad_and_failed_pipelines(self):
        self.assertEqual(main(["run", "/tmp/does-not-exist-ensemble.json"]), 1)
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Path(directory) / "pipeline.json"
            output = Path(directory) / "result.json"
            pipeline.write_text("[", encoding="utf-8")
            self.assertEqual(main(["run", str(pipeline)]), 1)
            pipeline.write_text("[]", encoding="utf-8")
            self.assertEqual(main(["run", str(pipeline)]), 1)

            pipeline.write_text(json.dumps({
                "agents": [
                    {"name": "Researcher", "role": "r", "work": "w", "give_to": ["Writer"]},
                    {"name": "Writer", "role": "w", "work": "write"},
                ]
            }), encoding="utf-8")
            code = main(["run", str(pipeline), "--output", str(output)], model=FailModel())
            self.assertEqual(code, 1)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(saved["ok"])
            self.assertEqual(saved["rounds"][0]["agents"][1]["output"], "Writer continued")


class ScraperFailureTests(unittest.TestCase):
    def test_http_errors_stay_in_the_tool_result(self):
        try:
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            from ensembleai.tools.webscraper_tool import WebScrapingTool
        except ImportError as exc:
            self.skipTest(str(exc))

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b"nope"
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = FakeModel()
            worker = agent("Worker", model)
            worker.add_tool("web_scraping", WebScrapingTool(url=f"http://127.0.0.1:{server.server_address[1]}/"))
            result = Environment(agents=[worker]).start()
            self.assertFalse(result["ok"])
            self.assertIn("Error during the request", result["errors"][0]["error"])

            refused = agent("Refused", model)
            refused.add_tool("web_scraping", WebScrapingTool(url="http://127.0.0.1:1/missing"))
            refused_result = Environment(agents=[refused]).start()
            self.assertFalse(refused_result["ok"])
            self.assertIn("Error during the request", refused_result["errors"][0]["error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
