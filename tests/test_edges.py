import contextlib
import http.client
import io
import json
import socket
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from ensembleai.agents.agents import Agent
from ensembleai.cli import main
from ensembleai.environments.environment import Environment
from ensembleai.models.prompt import strip_reasoning
from ensembleai.service import compile_agents, create_server, run_spec, validate_spec
from ensembleai.tools.tools import ToolResult
from ensembleai.tools.wiki_text import format_wikipedia_page
from tests.fakes import FakeModel, RecordingTool


def agent(name, model, role="role", work="do the work"):
    return Agent(name=name, model_instance=model, role=role, work=work)


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def spec_with(**fields):
    item = {"name": "A", "role": "r", "work": "w"}
    item.update(fields)
    return {"agents": [item]}


class EnvironmentEdgeTests(unittest.TestCase):
    def test_long_chain_does_not_hit_the_recursion_limit(self):
        model = FakeModel()
        agents = [agent(f"A{i}", model) for i in range(1500)]
        for left, right in zip(agents, agents[1:]):
            left.give_to(right)

        order = quiet(Environment(agents[::-1]).validate_pipeline)

        self.assertEqual([item.name for item in order], [f"A{i}" for i in range(1500)])

    def test_diamond_runs_each_agent_once_after_all_of_its_inputs(self):
        model = FakeModel()
        top, left, right, bottom = (agent(name, model) for name in ("Top", "Left", "Right", "Bottom"))
        top.give_to(left, right)
        left.give_to(bottom)
        right.give_to(bottom)

        result = quiet(Environment([bottom, right, left, top]).start)

        order = result["order"]
        self.assertEqual(sorted(order), ["Bottom", "Left", "Right", "Top"])
        self.assertLess(order.index("Top"), order.index("Left"))
        self.assertLess(order.index("Top"), order.index("Right"))
        self.assertLess(order.index("Left"), order.index("Bottom"))
        self.assertLess(order.index("Right"), order.index("Bottom"))
        bottom_context = model.calls[order.index("Bottom")]["context"]
        self.assertIn("From Left", bottom_context)
        self.assertIn("From Right", bottom_context)
        self.assertNotIn("From Top", bottom_context)

    def test_listing_the_writer_first_still_runs_the_researcher_first(self):
        model = FakeModel()
        researcher, writer = agent("Researcher", model), agent("Writer", model)
        researcher.give_to(writer)

        result = quiet(Environment([writer, researcher]).start)

        self.assertEqual(result["order"], ["Researcher", "Writer"])
        self.assertIn("Researcher answer 1", model.calls[1]["context"])

    def test_cycle_away_from_the_first_root_is_found(self):
        model = FakeModel()
        solo, first, second, third = (agent(name, model) for name in ("Solo", "First", "Second", "Third"))
        first.give_to(second)
        second.give_to(third)
        third.give_to(second)

        with self.assertRaises(ValueError) as raised:
            quiet(Environment([solo, first]).start)

        self.assertIn("Second -> Third -> Second", str(raised.exception))
        self.assertEqual(model.calls, [])

    def test_two_agents_with_one_name_and_non_agents_are_rejected(self):
        model = FakeModel()
        with self.assertRaises(ValueError) as dup:
            quiet(Environment([agent("Same", model), agent("Same", model)]).start)
        self.assertIn("Duplicate agent name 'Same'", str(dup.exception))

        hidden = agent("Same", model)
        source = agent("Source", model)
        source.give_to(hidden)
        with self.assertRaises(ValueError):
            quiet(Environment([agent("Same", model), source]).start)

        with self.assertRaises(ValueError) as wrong:
            quiet(Environment(["not an agent"]).start)
        self.assertIn("expects agents", str(wrong.exception))
        self.assertEqual(model.calls, [])

    def test_same_agent_listed_twice_runs_once_and_generators_are_accepted(self):
        model = FakeModel()
        worker = agent("Worker", model)

        result = quiet(Environment(item for item in [worker, worker]).start)

        self.assertEqual(result["order"], ["Worker"])
        self.assertEqual(len(model.calls), 1)


class AgentEdgeTests(unittest.TestCase):
    def test_odd_tool_and_model_return_values_become_text(self):
        class NoneTool:
            def use(self, agent, context=""):
                return None

        class DictTool:
            def use(self, agent, context=""):
                return {"k": 1}

        class CleanResult:
            def use(self, agent, context=""):
                return ToolResult("fine", error="")

        class KwargsTool:
            def __init__(self):
                self.kwargs = None

            def use(self, agent, **kwargs):
                self.kwargs = kwargs
                return "kw"

        class NoneModel(FakeModel):
            def generate(self, *args, **kwargs):
                super().generate(*args, **kwargs)
                return None

        model = NoneModel()
        worker = agent("Worker", model)
        kwargs_tool = KwargsTool()
        worker.add_tool("none", NoneTool())
        worker.add_tool("dict", DictTool())
        worker.add_tool("clean", CleanResult())
        worker.add_tool("kwargs", kwargs_tool)

        result = quiet(Environment([worker]).start)

        self.assertTrue(result["ok"])
        self.assertEqual(result["rounds"][0]["agents"][0]["output"], "")
        context = model.calls[0]["context"]
        self.assertIn("[none]\n", context)
        self.assertIn("{'k': 1}", context)
        self.assertIn("[clean]\nfine", context)
        self.assertEqual(kwargs_tool.kwargs, {"context": ""})

    def test_tool_with_an_incompatible_signature_is_a_reported_tool_error(self):
        class WrongSignature:
            def use(self):
                return "never"

        model = FakeModel()
        worker = agent("Worker", model)
        worker.add_tool("wrong", WrongSignature())

        result = quiet(Environment([worker]).start)

        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["tool"], "wrong")
        self.assertEqual(result["rounds"][0]["agents"][0]["output"], "Worker answer 1")

    def test_use_tool_validates_the_name_and_passes_context(self):
        model = FakeModel()
        worker = agent("Worker", model)
        tool = RecordingTool("x")
        worker.add_tool("x", tool)
        with self.assertRaises(ValueError):
            worker.use_tool("missing")
        self.assertEqual(worker.use_tool("x", context="ctx"), "x result")
        self.assertEqual(tool.seen, ["ctx"])
        with self.assertRaises(ValueError):
            worker.give_to("Writer")

    def test_errors_from_one_round_do_not_leak_into_the_next(self):
        class FlakyModel(FakeModel):
            def generate(self, *args, **kwargs):
                super().generate(*args, **kwargs)
                if len(self.calls) == 1:
                    raise RuntimeError("first call fails")
                return "recovered"

        model = FlakyModel()
        worker = agent("Worker", model)

        result = quiet(Environment([worker], num_rounds=2).start)

        self.assertEqual([item["round"] for item in result["errors"]], [1])
        self.assertNotIn("error", result["rounds"][1]["agents"][0])
        self.assertEqual(result["rounds"][1]["agents"][0]["output"], "recovered")


class OutputBudgetTests(unittest.TestCase):
    def test_output_budget_429_fails_fast_with_a_hint_and_max_tokens_is_sent(self):
        import httpx
        from groq import RateLimitError
        from ensembleai.models.llm_model import LLMModel
        from ensembleai.service import build_model

        message = ("Request too large for model `m` on output tokens per minute (OTPM): "
                   "Limit 1000, Requested 2048. The request's expected output tokens exceed "
                   "the enforced limit; reduce max_tokens.")
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        budget = RateLimitError(message, response=httpx.Response(429, request=request), body=None)

        class Completions:
            def __init__(self, error):
                self.error = error
                self.kwargs = []

            def create(self, **kwargs):
                self.kwargs.append(kwargs)
                raise self.error

        model = LLMModel(name="m", api_key="k", max_retries=3, max_tokens=512)
        completions = Completions(budget)
        model.client = type("C", (), {"chat": type("Chat", (), {"completions": completions})()})()
        with patch("ensembleai.models.llm_model.time.sleep") as sleeper:
            with self.assertRaises(RuntimeError) as raised:
                model.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(len(completions.kwargs), 1)
        sleeper.assert_not_called()
        self.assertIn('"max_tokens"', str(raised.exception))
        self.assertEqual(completions.kwargs[0]["max_tokens"], 512)

        explicit = LLMModel(name="m", api_key="k", max_tokens=512)
        explicit.client = model.client
        completions.kwargs.clear()
        completions.error = ValueError("unused")
        with self.assertRaises(ValueError):
            explicit.complete([{"role": "user", "content": "hi"}], max_tokens=64)
        self.assertEqual(completions.kwargs[0]["max_tokens"], 64)

        self.assertEqual(build_model({"model": {"name": "m", "api_key": "k", "max_tokens": 256}}).max_tokens, 256)
        self.assertIsNone(build_model({"model": {"name": "m", "api_key": "k"}}).max_tokens)
        for bad in (0, "512", True, 1.5):
            with self.assertRaises(ValueError):
                build_model({"model": {"name": "m", "api_key": "k", "max_tokens": bad}})
            with self.assertRaises(ValueError):
                LLMModel(name="m", api_key="k", max_tokens=bad)


class RateLimitWaitTests(unittest.TestCase):
    def test_groq_reset_strings_parse_to_seconds(self):
        from ensembleai.models.llm_model import parse_duration

        self.assertEqual(parse_duration("134ms"), 0.134)
        self.assertEqual(parse_duration("53.88s"), 53.88)
        self.assertAlmostEqual(parse_duration("8m38.4s"), 518.4)
        self.assertEqual(parse_duration("2m"), 120.0)
        for junk in (None, "", "soon", "12", "5 s", "3x", "-4s", "nan"):
            self.assertIsNone(parse_duration(junk))

    def test_retry_after_and_token_reset_are_honoured_and_capped(self):
        import httpx
        from groq import RateLimitError
        from ensembleai.models.llm_model import MAX_RETRY_WAIT, retry_wait

        def limited(**headers):
            request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            response = httpx.Response(429, headers=headers, request=request)
            return RateLimitError("slow down", response=response, body=None)

        self.assertEqual(retry_wait(limited(**{"retry-after": "30"}), 1.0), 30.0)
        self.assertEqual(retry_wait(limited(**{"x-ratelimit-reset-tokens": "53.88s"}), 1.0), 53.88)
        self.assertEqual(
            retry_wait(limited(**{"retry-after": "30", "x-ratelimit-reset-tokens": "53.88s"}), 1.0),
            53.88,
        )
        self.assertEqual(retry_wait(limited(**{"retry-after": "500"}), 1.0), MAX_RETRY_WAIT)
        self.assertEqual(retry_wait(limited(), 2.0), 2.0)
        self.assertEqual(retry_wait(limited(**{"retry-after": "soon"}), 4.0), 4.0)
        self.assertEqual(retry_wait(ValueError("no response"), 8.0), 8.0)

    def test_retry_loop_passes_the_chosen_delay_to_sleep(self):
        from ensembleai.models.retry import run_with_retry

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise TimeoutError("later")
            return "ok"

        slept = []
        self.assertEqual(
            run_with_retry(flaky, 3, lambda exc: True, slept.append, delay_for=lambda exc, d: 30.0),
            "ok",
        )
        self.assertEqual(slept, [30.0, 30.0])


class ReasoningAndWikiTextTests(unittest.TestCase):
    def test_reasoning_blocks_are_removed(self):
        self.assertEqual(strip_reasoning("plain answer"), "plain answer")
        self.assertEqual(strip_reasoning("<think>step 1\nstep 2</think>\n\nAnswer"), "Answer")
        self.assertEqual(strip_reasoning("<THINK>a</THINK>B<think>c</think>D"), "BD")
        self.assertEqual(strip_reasoning("Answer<think>never closed"), "Answer")
        self.assertEqual(strip_reasoning(""), "")
        self.assertIsNone(strip_reasoning(None))

    def test_existing_page_without_summary_is_an_error(self):
        text, error = format_wikipedia_page("Topic", True, "Topic", "   ", 100)
        self.assertEqual(text, error)
        self.assertIn("no summary", error)
        text, error = format_wikipedia_page("Topic", True, "Topic", "short", 100)
        self.assertIsNone(error)
        self.assertFalse(text.endswith("...."))


class RagArgumentTests(unittest.TestCase):
    def test_single_path_and_bad_chunk_settings(self):
        from ensembleai.tools.rag_tool import RAGTool

        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.csv"
            for value in (str(missing), missing):
                tool = RAGTool(value)
                self.assertEqual(tool.file_paths, [str(missing)])
                self.assertEqual(len(tool.load_errors), 1)
                self.assertIsNone(tool.embeddings)

            for size, overlap in ((0, 0), (100, 100), (100, -1), (100, 1.5), (True, 0)):
                with self.assertRaises(ValueError):
                    RAGTool([str(missing)], chunk_size=size, chunk_overlap=overlap)

            header_only = Path(directory) / "empty.csv"
            header_only.write_text("a,b\n", encoding="utf-8")
            tool = RAGTool([str(header_only)])
            self.assertIn("file is empty", tool.load_errors[0])
            result = tool.use(agent("A", FakeModel()))
            self.assertIsInstance(result, ToolResult)
            self.assertIn("empty.csv", result.error)

            self.assertIn("Unsupported", tool.add_document(str(Path(directory) / "notes.txt")))
            self.assertIn("missing.csv", tool.add_document(str(missing)))


class ScraperPageTests(unittest.TestCase):
    PAGES = {
        "/utf8": b"<html><head><meta charset='utf-8'><title>Caf\xc3\xa9</title></head>"
                 b"<body><h1>Na\xc3\xafve</h1><p>R\xc3\xa9sum\xc3\xa9 text</p></body></html>",
        "/js": b"<html><head><title>App</title></head><body><div id='root'></div>"
               b"<script>render()</script></body></html>",
        "/long": b"<html><body>" + b"<p>" + b"z" * 20000 + b"</p></body></html>",
    }

    def setUp(self):
        pages = self.PAGES

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = pages.get(self.path)
                self.send_response(200 if body else 404)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()
                self.wfile.write(body or b"")

            def log_message(self, fmt, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_encoding_empty_pages_and_truncation(self):
        from ensembleai.tools.webscraper_tool import MAX_PAGE_CHARS, WebScrapingTool

        text = WebScrapingTool(f"{self.base}/utf8").use(None)
        self.assertIsInstance(text, str)
        self.assertIn("Title: Café", text)
        self.assertIn("Naïve", text)
        self.assertIn("Résumé text", text)

        empty = WebScrapingTool(f"{self.base}/js").use(None)
        self.assertIsInstance(empty, ToolResult)
        self.assertIn("No readable text", empty.error)

        long = WebScrapingTool(f"{self.base}/long").use(None)
        self.assertTrue(long.endswith("...[truncated]"))
        self.assertLessEqual(len(long), MAX_PAGE_CHARS + len("\n...[truncated]"))

        missing = WebScrapingTool(f"{self.base}/nope").use(None)
        self.assertIn("404", missing.error)


class SpecValidationTests(unittest.TestCase):
    def assertRejected(self, spec, fragment):
        with self.assertRaises(ValueError) as raised:
            compile_agents(spec, FakeModel())
        self.assertIn(fragment, str(raised.exception))

    def test_wrong_types_are_value_errors_not_crashes(self):
        self.assertRejected("not a dict", "JSON object")
        self.assertRejected({"agents": [{"name": ["x"], "role": "r", "work": "w"}]}, "must be a non-empty string")
        self.assertRejected(spec_with(role=5), "'role' must be a non-empty string")
        self.assertRejected(spec_with(work="   "), "'work' must be a non-empty string")
        self.assertRejected(spec_with(give_to=[["B"]]), "give_to entries must be agent names")
        self.assertRejected(spec_with(tools=[{"type": ["wikipedia"]}]), "missing 'type'")
        self.assertRejected(spec_with(tools=[{"type": "wikipedia", "topic": "x", "name": ["n"]}]),
                            "tool name must be a string")
        self.assertRejected(spec_with(tools=[{"type": "wikipedia", "topic": 7}]), "'topic' must be")
        self.assertRejected(spec_with(tools=[{"type": "wikipedia", "topic": "x", "language": 3}]), "language")
        self.assertRejected(spec_with(tools=[{"type": "wikipedia", "topic": "x"},
                                             {"type": "wikipedia", "topic": "y"}]),
                            "Give each tool a distinct 'name'")
        self.assertRejected(spec_with(tools=[{"type": "web_scraping"}]), "missing 'url'")
        self.assertRejected(spec_with(tools=[{"type": "image_analysis", "text": "t"}]), "missing 'url'")

    def test_null_tools_and_links_mean_none(self):
        agents = compile_agents(spec_with(tools=None, give_to=None), FakeModel())
        self.assertEqual(agents[0].tools, {})
        self.assertEqual(agents[0].next_agents, [])

    def test_rag_overlap_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "missing.csv")
            agents = compile_agents(spec_with(tools=[{"type": "rag", "file_paths": [path], "chunk_overlap": 0}]),
                                    FakeModel())
            self.assertEqual(agents[0].tools["rag"].chunk_overlap, 0)
            small = compile_agents(spec_with(tools=[{"type": "rag", "file_paths": [path], "chunk_size": 50}]),
                                   FakeModel())
            self.assertEqual(small[0].tools["rag"].chunk_overlap, 49)
            self.assertRejected(spec_with(tools=[{"type": "rag", "file_paths": [path],
                                                  "chunk_size": 50, "chunk_overlap": 50}]),
                                "smaller than chunk_size")
            self.assertRejected(spec_with(tools=[{"type": "rag", "file_paths": [path], "chunk_overlap": -1}]),
                                "at least 0")

    def test_youtube_needs_a_key(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertRejected(spec_with(tools=[{"type": "youtube_transcript", "keyword": "k"}]), "YOUTUBE_API_KEY")
        with patch.dict("os.environ", {"YOUTUBE_API_KEY": "from-env"}, clear=True):
            agents = compile_agents(spec_with(tools=[{"type": "youtube_transcript", "keyword": "k"}]), FakeModel())
        self.assertEqual(agents[0].tools["youtube_transcript"].api_key, "from-env")

    def test_model_spec_types(self):
        from ensembleai.service import build_model

        for spec in ({}, {"model": 3}, {"model": {"name": ""}}):
            with self.assertRaises(ValueError):
                build_model(spec)
        with self.assertRaises(ValueError):
            build_model({"model": {"name": ["m"]}})
        with self.assertRaises(ValueError):
            build_model({"model": {"name": "m", "api_key": 5}})
        model = build_model({"model": {"name": "m", "api_key": "k"}})
        self.assertEqual(model.name, "m")
        self.assertEqual(model.client.max_retries, 0)

    def test_validate_spec_finds_cycles_and_bad_rounds_without_a_model_call(self):
        model = FakeModel()
        cyclic = {"agents": [
            {"name": "A", "role": "r", "work": "w", "give_to": ["B"]},
            {"name": "B", "role": "r", "work": "w", "give_to": ["A"]},
        ]}
        with self.assertRaises(ValueError):
            validate_spec(cyclic, model)
        with self.assertRaises(ValueError):
            validate_spec(dict(spec_with(), num_rounds=0), model)
        self.assertEqual(model.calls, [])

    def test_tool_cache_reuses_tools_for_identical_specs(self):
        built = []

        def fake_build(tool_spec):
            built.append(tool_spec)
            return RecordingTool(tool_spec["topic"])

        spec = {"agents": [
            {"name": "A", "role": "r", "work": "w", "give_to": ["B"],
             "tools": [{"type": "wikipedia", "topic": "same"}]},
            {"name": "B", "role": "r", "work": "w",
             "tools": [{"type": "wikipedia", "topic": "same"}, {"name": "other", "type": "wikipedia", "topic": "x"}]},
        ]}
        cache = {}
        with patch("ensembleai.service.build_tool", side_effect=fake_build):
            first = quiet(run_spec, spec, model=FakeModel(), tool_cache=cache)
            second = quiet(run_spec, spec, model=FakeModel(), tool_cache=cache)
            quiet(run_spec, spec, model=FakeModel())
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual(len(cache), 2)
        self.assertEqual(len(built), 2 + 3)


class ServerEdgeTests(unittest.TestCase):
    SPEC = {"agents": [{"name": "A", "role": "r", "work": "w"}]}

    def test_broken_pipeline_is_rejected_before_binding(self):
        broken = [
            {"agents": [{"name": "A", "role": "r", "work": "w", "give_to": ["Missing"]}]},
            {"agents": [{"name": "A", "role": "r", "work": "w", "give_to": ["A"]}]},
            {"agents": [{"name": "A", "role": "r", "work": "w", "tools": [{"type": "slack"}]}]},
            {"agents": [{"name": "A", "role": "r", "work": "w"}], "num_rounds": "2"},
        ]
        for spec in broken:
            with self.assertRaises(ValueError):
                create_server(spec, model=FakeModel(), port=0)

    def test_negative_length_and_a_stalled_body(self):
        with patch("ensembleai.service.REQUEST_TIMEOUT_SECONDS", 1):
            server = create_server(self.SPEC, model=FakeModel(), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                connection.request("POST", "/run", body=b"", headers={"Content-Length": "-5"})
                response = connection.getresponse()
                self.assertEqual(response.status, 400)
                self.assertIn("negative", response.read().decode())
                connection.close()

                stalled = socket.create_connection(("127.0.0.1", port), timeout=5)
                stalled.sendall(b"POST /run HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{")
                started = time.monotonic()
                leftover = stalled.recv(1024)
                self.assertLess(time.monotonic() - started, 4)
                self.assertEqual(leftover, b"")
                stalled.close()

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as ok:
                    self.assertEqual(ok.status, 200)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_unsupported_method_is_not_a_crash(self):
        server = create_server(self.SPEC, model=FakeModel(), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                connection.request("DELETE", "/run")
                self.assertEqual(connection.getresponse().status, 501)
                connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class CliEdgeTests(unittest.TestCase):
    SPEC = {"agents": [
        {"name": "A", "role": "r", "work": "w", "give_to": ["B"]},
        {"name": "B", "role": "r", "work": "w"},
    ]}

    def _write(self, directory, spec):
        path = Path(directory) / "pipeline.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return str(path)

    def test_stdout_is_only_the_result_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, self.SPEC)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["run", path], model=FakeModel())
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["order"], ["A", "B"])
        self.assertIn("A (r) is starting its task.", err.getvalue())

    def test_interrupt_exits_130_and_serve_rejects_a_broken_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, self.SPEC)
            err = io.StringIO()
            with patch("ensembleai.cli.run_spec", side_effect=KeyboardInterrupt), contextlib.redirect_stderr(err):
                self.assertEqual(main(["run", path], model=FakeModel()), 130)
            self.assertIn("Interrupted", err.getvalue())

            broken = self._write(directory, {"agents": [{"name": "A", "role": "r", "work": "w", "give_to": ["A"]}]})
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["serve", broken, "--port", "0"], model=FakeModel()), 1)
            self.assertIn("Cycle detected", err.getvalue())

    def test_port_in_use_and_unwritable_output_exit_1(self):
        holder = socket.socket()
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = self._write(directory, self.SPEC)
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    code = main(["serve", path, "--port", str(holder.getsockname()[1])], model=FakeModel())
                self.assertEqual(code, 1)
                self.assertIn("Error:", err.getvalue())

                with contextlib.redirect_stderr(io.StringIO()):
                    code = main(["run", path, "--output", str(Path(directory) / "no" / "dir.json")],
                                model=FakeModel())
                self.assertEqual(code, 1)
        finally:
            holder.close()


if __name__ == "__main__":
    unittest.main()
