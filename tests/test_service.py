import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from ensembleai.cli import main
from ensembleai.service import apply_http_overrides, compile_agents, create_server, run_spec
from ensembleai.tools.query import retrieval_query
from tests.fakes import FakeModel


SPEC = {
    "num_rounds": 1,
    "agents": [
        {
            "name": "Researcher",
            "role": "research specialist",
            "work": "gather notes",
            "give_to": ["Writer"],
        },
        {
            "name": "Writer",
            "role": "writer",
            "work": "write the brief",
        },
    ],
}


class ServiceTests(unittest.TestCase):
    def test_give_to_must_be_a_list_of_names(self):
        spec = {
            "agents": [
                {"name": "Researcher", "role": "r", "work": "w", "give_to": "Writer"}
            ]
        }
        with self.assertRaises(ValueError) as raised:
            compile_agents(spec, FakeModel())
        self.assertIn("give_to must be a list", str(raised.exception))

    def test_unknown_link_raises(self):
        spec = {
            "agents": [
                {"name": "Researcher", "role": "r", "work": "w", "give_to": ["Missing"]}
            ]
        }
        with self.assertRaises(ValueError) as raised:
            compile_agents(spec, FakeModel())
        self.assertIn("unknown agent 'Missing'", str(raised.exception))

    def test_duplicate_agent_name_raises(self):
        spec = {
            "agents": [
                {"name": "Writer", "role": "r", "work": "w"},
                {"name": "Writer", "role": "r", "work": "w"},
            ]
        }
        with self.assertRaises(ValueError):
            compile_agents(spec, FakeModel())

    def test_unknown_tool_type_raises(self):
        spec = {
            "agents": [
                {
                    "name": "Worker",
                    "role": "r",
                    "work": "w",
                    "tools": [{"type": "slack"}],
                }
            ]
        }
        with self.assertRaises(ValueError) as raised:
            compile_agents(spec, FakeModel())
        self.assertIn("Unknown tool type", str(raised.exception))

    def test_run_spec_returns_downstream_output(self):
        result = run_spec(SPEC, model=FakeModel())
        self.assertEqual(result["order"], ["Researcher", "Writer"])
        self.assertTrue(result["ok"])
        self.assertIn("answer", result["rounds"][0]["agents"][1]["output"])

    def test_http_override_rejects_extra_fields_and_huge_rounds(self):
        with self.assertRaises(ValueError):
            apply_http_overrides(SPEC, {"model": "other"})
        with self.assertRaises(ValueError):
            apply_http_overrides(SPEC, {"num_rounds": 11})
        merged = apply_http_overrides(SPEC, {"num_rounds": 2})
        self.assertEqual(merged["num_rounds"], 2)
        self.assertEqual(SPEC["num_rounds"], 1)

    def test_http_health_and_run(self):
        server = create_server(SPEC, model=FakeModel(), host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                body = json.loads(response.read().decode())
            self.assertEqual(body, {"status": "ok"})

            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/run",
                data=b"{}",
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                body = json.loads(response.read().decode())
            self.assertEqual(body["order"], ["Researcher", "Writer"])

            bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/run",
                data=b'{"num_rounds": 99}',
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(bad, timeout=5)
            self.assertEqual(raised.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_cli_run_writes_output(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = Path(directory) / "pipeline.json"
            output = Path(directory) / "result.json"
            pipeline.write_text(json.dumps(SPEC), encoding="utf-8")
            code = main(["run", str(pipeline), "--output", str(output)], model=FakeModel())
            self.assertEqual(code, 0)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["order"], ["Researcher", "Writer"])

    def test_retrieval_query_includes_upstream_context(self):
        query = retrieval_query("verify the claim", "From Researcher:\n" + ("x" * 3000))
        self.assertTrue(query.startswith("verify the claim\nFrom Researcher:"))
        self.assertLessEqual(len(query), len("verify the claim\n") + 2000)


if __name__ == "__main__":
    unittest.main()
