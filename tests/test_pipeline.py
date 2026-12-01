import unittest

from ensembleai.agents.agents import Agent
from ensembleai.environments.environment import Environment
from tests.fakes import BrokenTool, FakeModel, LegacyTool, RecordingTool


def agent(name, model, role="role", work="do the work"):
    return Agent(name=name, model_instance=model, role=role, work=work)


class PipelineTests(unittest.TestCase):
    def test_every_tool_runs_and_reaches_the_model(self):
        model = FakeModel()
        researcher = agent("Researcher", model, work="research climate")
        wiki = RecordingTool("wiki")
        web = RecordingTool("web")
        researcher.add_tool("custom_wiki", wiki)
        researcher.add_tool("web_scraping", web)

        result = Environment(agents=[researcher]).start()

        self.assertEqual(wiki.seen, [""])
        self.assertEqual(web.seen, [""])
        context = model.calls[0]["context"]
        self.assertIn("[custom_wiki]\nwiki result", context)
        self.assertIn("[web_scraping]\nweb result", context)
        self.assertEqual(result["rounds"][0]["agents"][0]["output"], "Researcher answer 1")
        self.assertTrue(result["ok"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(researcher.messages), 2)
        self.assertEqual(researcher.interaction_history[0]["tools"]["custom_wiki"], "wiki result")

    def test_legacy_tool_without_context_still_runs(self):
        model = FakeModel()
        worker = agent("Worker", model)
        worker.add_tool("legacy", LegacyTool())

        Environment(agents=[worker]).start()

        self.assertIn("legacy result", model.calls[0]["context"])

    def test_tool_failure_is_included_and_the_agent_still_answers(self):
        model = FakeModel()
        worker = agent("Worker", model)
        worker.add_tool("broken", BrokenTool())

        result = Environment(agents=[worker]).start()

        self.assertIn("Tool 'broken' failed: boom", model.calls[0]["context"])
        self.assertEqual(result["rounds"][0]["agents"][0]["output"], "Worker answer 1")
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["tool"], "broken")

    def test_give_to_delivers_upstream_output_to_the_next_agent_and_its_tools(self):
        model = FakeModel()
        researcher = agent("Researcher", model, role="research specialist")
        checker = agent("FactChecker", model, role="fact checking specialist")
        tool = RecordingTool("passages")
        checker.add_tool("RAG", tool)
        researcher.give_to(checker)

        result = Environment(agents=[researcher, checker]).start()

        self.assertEqual(result["order"], ["Researcher", "FactChecker"])
        self.assertIn("From Researcher (research specialist):", tool.seen[0])
        self.assertIn("Researcher answer 1", tool.seen[0])
        self.assertIn("Researcher answer 1", model.calls[1]["context"])
        self.assertIn("[RAG]\npassages result", model.calls[1]["context"])

    def test_agent_linked_but_omitted_from_the_list_still_runs(self):
        model = FakeModel()
        writer = agent("Writer", model)
        researcher = agent("Researcher", model)
        researcher.give_to(writer)

        result = Environment(agents=[researcher]).start()

        self.assertEqual(result["order"], ["Researcher", "Writer"])
        self.assertIn("From Researcher", model.calls[1]["context"])

    def test_fan_in_receives_every_upstream_agent(self):
        model = FakeModel()
        left = agent("Left", model)
        right = agent("Right", model)
        join = agent("Join", model)
        left.give_to(join)
        right.give_to(join)

        Environment(agents=[left, right, join]).start()

        joined = model.calls[2]["context"]
        self.assertIn("From Left", joined)
        self.assertIn("From Right", joined)
        self.assertIn("Left answer", joined)
        self.assertIn("Right answer", joined)

    def test_cycle_raises_before_any_agent_runs(self):
        model = FakeModel()
        first = agent("First", model)
        second = agent("Second", model)
        first.give_to(second)
        second.give_to(first)

        with self.assertRaises(ValueError) as raised:
            Environment(agents=[first, second]).start()

        self.assertIn("Cycle detected", str(raised.exception))
        self.assertIn("First", str(raised.exception))
        self.assertEqual(model.calls, [])

    def test_second_round_gets_new_upstream_output_without_stacking_the_first(self):
        model = FakeModel()
        researcher = agent("Researcher", model)
        writer = agent("Writer", model)
        researcher.give_to(writer)

        result = Environment(agents=[researcher, writer], num_rounds=2).start()

        writer_round_two = model.calls[3]["context"]
        self.assertIn("Your previous output:\nWriter answer 2", writer_round_two)
        self.assertIn("Researcher answer 3", writer_round_two)
        self.assertNotIn("Researcher answer 1", writer_round_two)
        self.assertEqual(len(result["rounds"]), 2)
        self.assertEqual(result["rounds"][1]["agents"][1]["name"], "Writer")

    def test_starting_twice_does_not_duplicate_the_execution_order(self):
        model = FakeModel()
        worker = agent("Worker", model)
        env = Environment(agents=[worker])

        env.start()
        env.start()

        self.assertEqual([call["name"] for call in model.calls], ["Worker", "Worker"])
        self.assertEqual(env.execution_order, [worker])

    def test_duplicate_give_to_is_a_single_link(self):
        model = FakeModel()
        source = agent("Source", model)
        dest = agent("Dest", model)
        source.give_to(dest, dest)
        source.give_to(dest)

        Environment(agents=[source, dest]).start()

        self.assertEqual(model.calls[1]["context"].count("From Source"), 1)

    def test_empty_pipeline_and_bad_rounds_raise(self):
        with self.assertRaises(ValueError):
            Environment(agents=[])
        model = FakeModel()
        with self.assertRaises(ValueError):
            Environment(agents=[agent("Worker", model)], num_rounds=0)


if __name__ == "__main__":
    unittest.main()
