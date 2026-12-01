import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ensembleai.models.llm_model import LLMModel
from ensembleai.tools.rag_tool import RAGTool
from ensembleai.tools.tools import ToolResult
from ensembleai.tools.wikipedia_tool import WikipediaTool
from ensembleai.tools.youtube_tool import YouTubeTranscriptTool
from groq import RateLimitError
from youtube_transcript_api import TranscriptsDisabled


def _pdf(path, text):
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    Path(path).write_bytes(out)


def _rate_limit():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("slow down", response=response, body=None)


class _Completions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        class Message:
            content = reply

        class Choice:
            message = Message()

        class Completion:
            choices = [Choice()]

        return Completion()


class _Client:
    def __init__(self, replies):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions(replies)


class InstalledPackageTests(unittest.TestCase):
    def test_rag_indexes_csv_and_pdf_and_keeps_going_after_a_bad_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "notes.csv"
            pdf_path = root / "notes.pdf"
            csv_path.write_text("topic,note\nglacier,stores fresh water\n", encoding="utf-8")
            _pdf(pdf_path, "Quantum glacier dataset")
            missing = root / "missing.csv"

            tool = RAGTool([str(csv_path), str(pdf_path), str(missing), str(root / "notes.txt")])

            self.assertIsNotNone(tool.vector_store)
            self.assertIn(str(root / "notes.txt"), tool.skipped)
            self.assertTrue(any("missing.csv" in item for item in tool.load_errors))

            class Agent:
                work = "fresh water stored in glaciers"

            found = tool.use(Agent(), context="From Researcher:\nglacier")
            self.assertIsInstance(found, ToolResult)
            self.assertIn("glacier", found.text.lower())
            self.assertIn("missing.csv", found.error)
            self.assertTrue(
                "Quantum" in found.text or any("notes.pdf" in item for item in tool.load_errors)
            )

            broken = RAGTool([str(missing)])
            empty = broken.use(Agent(), context="")
            self.assertIsInstance(empty, ToolResult)
            self.assertIn("missing.csv", empty.error)

    def test_groq_client_rejects_a_missing_key_and_retries_a_rate_limit(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GROQ_API_KEY", None)
            with self.assertRaises(ValueError) as raised:
                LLMModel(name="demo-model")
        self.assertIn("GROQ_API_KEY", str(raised.exception))

        with self.assertRaises(ValueError):
            LLMModel(name="demo-model", api_key="test-key", max_retries=0)

        model = LLMModel(name="demo-model", api_key="test-key", max_retries=3)
        client = _Client([_rate_limit(), "pong"])
        model.client = client
        with patch("ensembleai.models.llm_model.time.sleep") as sleeper:
            reply = model.generate("Tester", model.name, "reply pong", "assistant", "ping")
        self.assertEqual(reply, "pong")
        self.assertEqual(len(client.chat.completions.calls), 2)
        sleeper.assert_called_once()
        sent = client.chat.completions.calls[-1]["messages"]
        self.assertIn("Tester", sent[0]["content"])
        self.assertEqual(sent[1]["content"], "ping")

        empty = LLMModel(name="demo-model", api_key="test-key", max_retries=2)
        empty_client = _Client([])
        empty.client = empty_client

        class EmptyCompletion:
            choices = []

        empty_client.chat.completions.replies = [EmptyCompletion()]
        # create() returns the object when it is not an Exception. Override.
        empty_client.chat.completions.create = lambda **kwargs: EmptyCompletion()
        with self.assertRaises(RuntimeError) as raised:
            empty.complete([{"role": "user", "content": "ping"}])
        self.assertIn("no choices", str(raised.exception))

    def test_youtube_lookup_reports_missing_videos_and_disabled_transcripts(self):
        tool = YouTubeTranscriptTool(api_key="test-key", keyword="glaciers")

        class ListCall:
            def __init__(self, payload):
                self.payload = payload

            def execute(self):
                return self.payload

        class Search:
            def list(self, **kwargs):
                return ListCall({"items": []})

        class Youtube:
            def search(self):
                return Search()

        with patch("ensembleai.tools.youtube_tool.build", return_value=Youtube()):
            missing = tool.use(agent=None)
        self.assertIsInstance(missing, ToolResult)
        self.assertIn("No videos found", missing.error)

        class SearchHit:
            def list(self, **kwargs):
                return ListCall({
                    "items": [{
                        "id": {"videoId": "abc123"},
                        "snippet": {"title": "Glaciers"},
                    }]
                })

        class YoutubeHit:
            def search(self):
                return SearchHit()

        class Api:
            def fetch(self, video_id):
                raise TranscriptsDisabled(video_id)

        with patch("ensembleai.tools.youtube_tool.build", return_value=YoutubeHit()), \
                patch("ensembleai.tools.youtube_tool.YouTubeTranscriptApi", Api):
            disabled = tool.use(agent=None)
        self.assertIsInstance(disabled, ToolResult)
        self.assertIn("disabled", disabled.error.lower())

        class Fetched:
            def to_raw_data(self):
                return [{"text": "Ice stores fresh water."}]

        class GoodApi:
            def fetch(self, video_id):
                return Fetched()

        with patch("ensembleai.tools.youtube_tool.build", return_value=YoutubeHit()), \
                patch("ensembleai.tools.youtube_tool.YouTubeTranscriptApi", GoodApi):
            transcript = tool.use(agent=None)
        self.assertIn("Ice stores fresh water.", transcript)
        self.assertIn("abc123", transcript)

    def test_wikipedia_missing_page_is_an_error_and_a_real_page_returns_text(self):
        missing = WikipediaTool(topic="ThisPageDoesNotExistEnsembleAI12345").use(agent=None)
        if isinstance(missing, ToolResult) and "request failed" in (missing.error or ""):
            self.skipTest(f"Wikipedia is unreachable: {missing.error}")
        self.assertIsInstance(missing, ToolResult)
        self.assertIn("does not exist", missing.error)

        page = WikipediaTool(topic="Python (programming language)", max_chars=400).use(agent=None)
        self.assertIsInstance(page, str)
        self.assertIn("Python", page)

    @unittest.skipUnless(os.environ.get("YOUTUBE_API_KEY"), "YOUTUBE_API_KEY is not set")
    def test_live_youtube_transcript(self):
        tool = YouTubeTranscriptTool(
            api_key=os.environ["YOUTUBE_API_KEY"],
            keyword="glacier",
            max_chars=500,
        )
        result = tool.use(agent=None)
        text = result.text if isinstance(result, ToolResult) else result
        self.assertTrue(text.strip())
        self.assertNotIn("YouTube request failed", text)


if __name__ == "__main__":
    unittest.main()
