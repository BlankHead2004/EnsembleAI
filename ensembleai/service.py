import contextlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ensembleai.agents.agents import Agent
from ensembleai.environments.environment import Environment

MAX_HTTP_ROUNDS = 10
MAX_BODY_BYTES = 1_000_000
REQUEST_TIMEOUT_SECONDS = 30


def _require(item, field):
    value = item.get(field)
    label = item.get("name") or item.get("type") or "?"
    if value is None or value == "":
        raise ValueError(f"'{label}' is missing '{field}'")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{label}' field '{field}' must be a non-empty string")
    return value


def _optional_str(spec, field, default=None):
    value = spec.get(field)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' must be a non-empty string")
    return value


def _optional_int(spec, field, default, minimum=1):
    if field not in spec or spec[field] is None:
        return default
    value = spec[field]
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"'{field}' must be an integer of at least {minimum}")
    return value


def _file_paths(spec):
    file_paths = spec.get("file_paths")
    if (
        not isinstance(file_paths, list)
        or not file_paths
        or not all(isinstance(path, str) and path for path in file_paths)
    ):
        raise ValueError("RAG file_paths must be a non-empty list of paths")
    return file_paths


def build_tool(spec):
    tool_type = spec.get("type")
    if tool_type == "wikipedia":
        topic = _require(spec, "topic")
        max_chars = _optional_int(spec, "max_chars", 1000)
        from ensembleai.tools.wikipedia_tool import WikipediaTool
        return WikipediaTool(
            topic=topic,
            language=_optional_str(spec, "language", "en"),
            max_chars=max_chars,
        )
    if tool_type == "web_scraping":
        from ensembleai.tools.webscraper_tool import WebScrapingTool
        return WebScrapingTool(url=_require(spec, "url"))
    if tool_type == "image_analysis":
        from ensembleai.tools.image_analysis_tool import ImageAnalysisTool
        return ImageAnalysisTool(text=_require(spec, "text"), url=_require(spec, "url"))
    if tool_type == "youtube_transcript":
        import os
        api_key = _optional_str(spec, "api_key") or os.environ.get("YOUTUBE_API_KEY")
        if not api_key:
            raise ValueError("YouTube tool requires api_key or the YOUTUBE_API_KEY environment variable")
        keyword = _require(spec, "keyword")
        max_chars = _optional_int(spec, "max_chars", 12000)
        from ensembleai.tools.youtube_tool import YouTubeTranscriptTool
        return YouTubeTranscriptTool(
            api_key=api_key,
            keyword=keyword,
            channel_name=_optional_str(spec, "channel_name"),
            max_chars=max_chars,
        )
    if tool_type == "rag":
        file_paths = _file_paths(spec)
        chunk_size = _optional_int(spec, "chunk_size", 1000)
        chunk_overlap = _optional_int(spec, "chunk_overlap", min(200, chunk_size - 1), minimum=0)
        if chunk_overlap >= chunk_size:
            raise ValueError("RAG chunk_overlap must be smaller than chunk_size")
        from ensembleai.tools.rag_tool import RAGTool
        return RAGTool(
            file_paths=file_paths,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    raise ValueError(f"Unknown tool type '{tool_type}'")


def _tool_key(tool_spec):
    return json.dumps(tool_spec, sort_keys=True, default=str)


def compile_agents(spec, model, tool_cache=None):
    """Build agents and give_to links from a pipeline dict.

    When `tool_cache` is a dict, tools are reused across calls for identical
    tool specs, so a server does not rebuild a RAG index on every request.
    """
    if not isinstance(spec, dict):
        raise ValueError("Pipeline must be a JSON object")
    items = spec.get("agents")
    if not isinstance(items, list) or not items:
        raise ValueError("Pipeline agents must be a non-empty list")

    names = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each agent must be a JSON object")
        name = _require(item, "name")
        if name in names:
            raise ValueError(f"Duplicate agent name '{name}'")
        names.append(name)

    by_name = {}
    for item in items:
        agent = Agent(
            name=item["name"],
            model_instance=model,
            role=_require(item, "role"),
            work=_require(item, "work"),
        )
        tools = item.get("tools", [])
        if tools is None:
            tools = []
        if not isinstance(tools, list):
            raise ValueError(f"Agent '{item['name']}' tools must be a list")
        for tool_spec in tools:
            if not isinstance(tool_spec, dict) or not isinstance(tool_spec.get("type"), str) or not tool_spec["type"]:
                raise ValueError(f"Agent '{item['name']}' has a tool missing 'type'")
            tool_name = tool_spec.get("name") or tool_spec["type"]
            if not isinstance(tool_name, str):
                raise ValueError(f"Agent '{item['name']}' tool name must be a string")
            if tool_name in agent.tools:
                raise ValueError(
                    f"Agent '{item['name']}' has two tools named '{tool_name}'. "
                    "Give each tool a distinct 'name'."
                )
            if tool_cache is None:
                tool = build_tool(tool_spec)
            else:
                key = _tool_key(tool_spec)
                if key not in tool_cache:
                    tool_cache[key] = build_tool(tool_spec)
                tool = tool_cache[key]
            agent.add_tool(tool_name, tool)
        by_name[item["name"]] = agent

    for item in items:
        links = item.get("give_to", [])
        if links is None:
            links = []
        if not isinstance(links, list):
            raise ValueError(f"Agent '{item['name']}' give_to must be a list of agent names")
        for dest in links:
            if not isinstance(dest, str):
                raise ValueError(f"Agent '{item['name']}' give_to entries must be agent names")
            if dest not in by_name:
                raise ValueError(f"Agent '{item['name']}' links to unknown agent '{dest}'")
            by_name[item["name"]].give_to(by_name[dest])

    return [by_name[item["name"]] for item in items]


def validate_spec(spec, model, tool_cache=None):
    """Check a pipeline without calling the model. Raises ValueError on any problem."""
    agents = compile_agents(spec, model, tool_cache=tool_cache)
    environment = Environment(agents=agents, num_rounds=_rounds(spec))
    with contextlib.redirect_stdout(io.StringIO()):
        environment.validate_pipeline()
    return agents


def build_model(spec):
    from ensembleai.models.llm_model import LLMModel

    model_spec = spec.get("model")
    max_tokens = None
    if isinstance(model_spec, str):
        name = model_spec
        api_key = None
    elif isinstance(model_spec, dict):
        name = model_spec.get("name")
        api_key = model_spec.get("api_key")
        max_tokens = model_spec.get("max_tokens")
    else:
        name = None
        api_key = None
    if not name:
        raise ValueError("Pipeline model.name is required")
    if not isinstance(name, str):
        raise ValueError("Pipeline model.name must be a string")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("Pipeline model.api_key must be a string")
    if max_tokens is not None and (
        not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
    ):
        raise ValueError("Pipeline model.max_tokens must be an integer of at least 1")
    return LLMModel(name=name, api_key=api_key, max_tokens=max_tokens)


def _rounds(spec):
    num_rounds = spec.get("num_rounds", 1)
    if not isinstance(num_rounds, int) or isinstance(num_rounds, bool) or num_rounds < 1:
        raise ValueError("num_rounds must be an integer of at least 1")
    return num_rounds


def run_spec(spec, model=None, tool_cache=None):
    """Compile a pipeline dict and run it. A fresh agent graph is built each call."""
    if model is None:
        model = build_model(spec)
    agents = compile_agents(spec, model, tool_cache=tool_cache)
    return Environment(agents=agents, num_rounds=_rounds(spec)).start()


def load_spec(path):
    with open(path, encoding="utf-8") as handle:
        spec = json.load(handle)
    if not isinstance(spec, dict):
        raise ValueError("Pipeline file must contain a JSON object")
    return spec


def apply_http_overrides(spec, body):
    if body is None:
        body = {}
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    extra = set(body) - {"num_rounds"}
    if extra:
        raise ValueError("Only num_rounds can be overridden")
    merged = dict(spec)
    if "num_rounds" in body:
        rounds = body["num_rounds"]
        if not isinstance(rounds, int) or isinstance(rounds, bool) or not 1 <= rounds <= MAX_HTTP_ROUNDS:
            raise ValueError(f"num_rounds must be an integer from 1 to {MAX_HTTP_ROUNDS}")
        merged["num_rounds"] = rounds
    return merged


def _handler_factory(spec, model, tool_cache):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        # Without a socket timeout a client that never sends its body holds a thread forever.
        timeout = REQUEST_TIMEOUT_SECONDS

        def _send(self, status, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/health":
                self._send(200, {"status": "ok"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/run":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "Content-Length must be an integer"})
                return
            if length < 0:
                self._send(400, {"error": "Content-Length must not be negative"})
                return
            if length > MAX_BODY_BYTES:
                self._send(400, {"error": "Request body is too large"})
                return
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
                merged = apply_http_overrides(spec, body)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
                return
            try:
                with lock:
                    result = run_spec(merged, model=model, tool_cache=tool_cache)
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200 if result.get("ok", True) else 502, result)

        def log_message(self, fmt, *args):
            print(f"[ensembleai] {self.address_string()} {fmt % args}")

    return Handler


def create_server(spec, model=None, host="127.0.0.1", port=8000):
    """Validate the pipeline, then bind. A broken pipeline raises ValueError here,
    not on the first request."""
    if model is None:
        model = build_model(spec)
    tool_cache = {}
    validate_spec(spec, model, tool_cache=tool_cache)
    handler = _handler_factory(spec, model, tool_cache)
    return ThreadingHTTPServer((host, port), handler)


def serve(spec, model=None, host="127.0.0.1", port=8000):
    server = create_server(spec, model=model, host=host, port=port)
    print(f"EnsembleAI service listening on http://{host}:{port}")
    print("GET /health   POST /run")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        server.server_close()
