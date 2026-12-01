# 🤖 EnsembleAI

<p align="center">
  <img src="https://avatars.githubusercontent.com/u/195958544?v=4" alt="EnsembleAI Logo" width="200" height="200">
</p>

<p align="center">
  <b>A powerful orchestration framework for building multi-agent AI systems</b>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#tools-library">Tools Library</a> •
  <a href="#installation">Installation</a> •
  <a href="#environment-variables">Environment Variables</a> •
  <a href="#usage">Usage</a> •
  <a href="#examples">Examples</a> •
  <a href="#service">Service</a> •
  <a href="#roadmap">Roadmap</a> •
  <a href="#contributing">Contributing</a>
</p>

<a id="overview"></a>

## 📋 Overview

EnsembleAI is a versatile framework for creating and orchestrating multi-agent AI systems. It allows you to define specialized agents with different roles, provide them with tools, and organize them in a workflow. Agents run in dependency order: an agent starts after every agent that links to it has finished, and it receives that output.

<a id="features"></a>

## ✨ Features

- **Agent Orchestration**: Create, manage, and connect multiple AI agents in a single environment
- **Tool Integration**: Every tool attached to an agent runs. The tool name is a label, and the results are handed to the model with any upstream output
- **Pipeline Configuration**: `give_to` links decide execution order and carry each agent's written output to the next agent
- **Multi-Round Execution**: Each later round sees the new upstream output and the agent's own previous output
- **Powerful LLM Support**: Built-in support for Groq LLMs
- **Runnable Service**: Run a pipeline from JSON, or serve `GET /health` and `POST /run`

<a id="tools-library"></a>

## 🔧 Tools Library

Tools fetch source material. The agent writes the final answer from that material, its task, and anything delivered by `give_to`.

- **YouTubeTranscriptTool**: Fetch a video transcript
- **ImageAnalysisTool**: Describe an image with a vision completion
- **WebScrapingTool**: Read the title, headings, and paragraphs of a page
- **RAGTool**: Retrieve PDF and CSV passages. The search query is the agent task plus upstream output
- **WikipediaTool**: Retrieve a Wikipedia summary

Each tool's tips are listed under its example in [Examples](#examples).

<a id="installation"></a>

## 🚀 Installation

### Prerequisites

- Python 3.10+
- pip

### Installation Steps

1. Clone the repository:
```bash
git clone https://github.com/BlankHead2004/EnsembleAI.git
cd EnsembleAI
```

2. Install the current version from the repository:

```bash
pip install -e .
```

Avoid `pip install ensembleai` for now. The PyPI release is older (1.2.6) and does not include the command-line tool or the service.

---

<a id="environment-variables"></a>

## 🔐 Environment Variables

Set up your environment variables:

```bash
export GROQ_API_KEY=your_groq_api_key
export YOUTUBE_API_KEY=your_youtube_api_key  # Only needed for YouTube tool
```

`LLMModel` falls back to `GROQ_API_KEY` when no `api_key` is passed.

**Tip:** Prefer the environment variable over `"api_key"` in a pipeline file, so the key is not committed along with the pipeline.

---

## 🧠 Choosing a model

Groq retires models regularly, and a retired id fails with a `model_decommissioned`
or `model_not_found` error. The examples below use `qwen/qwen3.8-27b`, which also
accepts image input. Check what your key can actually serve before relying on an id:

```bash
curl -s https://api.groq.com/openai/v1/models \
  -H "Authorization: Bearer $GROQ_API_KEY" | python3 -m json.tool
```

**Output limits.** If a run fails with "exceeds the enforced limit", cap the reply length. In a pipeline file, use `"model": {"name": "...", "max_tokens": 512}`. In Python, use `LLMModel(name=..., api_key=..., max_tokens=512)`. On a low per-minute limit, a multi-agent run pauses between calls, so expect it to take minutes.

---

<a id="usage"></a>

## 🎮 Usage

### 🚀 Quick Start

```python
from ensembleai import Environment, LLMModel
from ensembleai.agents import Agent
from ensembleai.tools import RAGTool, WebScrapingTool, WikipediaTool, YouTubeTranscriptTool, ImageAnalysisTool

# Initialize LLM model
model = LLMModel(
    name="qwen/qwen3.8-27b",  # or any model currently served by Groq
    api_key="your_groq_api_key"
)

# Create agents
researcher = Agent(
    name="Researcher",
    model_instance=model,
    role="research specialist",
    work="gather and analyze information on quantum computing"
)

writer = Agent(
    name="Writer",
    model_instance=model,
    role="content writer",
    work="create engaging content based on research findings"
)

# Add tools to agents
researcher.add_tool("wikipedia", WikipediaTool(topic="quantum computing"))

# Connect agents
researcher.give_to(writer)

# Create environment and run
env = Environment(agents=[researcher, writer], num_rounds=1)
result = env.start()
# result["order"] is the resolved pipeline
# result["rounds"][0]["agents"][-1]["output"] is the writer's answer
```

---

### 🔁 Creating a Pipeline

```python
# Create four different agents
data_collector = Agent(name="DataCollector", model_instance=model, role="data collector", work="collect data from various sources")
analyst = Agent(name="Analyst", model_instance=model, role="data analyst", work="analyze data for insights")
content_creator = Agent(name="ContentCreator", model_instance=model, role="content creator", work="create content from insights")
reviewer = Agent(name="Reviewer", model_instance=model, role="reviewer", work="review and refine content")

# Add tools
data_collector.add_tool("web_scraping", WebScrapingTool(url="https://example.com/data"))
analyst.add_tool("RAG", RAGTool(file_paths=["research.pdf", "data.csv"]))

# Define connections
data_collector.give_to(analyst)
analyst.give_to(content_creator)
content_creator.give_to(reviewer)

# Create environment and run for 2 rounds
env = Environment(agents=[data_collector, analyst, content_creator, reviewer], num_rounds=2)
env.start()
```

---

#### Tips

- Check `ok` and `errors` before you use a run's output. A failed tool does not stop the run, and the agent still writes an answer.
- If `errors` lists a tool for an agent, don't rely on that agent's text. Models can write plausible content for a tool that returned nothing. Rerun the pipeline, or check the source yourself.
- Create a new `Agent` for each independent run. Agents keep their message history across `start()` calls.

<a id="examples"></a>

## 🧩 Examples

### 🎥 YouTube Video Analysis

```python
from ensembleai import Environment, LLMModel
from ensembleai.agents import Agent
from ensembleai.tools import YouTubeTranscriptTool

# Initialize model
model = LLMModel(name="qwen/qwen3.8-27b", api_key="your_groq_api_key")

# Create agent
video_analyst = Agent(
    name="VideoAnalyst",
    model_instance=model,
    role="video content analyst",
    work="analyze and summarize the key points from the video"
)

# Add YouTube tool
video_analyst.add_tool(
    "youtube_transcript", 
    YouTubeTranscriptTool(
        api_key="your_youtube_api_key",
        keyword="quantum computing explained",
        channel_name="PBS Space Time"
    )
)

# Run the environment
env = Environment(agents=[video_analyst])
env.start()
```

---

#### Tips: YouTube

- Set `channel_name` to pick the right video. Without it, the most-viewed match is used.
- For long videos, raise `max_chars`. The transcript is cut at 12,000 characters by default.
- If transcripts stop working, upgrade `youtube_transcript_api`. It is an unofficial library and changes when YouTube changes.

---

### 🖼️ Image Analysis

```python
from ensembleai import Environment, LLMModel
from ensembleai.agents import Agent
from ensembleai.tools import ImageAnalysisTool

# Initialize model
model = LLMModel(name="qwen/qwen3.8-27b", api_key="your_groq_api_key")

# Create agent
image_analyst = Agent(
    name="ImageAnalyst",
    model_instance=model,
    role="image interpreter",
    work="describe and analyze the contents of the image in detail"
)

# Add image analysis tool
image_analyst.add_tool(
    "image_analysis", 
    ImageAnalysisTool(
        text="What can you see in this image?",
        url="https://httpbin.org/image/png"
    )
)

# Run the environment
env = Environment(agents=[image_analyst])
env.start()
```

---

#### Tips: image input

- Use a direct link to the image file. Redirects are not followed, so use the final URL. For example, `https://picsum.photos/...` redirects.
- If the host refuses Groq's fetcher (Wikimedia Commons returns 403), download the image and send it as a base64 data URL instead:

```python
import base64

data = base64.b64encode(open("img.png", "rb").read()).decode()
url = f"data:image/png;base64,{data}"
```

- Use a vision-capable model, such as `qwen/qwen3.8-27b`. Check important descriptions against the image.

---

### 🔍 Multi-Agent Research

```python
from ensembleai import Environment, LLMModel
from ensembleai.agents import Agent
from ensembleai.tools import WebScrapingTool, RAGTool, WikipediaTool

# Initialize model
model = LLMModel(name="qwen/qwen3.8-27b", api_key="your_groq_api_key")

# Create agents
researcher = Agent(
    name="Researcher",
    model_instance=model,
    role="research specialist",
    work="gather information about climate change"
)

fact_checker = Agent(
    name="FactChecker",
    model_instance=model,
    role="fact checking specialist",
    work="verify information and identify potential inaccuracies"
)

content_creator = Agent(
    name="ContentCreator",
    model_instance=model,
    role="content creator",
    work="create informative content based on verified research"
)

# Add tools
researcher.add_tool("web_scraping", WebScrapingTool(url="https://science.nasa.gov/climate-change/"))
researcher.add_tool("wikipedia", WikipediaTool(topic="climate change"))
fact_checker.add_tool("RAG", RAGTool(file_paths=["climate_research.pdf"]))

# Define connections
researcher.give_to(fact_checker)
fact_checker.give_to(content_creator)

# Run the environment
env = Environment(agents=[researcher, fact_checker, content_creator])
env.start()
```

---

#### Tips: research tools

- Check a site's `robots.txt` and terms of use before you scrape it.
- Use a server-rendered page. The scraper reads only the title, meta description, `h1`–`h3` headings, and paragraphs. Pages that need JavaScript return no text.
- RAG reads `.pdf` and `.csv` files only. Convert other formats first, and use PDFs that contain selectable text. Run OCR on scanned PDFs. The first run downloads the embedding model `sentence-transformers/all-MiniLM-L6-v2`, so it needs network access.
- Use the exact Wikipedia page title for `topic`. The tool returns the page's lead summary.

---

<a id="service"></a>

## 🌐 Service

`examples/research.json` is a pipeline file. Both of the researcher's tools run, and each `give_to` link is a real handoff.

```bash
python -m ensembleai run examples/research.json --output result.json
python -m ensembleai serve examples/research.json --port 8000
```

`ensembleai run` prints the result JSON on stdout and agent progress on stderr, so `ensembleai run pipeline.json > result.json` gives a clean file.

`GET /health` returns `{"status": "ok"}`. `POST /run` runs the pipeline and returns the same JSON as `Environment.start()`. The body may set `num_rounds` from 1 to 10. The service builds each tool once, so a RAG index is not rebuilt per request.

A missing `give_to` target, a duplicate agent name, an unknown tool type, a wrongly typed field, or a cycle fails before any model call. `ensembleai serve` checks the pipeline before it starts listening and exits 1 if it is broken.

A finished run has `ok` and `errors`. A tool that finds nothing, a failed fetch, or a model exception is listed there. Later agents still run. `ensembleai run` writes the JSON and exits 1 when `ok` is false. `POST /run` returns 502 with that same body.

If a reply contains `<think>...</think>` reasoning blocks, as some reasoning models produce, they are removed before the output reaches the next agent.

#### Tips: service

- Keep the service on `127.0.0.1`. It has no authentication, so for remote access put it behind a gateway that adds authentication and TLS. Error responses can include internal details, so do not expose them publicly.
- Requests are handled one at a time. Set client timeouts longer than your longest run.
- Restart the service after changing input files, because the RAG index loads at startup.
- In scripts, check the exit code of `ensembleai run`. A failed run still writes the output file, so read `errors` in that file for details.

<a id="roadmap"></a>

## 🛣️ Roadmap

- ⬜ Support for more LLM providers  
- 🧰 Additional specialized tools  
- 🌐 Web interface for agent orchestration  
- 💬 Real-time agent interaction  
- 📊 Enhanced visualization of agent workflows  
- 🧠 Memory and state management improvements  

---

<a id="contributing"></a>

## 👥 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create your feature branch:  
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. Commit your changes:  
   ```bash
   git commit -m 'Add some amazing feature'
   ```
4. Push to the branch:  
   ```bash
   git push origin feature/amazing-feature
   ```
5. Open a Pull Request

Run the tests before opening a pull request:

```bash
pip install -e .
python -m unittest discover -v
```

No API keys are needed for the default run. The end-to-end tests point the Groq SDK at a local fake server. A few tests read Wikipedia and download the embedding model on first run, so they need network access.

To also run the live tests against Groq, set `GROQ_API_KEY`. They use a small amount of quota and run only when the key is set. Set `GROQ_MODEL` to choose the model (default `qwen/qwen3.8-27b`) and `LIVE_MAX_TOKENS` to cap reply length (default 400) on accounts with a low output limit. Set `YOUTUBE_API_KEY` to run the YouTube search test.
