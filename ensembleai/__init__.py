__version__ = "1.4.0"

__all__ = [
    "Agent",
    "Environment",
    "LLMModel",
    "YouTubeTranscriptTool",
    "WikipediaTool",
    "ImageAnalysisTool",
    "WebScrapingTool",
    "RAGTool",
]


def __getattr__(name):
    if name == "Agent":
        from .agents.agents import Agent
        return Agent
    if name == "Environment":
        from .environments.environment import Environment
        return Environment
    if name == "LLMModel":
        from .models.llm_model import LLMModel
        return LLMModel
    if name == "YouTubeTranscriptTool":
        from .tools.youtube_tool import YouTubeTranscriptTool
        return YouTubeTranscriptTool
    if name == "WikipediaTool":
        from .tools.wikipedia_tool import WikipediaTool
        return WikipediaTool
    if name == "ImageAnalysisTool":
        from .tools.image_analysis_tool import ImageAnalysisTool
        return ImageAnalysisTool
    if name == "WebScrapingTool":
        from .tools.webscraper_tool import WebScrapingTool
        return WebScrapingTool
    if name == "RAGTool":
        from .tools.rag_tool import RAGTool
        return RAGTool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
