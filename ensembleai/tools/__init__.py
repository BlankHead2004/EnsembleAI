__all__ = [
    "YouTubeTranscriptTool",
    "ImageAnalysisTool",
    "WebScrapingTool",
    "RAGTool",
    "Tool",
    "WikipediaTool",
]


def __getattr__(name):
    if name == "YouTubeTranscriptTool":
        from .youtube_tool import YouTubeTranscriptTool
        return YouTubeTranscriptTool
    if name == "ImageAnalysisTool":
        from .image_analysis_tool import ImageAnalysisTool
        return ImageAnalysisTool
    if name == "WebScrapingTool":
        from .webscraper_tool import WebScrapingTool
        return WebScrapingTool
    if name == "RAGTool":
        from .rag_tool import RAGTool
        return RAGTool
    if name == "Tool":
        from .tools import Tool
        return Tool
    if name == "WikipediaTool":
        from .wikipedia_tool import WikipediaTool
        return WikipediaTool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
