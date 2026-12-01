import wikipediaapi
from .tools import Tool, ToolResult
from .wiki_text import format_wikipedia_page

# Wikimedia asks that clients identify themselves; a vague user agent risks
# being rate limited or blocked.
USER_AGENT = "EnsembleAI/1.4 (https://github.com/BlankHead2004/EnsembleAI)"


class WikipediaTool(Tool):
    def __init__(self, topic, language="en", max_chars=1000):
        self.wiki = wikipediaapi.Wikipedia(user_agent=USER_AGENT, language=language)
        self.topic = topic
        self.language = language
        self.max_chars = max_chars

    def use(self, agent, context=""):
        try:
            page = self.wiki.page(self.topic)
            exists = page.exists()
            title = page.title if exists else ""
            summary = page.summary if exists else ""
        except Exception as exc:
            message = f"Wikipedia request failed: {exc}"
            return ToolResult(message, error=message)
        text, error = format_wikipedia_page(
            self.topic, exists, title, summary, self.max_chars
        )
        if error:
            return ToolResult(text, error=error)
        return text
