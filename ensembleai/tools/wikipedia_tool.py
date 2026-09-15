
import wikipediaapi
from .tools import Tool

# Wikimedia asks that clients identify themselves; a vague user agent risks
# being rate limited or blocked.
USER_AGENT = "EnsembleAI/1.3 (https://github.com/BlankHead2004/EnsembleAI)"


class WikipediaTool(Tool):
    def __init__(self, topic, language="en", max_chars=1000):
        self.wiki = wikipediaapi.Wikipedia(user_agent=USER_AGENT, language=language)
        self.topic = topic
        self.language = language
        self.max_chars = max_chars

    def use(self, agent):
        page = self.wiki.page(self.topic)

        if page.exists():
            print(f"Title: {page.title}")
            summary = f"Summary: {page.summary[:self.max_chars]}"
            summary_end = "...." if len(page.summary) > self.max_chars else ""
            summary = summary + summary_end
            return summary
        else:
            return f"The page '{self.topic}' does not exist."
