import requests
from bs4 import BeautifulSoup
from .tools import Tool, ToolResult

USER_AGENT = "EnsembleAI/1.4 (https://github.com/BlankHead2004/EnsembleAI)"
MAX_PAGE_CHARS = 12000


class WebScrapingTool(Tool):
    def __init__(self, url):
        self.url = url

    def use(self, agent, context=""):
        try:
            response = requests.get(
                self.url,
                timeout=10,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")

            title = soup.title.string.strip() if soup.title and soup.title.string else "No title found"
            meta = soup.find("meta", attrs={"name": "description"})
            meta_description = meta["content"] if meta and "content" in meta.attrs else "No description found"

            headings = {}
            for tag in ["h1", "h2", "h3"]:
                elements = soup.find_all(tag)
                if elements:
                    headings[tag] = [h.get_text(strip=True) for h in elements]

            paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]
            if not headings and not paragraphs:
                message = f"No readable text found at {self.url}. The page may need JavaScript to render."
                return ToolResult(message, error=message)

            result = f"URL: {self.url}\n"
            result += f"Title: {title}\n"
            result += f"Meta Description: {meta_description}\n"
            result += "Headings:\n"
            for level, texts in headings.items():
                result += f"  {level.upper()}: {', '.join(texts)}\n"
            result += "Paragraphs:\n"
            result += "\n".join(paragraphs)
            if len(result) > MAX_PAGE_CHARS:
                result = result[:MAX_PAGE_CHARS] + "\n...[truncated]"
            return result

        except requests.exceptions.RequestException as exc:
            message = f"Error during the request: {exc}"
            return ToolResult(message, error=message)
        except Exception as exc:
            message = f"An unexpected error occurred: {exc}"
            return ToolResult(message, error=message)
