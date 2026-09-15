
from .tools import Tool

class ImageAnalysisTool(Tool):
    def __init__(self, text, url):
        self.text = text
        self.url = url

    def use(self, agent):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.text},
                    {"type": "image_url", "image_url": {"url": self.url}}
                ]
            }
        ]
        return agent.model_instance.complete(
            messages,
            agent.llm,
            temperature=1,
            max_tokens=1024,
            top_p=1,
            stream=False,
            stop=None,
        )
