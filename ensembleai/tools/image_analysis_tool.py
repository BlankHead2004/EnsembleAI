from .tools import Tool, ToolResult

MAX_CONTEXT_CHARS = 4000


class ImageAnalysisTool(Tool):
    def __init__(self, text, url):
        self.text = text
        self.url = url

    def use(self, agent, context=""):
        parts = [
            f"You are {agent.name}, a {agent.role}. Your task is to {agent.work}.",
            self.text,
        ]
        if context and str(context).strip():
            extra = str(context).strip()
            if len(extra) > MAX_CONTEXT_CHARS:
                extra = extra[:MAX_CONTEXT_CHARS] + "\n...[truncated]"
            parts.append(f"Context from earlier agents:\n{extra}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "\n\n".join(parts)},
                    {"type": "image_url", "image_url": {"url": self.url}},
                ],
            }
        ]
        # Honour the model's own output cap when it has one (see LLMModel.max_tokens).
        max_tokens = getattr(agent.model_instance, "max_tokens", None) or 1024
        try:
            result = agent.model_instance.complete(
                messages,
                agent.llm,
                temperature=1,
                max_tokens=max_tokens,
                top_p=1,
                stream=False,
                stop=None,
            )
        except Exception as exc:
            message = f"Image analysis failed: {exc}"
            return ToolResult(message, error=message)
        if not result:
            message = "Image analysis returned no description."
            return ToolResult(message, error=message)
        return result
