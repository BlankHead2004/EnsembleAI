import re

# Reasoning models on Groq (Qwen3, DeepSeek R1) put their chain of thought in
# the reply unless reasoning_format is set. It must not reach the next agent.
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)


def user_message(context, work):
    """The user turn sent to the model. Blank or non-text context falls back to the task."""
    text = context.strip() if isinstance(context, str) else ""
    if text:
        return text
    return f"Begin your task: {work}."


def strip_reasoning(text):
    """Remove <think>...</think> blocks. An unterminated block is dropped to the end."""
    if not isinstance(text, str) or "<think>" not in text.lower():
        return text
    return _THINK_BLOCK.sub("", text).strip()
