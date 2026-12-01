__all__ = ["LLMModel"]


def __getattr__(name):
    if name == "LLMModel":
        from .llm_model import LLMModel
        return LLMModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
