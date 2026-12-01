
import math
import os
import re
import time

from groq import Groq, APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from .prompt import strip_reasoning, user_message
from .retry import run_with_retry

# Errors that are worth trying again; anything else (bad model id, bad key,
# malformed request) will not improve on a retry and is raised immediately.
RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)

# Longest single wait we accept. A per-minute token budget refills within a
# minute; anything longer (for example a daily quota) fails the call instead
# of holding a request open for many minutes.
MAX_RETRY_WAIT = 60.0

_DURATION_TEXT = re.compile(r"(?:\d+(?:\.\d+)?(?:ms|m|s))+")
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|m|s)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0}


def parse_duration(text):
    """Turn Groq's reset strings ('134ms', '53.88s', '8m38.4s') into seconds."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not _DURATION_TEXT.fullmatch(text):
        return None
    return sum(float(number) * _UNIT_SECONDS[unit] for number, unit in _DURATION_PART.findall(text))


def retry_wait(exc, default):
    """Seconds to wait before retrying a rate-limited request.

    Groq reports when the limit resets in the Retry-After and
    x-ratelimit-reset-tokens headers. Wait for the longest of those and the
    default backoff, capped at MAX_RETRY_WAIT.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return default
    waits = [default]
    try:
        waits.append(float(headers.get("retry-after")))
    except (TypeError, ValueError):
        pass
    reset = parse_duration(headers.get("x-ratelimit-reset-tokens"))
    if reset is not None:
        waits.append(reset)
    waits = [wait for wait in waits if math.isfinite(wait) and wait >= 0]
    return min(max(waits), MAX_RETRY_WAIT)


def output_budget_exceeded(exc):
    """True for Groq's 429 meaning the reserved output tokens exceed the account's
    per-minute output limit. Waiting cannot fix that; the request must ask for fewer tokens."""
    return isinstance(exc, RateLimitError) and "exceed the enforced limit" in str(exc)


class LLMModel:
    def __init__(self, name, api_key=None, max_retries=3, max_tokens=None):
        self.name = name
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No Groq API key given. Pass api_key=... or set the GROQ_API_KEY "
                "environment variable."
            )
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 1:
            raise ValueError("max_retries must be an integer of at least 1")
        if max_tokens is not None and (
            not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be an integer of at least 1")
        self.max_retries = max_retries
        # Caps the reply length. Accounts with a small per-minute output limit
        # need this: without it Groq reserves more output than the limit allows.
        self.max_tokens = max_tokens
        # run_with_retry owns retrying; the SDK's own retries would multiply max_retries.
        self.client = Groq(api_key=self.api_key, max_retries=0)

    def complete(self, messages, llm=None, **kwargs):
        """Send messages to Groq and return the reply text.

        Retries with exponential backoff on rate limits and transient network
        errors. Always returns a string, never a message object.
        """
        model = llm or self.name
        if self.max_tokens is not None:
            kwargs.setdefault("max_tokens", self.max_tokens)

        def call():
            try:
                completion = self.client.chat.completions.create(
                    messages=messages,
                    model=model,
                    **kwargs
                )
            except RateLimitError as exc:
                if output_budget_exceeded(exc):
                    raise RuntimeError(
                        f"Groq rejected the request because its reserved output exceeds this "
                        f"account's per-minute output limit for {model}. Set \"max_tokens\" "
                        f"in the model settings (for example 512), or use a higher tier. "
                        f"Groq said: {exc}"
                    ) from exc
                raise
            choices = getattr(completion, "choices", None) or []
            if not choices or choices[0].message is None:
                raise RuntimeError("The model returned no choices.")
            return strip_reasoning(choices[0].message.content or "")

        return run_with_retry(
            call,
            self.max_retries,
            lambda exc: isinstance(exc, RETRYABLE) and not output_budget_exceeded(exc),
            time.sleep,
            delay_for=retry_wait,
        )

    def generate(self, name, llm, work, role, context=""):
        messages = [
            {
                "role": "system",
                "content": f"You are {name}, a {role}. Your task is to {work}."
            },
            {
                "role": "user",
                "content": user_message(context, work)
            },
        ]
        return self.complete(messages, llm)
