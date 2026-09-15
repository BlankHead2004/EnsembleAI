
import os
import time

from groq import Groq, APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

# Errors that are worth trying again; anything else (bad model id, bad key,
# malformed request) will not improve on a retry and is raised immediately.
RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)


class LLMModel:
    def __init__(self, name, api_key=None, max_retries=3):
        self.name = name
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No Groq API key given. Pass api_key=... or set the GROQ_API_KEY "
                "environment variable."
            )
        self.max_retries = max_retries
        self.client = Groq(api_key=self.api_key)

    def complete(self, messages, llm=None, **kwargs):
        """Send messages to Groq and return the reply text.

        Retries with exponential backoff on rate limits and transient network
        errors. Always returns a string, never a message object.
        """
        model = llm or self.name
        delay = 1.0

        for attempt in range(self.max_retries):
            try:
                completion = self.client.chat.completions.create(
                    messages=messages,
                    model=model,
                    **kwargs
                )
                return completion.choices[0].message.content or ""
            except RETRYABLE:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2

    def generate(self, name, llm, work, role, context=""):
        messages = [
            {
                "role": "system",
                "content": f"You are {name}, a {role}. Your task is to {work}."
            },
            {
                "role": "user",
                "content": context if context.strip() else f"Begin your task: {work}."
            },
        ]
        return self.complete(messages, llm)
