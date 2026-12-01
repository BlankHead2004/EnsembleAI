class ToolResult:
    """Text a tool produced, plus an error when the tool did not succeed.

    `error` is None for a normal result. A missing page, a failed request, or
    an unreadable file sets `error` so the run can report it instead of
    treating the message as a successful source.
    """

    def __init__(self, text, error=None):
        self.text = "" if text is None else str(text)
        self.error = None if error is None or error == "" else str(error)


class Tool:
    def use(self, agent, context=""):
        raise NotImplementedError("Each tool must implement the 'use' method.")
