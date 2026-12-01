class FakeModel:
    def __init__(self):
        self.name = "fake-model"
        self.calls = []

    def generate(self, name, llm, work, role, context=""):
        self.calls.append({
            "name": name,
            "llm": llm,
            "work": work,
            "role": role,
            "context": context,
        })
        return f"{name} answer {len(self.calls)}"


class RecordingTool:
    def __init__(self, label):
        self.label = label
        self.seen = []

    def use(self, agent, context=""):
        self.seen.append(context)
        return f"{self.label} result"


class LegacyTool:
    def use(self, agent):
        return "legacy result"


class BrokenTool:
    def use(self, agent, context=""):
        raise RuntimeError("boom")
