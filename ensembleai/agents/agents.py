import inspect

from ensembleai.tools.tools import ToolResult


class Agent:
    def __init__(self, name, model_instance, role, work):
        self.name = name
        self.model_instance = model_instance
        self.llm = model_instance.name
        self.role = role
        self.work = work
        self.messages = []
        self.interaction_history = []
        self.outputs = []
        self.next_agents = []
        self.tools = {}
        self.tool_errors = []
        self.model_error = None

    def add_tool(self, tool_name, tool_instance):
        if tool_name in self.tools:
            raise ValueError(f"Tool '{tool_name}' is already attached to {self.name}")
        self.tools[tool_name] = tool_instance

    def give_to(self, *agents):
        for agent in agents:
            if agent is None or not hasattr(agent, "name") or not hasattr(agent, "next_agents"):
                raise ValueError("give_to expects an agent")
            if agent not in self.next_agents:
                self.next_agents.append(agent)

    def use_tool(self, tool_name, context=""):
        if tool_name not in self.tools:
            raise ValueError(f"Tool {tool_name} is not available.")
        return self._call_tool(self.tools[tool_name], context)

    def _call_tool(self, tool, context):
        use = tool.use
        try:
            signature = inspect.signature(use)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            accepts_context = "context" in signature.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in signature.parameters.values()
            )
            if accepts_context:
                return use(self, context=context)
        return use(self)

    def _unwrap(self, tool_name, result):
        if isinstance(result, ToolResult):
            if result.error:
                self.tool_errors.append({"tool": tool_name, "error": result.error})
            return result.text
        return "" if result is None else str(result)

    def start(self, context=""):
        print(f"{self.name} ({self.role}) is starting its task.")
        self.tool_errors = []
        self.model_error = None

        tool_results = {}
        blocks = []
        for tool_name, tool in self.tools.items():
            try:
                result = self._unwrap(tool_name, self._call_tool(tool, context))
            except Exception as exc:
                result = f"Tool '{tool_name}' failed: {exc}"
                self.tool_errors.append({"tool": tool_name, "error": result})
            tool_results[tool_name] = result
            blocks.append(f"[{tool_name}]\n{result}")

        sections = []
        if context and str(context).strip():
            sections.append(str(context).strip())
        if blocks:
            sections.append("Tool results:\n" + "\n\n".join(blocks))
        combined = "\n\n".join(sections)

        try:
            response = self.model_instance.generate(
                self.name, self.llm, self.work, self.role, combined
            )
            response = "" if response is None else str(response)
        except Exception as exc:
            self.model_error = str(exc)
            response = f"Agent '{self.name}' failed: {exc}"

        user_content = combined if combined.strip() else f"Begin your task: {self.work}."
        self.messages.append({"role": "user", "content": user_content})
        self.messages.append({"role": "assistant", "content": response})
        self.interaction_history.append({
            "context": context,
            "tools": tool_results,
            "output": response,
        })
        self.outputs.append(response)
        print(f"{self.name} ({self.role}) output: {response}")
        return response
