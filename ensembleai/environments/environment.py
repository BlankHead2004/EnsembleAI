_END = object()


class Environment:
    def __init__(self, agents, num_rounds=1):
        if not agents:
            raise ValueError("Environment requires at least one agent")
        if not isinstance(num_rounds, int) or isinstance(num_rounds, bool) or num_rounds < 1:
            raise ValueError("num_rounds must be an integer of at least 1")
        self.agents = list(agents)
        self.execution_order = []
        self.num_rounds = num_rounds

    def validate_pipeline(self):
        """Topologically sort the give_to graph.

        Agents reached through give_to are included even when they were left
        out of the constructor list. A cycle, a non-agent, or two different
        agents sharing a name raises ValueError.
        """
        self.execution_order = []
        visited = set()
        names = {}

        def check(agent):
            if not all(hasattr(agent, attr) for attr in ("name", "next_agents", "start")):
                raise ValueError(f"Environment expects agents, got {agent!r}")
            owner = names.setdefault(agent.name, agent)
            if owner is not agent:
                raise ValueError(f"Duplicate agent name '{agent.name}'")

        # Iterative depth-first walk so long pipelines do not hit the recursion limit.
        for root in self.agents:
            check(root)
            if root in visited:
                continue
            path = [root]
            on_path = {root}
            pending = [iter(root.next_agents)]
            while pending:
                next_agent = next(pending[-1], _END)
                if next_agent is _END:
                    pending.pop()
                    done = path.pop()
                    on_path.discard(done)
                    visited.add(done)
                    self.execution_order.append(done)
                    continue
                check(next_agent)
                if next_agent in on_path:
                    start = path.index(next_agent)
                    cycle = " -> ".join(item.name for item in path[start:] + [next_agent])
                    raise ValueError(f"Cycle detected in agent pipeline: {cycle}")
                if next_agent in visited:
                    continue
                path.append(next_agent)
                on_path.add(next_agent)
                pending.append(iter(next_agent.next_agents))

        self.execution_order.reverse()
        for agent in self.execution_order:
            print(agent.name)
        return list(self.execution_order)

    def _predecessors(self, agent):
        return [
            candidate
            for candidate in self.execution_order
            if agent in candidate.next_agents
        ]

    def start(self):
        """Run every agent once per round, in dependency order.

        Each agent receives the current-round output of the agents that link
        to it, plus its own output from the previous round. Returns a dict
        with the resolved order and each round's outputs.
        """
        order = self.validate_pipeline()
        previous = {agent: "" for agent in order}
        rounds = []
        errors = []

        for round_num in range(1, self.num_rounds + 1):
            print(f"--- Starting Round {round_num} ---")
            current = {}
            records = []
            for agent in order:
                sections = []
                if previous[agent]:
                    sections.append(f"Your previous output:\n{previous[agent]}")
                incoming = []
                for predecessor in self._predecessors(agent):
                    incoming.append(
                        f"From {predecessor.name} ({predecessor.role}):\n"
                        f"{current[predecessor]}"
                    )
                if incoming:
                    sections.append("\n\n".join(incoming))
                context = "\n\n".join(sections)

                output = agent.start(context)
                current[agent] = output
                record = {
                    "name": agent.name,
                    "role": agent.role,
                    "output": output,
                }
                if agent.model_error:
                    record["error"] = agent.model_error
                    errors.append({
                        "round": round_num,
                        "agent": agent.name,
                        "error": agent.model_error,
                    })
                if agent.tool_errors:
                    record["tool_errors"] = list(agent.tool_errors)
                    for item in agent.tool_errors:
                        errors.append({
                            "round": round_num,
                            "agent": agent.name,
                            "tool": item["tool"],
                            "error": item["error"],
                        })
                records.append(record)
            previous = current
            rounds.append({"round": round_num, "agents": records})
            print(f"--- End of Round {round_num} ---\n")

        return {
            "ok": not errors,
            "errors": errors,
            "order": [agent.name for agent in order],
            "rounds": rounds,
        }
