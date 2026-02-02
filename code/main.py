import os

from agent import Agent, system_prompt
from chatgpt import get_chatgpt_response
from game import Game


def main() -> None:
    num_agents = 4
    model = os.getenv("MODEL", "gpt-5.2")
    game = Game(num_agents=num_agents, num_rounds=4, mode="single")

    def _get_models_for_agents(num_agents: int, default_model: str) -> list[str]:
        models_env = os.getenv("MODELS", "").strip()
        if not models_env:
            return [default_model] * num_agents

        models = [entry.strip() for entry in models_env.split(",") if entry.strip()]
        if len(models) != num_agents:
            raise ValueError(
                "MODELS must contain exactly one model name per agent (comma-separated)."
            )
        return models

    models = _get_models_for_agents(num_agents, model)

    agents = [
        Agent(
            agent_id=i,
            num_agents=num_agents,
            model=models[i],
            mode=game.mode,
            G_history=game.G_history,
            effort_history=game.effort_history,
            payoff_history=game.payoff_history,
            G_step1_all=[],
            prev_e1=[],
            prev_e1_all=[],
            risky=True if i % 2 == 0 else False,
        )
        for i in range(num_agents)
    ]

    def _call_llm(prompt: str, model_name: str) -> str:
        return get_chatgpt_response(
            prompt=prompt, model=model_name, system_prompt=system_prompt
        )

    def _validate_graph_response(response: list[int]) -> list[int]:
        if len(response) != num_agents:
            print(len(response), num_agents)
            raise ValueError("Linking response length does not match num_agents.")
        if any(x not in (0, 1) for x in response):
            raise ValueError("Linking response must be binary (0/1).")
        return response

    def graph_step1_policy(
        round_idx: int,
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
    ) -> list[list[int]]:
        proposals: list[list[int]] = []
        for agent in agents:
            prompt = agent.get_game_graph_decision_1_prompt(round_idx)
            raw = _call_llm(prompt, agent.model)
            proposal = _validate_graph_response(agent.get_game_graph_decision_1_response(raw))
            proposals.append(proposal)
        return proposals

    def graph_step2_policy(
        round_idx: int,
        G_step1_all: list[list[int]],
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
    ) -> list[list[int]]:
        finals: list[list[int]] = []
        for agent in agents:
            agent.G_step1_all = G_step1_all
            prompt = agent.get_game_graph_decision_2_prompt(round_idx)
            raw = _call_llm(prompt, agent.model)
            final_decision = _validate_graph_response(
                agent.get_game_graph_decision_2_response(raw)
            )
            finals.append(final_decision)

        final_G = [[0 for _ in range(num_agents)] for _ in range(num_agents)]
        for i in range(num_agents):
            for j in range(num_agents):
                if i != j and finals[i][j] == 1 and finals[j][i] == 1:
                    final_G[i][j] = 1
        return final_G

    def effort1_policy(
        round_idx: int,
        current_G: list[list[int]],
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
        prev_e1_all: list[float] | None,
    ) -> list[float]:
        efforts: list[float] = []
        for agent in agents:
            prompt = agent.get_game_effort_decision_1_prompt(round_idx, current_G)
            raw = _call_llm(prompt, agent.model)
            efforts.append(agent.get_game_effort_decision_1_response(raw))
        return efforts

    def effort2_policy(
        round_idx: int,
        current_G: list[list[int]],
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
        prev_e1_all: list[float] | None,
    ) -> list[float]:
        if prev_e1_all is None:
            raise ValueError("prev_e1_all is required for second-effort decisions.")

        efforts: list[float] = []
        for agent, prev_e1 in zip(agents, prev_e1_all):
            agent.prev_e1_all = prev_e1_all
            prompt = agent.get_game_effort_decision_2_prompt(round_idx, current_G, prev_e1)
            raw = _call_llm(prompt, agent.model)
            efforts.append(agent.get_game_effort_decision_2_response(raw))
        return efforts

    game.run(
        graph_step1_policy=graph_step1_policy,
        graph_step2_policy=graph_step2_policy,
        effort1_policy=effort1_policy,
        effort2_policy=effort2_policy if game.mode == "multi" else None,
    )


if __name__ == "__main__":
    main()