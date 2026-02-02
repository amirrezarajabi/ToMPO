from typing import Callable

Graph = list[list[int]]
Effort = list[float]
GraphStep1Policy = Callable[[int, list[Graph], list[Effort], list[Effort]], list[list[int]]]
GraphStep2Policy = Callable[[int, list[list[int]], list[Graph], list[Effort], list[Effort]], Graph]
EffortPolicy = Callable[
    [int, Graph, list[Graph], list[Effort], list[Effort], list[float] | None], Effort
]


class Game:

    def __init__(
        self,
        num_agents: int,
        num_rounds: int,
        mode: str,
        alpha: list[float] | None = None,
        c: float = 1.0,
        delta: float = 0.5,
    ) -> None:
        if mode not in {"single", "multi"}:
            raise ValueError("mode must be 'single' or 'multi'.")
        if delta < 0 or delta > 1:
            raise ValueError("delta must be within [0, 1].")

        self.num_agents = num_agents
        self.num_rounds = num_rounds
        self.mode = mode
        self.alpha = alpha or [1.0] * num_agents
        self.c = c
        self.delta = delta

        self.G_history: list[Graph] = []
        self.effort_history: list[Effort] = []
        self.payoff_history: list[Effort] = []
        self.G_step1_all_history: list[list[list[int]]] = []
        self.prev_e1_history: list[Effort] = []
        self.prev_e1_all_history: list[Effort] = []

    def run(
        self,
        graph_step1_policy: GraphStep1Policy,
        graph_step2_policy: GraphStep2Policy,
        effort1_policy: EffortPolicy,
        effort2_policy: EffortPolicy | None = None,
    ) -> None:
        for round_idx in range(self.num_rounds):
            self.run_round(
                round_idx,
                graph_step1_policy,
                graph_step2_policy,
                effort1_policy,
                effort2_policy,
            )

    def run_round(
        self,
        round_idx: int,
        graph_step1_policy: GraphStep1Policy,
        graph_step2_policy: GraphStep2Policy,
        effort1_policy: EffortPolicy,
        effort2_policy: EffortPolicy | None = None,
    ) -> None:
        if self.mode == "single":
            self._run_round_single(
                round_idx,
                graph_step1_policy,
                graph_step2_policy,
                effort1_policy,
            )
        else:
            if effort2_policy is None:
                raise ValueError("effort2_policy is required in multi mode.")
            self._run_round_multi(
                round_idx,
                graph_step1_policy,
                graph_step2_policy,
                effort1_policy,
                effort2_policy,
            )

    def _run_round_single(
        self,
        round_idx: int,
        graph_step1_policy: GraphStep1Policy,
        graph_step2_policy: GraphStep2Policy,
        effort1_policy: EffortPolicy,
    ) -> None:
        G_step1_all = graph_step1_policy(
            round_idx, self.G_history, self.effort_history, self.payoff_history
        )
        current_G = graph_step2_policy(
            round_idx, G_step1_all, self.G_history, self.effort_history, self.payoff_history
        )
        effort = effort1_policy(
            round_idx, current_G, self.G_history, self.effort_history, self.payoff_history, None
        )
        payoff = self._compute_payoffs_single(current_G, effort)

        self._record_round(current_G, effort, payoff, G_step1_all, [], [])

    def _run_round_multi(
        self,
        round_idx: int,
        graph_step1_policy: GraphStep1Policy,
        graph_step2_policy: GraphStep2Policy,
        effort1_policy: EffortPolicy,
        effort2_policy: EffortPolicy,
    ) -> None:
        G_step1_all = graph_step1_policy(
            round_idx, self.G_history, self.effort_history, self.payoff_history
        )
        current_G = graph_step2_policy(
            round_idx, G_step1_all, self.G_history, self.effort_history, self.payoff_history
        )
        effort1 = effort1_policy(
            round_idx, current_G, self.G_history, self.effort_history, self.payoff_history, None
        )
        effort2 = effort2_policy(
            round_idx,
            current_G,
            self.G_history,
            self.effort_history,
            self.payoff_history,
            effort1,
        )
        payoff = self._compute_payoffs_multi(current_G, effort1, effort2)
        combined_effort = [e1 + e2 for e1, e2 in zip(effort1, effort2)]

        self._record_round(current_G, combined_effort, payoff, G_step1_all, effort1, effort1)

    def _compute_payoffs_single(self, current_G: Graph, effort: Effort) -> Effort:
        self._validate_dimensions(current_G, effort)
        payoffs = []
        for i in range(self.num_agents):
            neighbor_sum = sum(
                current_G[i][j] * effort[j] for j in range(self.num_agents)
            )
            payoffs.append(self.alpha[i] * neighbor_sum - self.c * effort[i])
        return payoffs

    def _compute_payoffs_multi(
        self, current_G: Graph, effort1: Effort, effort2: Effort
    ) -> Effort:
        self._validate_dimensions(current_G, effort1)
        self._validate_dimensions(current_G, effort2)
        payoffs = []
        for i in range(self.num_agents):
            neighbor_sum = sum(
                current_G[i][j] * (effort1[j] + self.delta * effort2[j])
                for j in range(self.num_agents)
            )
            payoffs.append(
                self.alpha[i] * neighbor_sum - self.c * (effort1[i] + effort2[i])
            )
        return payoffs

    def _validate_dimensions(self, current_G: Graph, effort: Effort) -> None:
        if len(current_G) != self.num_agents:
            raise ValueError("current_G must be a square matrix with num_agents rows.")
        if any(len(row) != self.num_agents for row in current_G):
            raise ValueError("current_G must be a square matrix with num_agents columns.")
        if len(effort) != self.num_agents:
            raise ValueError("effort length must equal num_agents.")

    def _record_round(
        self,
        current_G: Graph,
        effort: Effort,
        payoff: Effort,
        G_step1_all: list[list[int]],
        prev_e1: Effort,
        prev_e1_all: Effort,
    ) -> None:
        self.G_history.append([row[:] for row in current_G])
        self.effort_history.append(effort[:])
        self.payoff_history.append(payoff[:])
        self.G_step1_all_history.append([row[:] for row in G_step1_all])
        self.prev_e1_history.append(prev_e1[:])
        self.prev_e1_all_history.append(prev_e1_all[:])