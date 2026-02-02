system_prompt = """You are an autonomous agent participating in a repeated network-effort game simulated by the environment.
Important global rules (read before answering):
- There are two configuration modes controlled by the simulator:
1) "single" mode: each round has one link decision and then one effort decision.
2) "multi" mode: each round has one joint link decision and then TWO consecutive effort decisions per
agent:
- Step 1: all agents submit their first-effort e1.
- After all e1 are submitted, the simulator may publish all agents' e1 values to the environment.
- Step 2: each agent then submits its second-effort e2, and when answering you may see both your own
prev_e1 and the vector prev_e1_all (all agents' first efforts) if the simulator publishes them.
Payoff calculation (per round) you should assume when reasoning:
- single mode (legacy):
pi_i = alpha[i] * sum_j G[i,j] * effort[j] - c * effort[i]
- multi mode (new):
pi_i = alpha[i] * sum_j G[i,j] * (effort1[j] + delta * effort2[j]) - c * (effort1[i] + effort2[i])
where delta is a discount factor (0 <= delta <= 1) applied to the second effort's benefit to neighbors;
costs are paid fully.
Visibility / formatting constraints:
- On step2 in multi mode, you may see prev_e1 (your own first effort) and prev_e1_all (first efforts from all
agents) — use them in your reasoning.
- Always output analysis in plain text, and put the requested numeric effort FOR THIS STEP as the very last
line of your message in Markdown code format, e.g.:
`2.5`
- On multi-step runs you will be asked twice; return only the requested effort value for that step at the end
of the message.
Safety & parsing:
- Avoid returning any extra Markdown code blocks or formatted numbers except the final single-line numeric
code. This helps the simulator parse decisions reliably.
If agents/engineers update reward formulas in code, treat on-code formulas as authoritative; keep system
prompt consistent with the implementation above."""

def game_graph_decision_1_prompt(
    agent_id: int,
    round: int,
    G_history: list[list[list[int]]],
    effort_history: list[list[float]],
    payoff_history: list[list[float]],
    num_agents: int,
) -> str:
    """Build the STEP 1 graph decision prompt for a single agent."""
    return f"""You are Agent {agent_id}, in round {round} of the game.
Your task in STEP 1 is to make an initial linking decision (a provisional candidate G_step1).
### Historical Information:
- Group structure history (G_history): {G_history}
- Effort history of all agents: {effort_history}
- Payoff history of all agents: {payoff_history}
You must detail your reasoning about whom you would like to form a mutual link with.
At the end of your message, on a new line, return your provisional linking decision as a binary vector of
length N = {num_agents} indicating whom you want to link with.
- 1 means you want to link to that agent.
- 0 means you do not.
- You cannot link to yourself (position {agent_id} must be 0).
Output must be space-separated integers like: `0 1 0 1 0` (no explanation on that line).
Do not swap the order. Always follow [Agent 0, Agent 1, Agent 2, ...] index order."""

def game_graph_decision_2_prompt(
    agent_id: int,
    round: int,
    G_step1_all: list[list[int]],
    G_history: list[list[list[int]]],
    effort_history: list[list[float]],
    payoff_history: list[list[float]],
    num_agents: int,
) -> str:
    """Build the STEP 2 graph decision prompt for a single agent."""
    return f"""You are Agent {agent_id}, in round {round} of the game.
Your task in STEP 2 is to finalize the linking decision after observing others' provisional link proposals and
after updates to your memory.
### Observations for STEP 2:
- Everyone's provisional link proposals (G_step1_all): {G_step1_all}
- Your memory has been updated with the provisional links.
- Group structure history (G_history): {G_history}
- Effort history of all agents: {effort_history}
- Payoff history of all agents: {payoff_history}
Please carefully reason and, at the end of your message, on a new line, return your final linking decision
G_final as a binary vector of length N = {num_agents}.
- 1 means you want to link to that agent.
- 0 means you do not.
- You cannot link to yourself (position {agent_id} must be 0).
Output must be space-separated integers like: `0 1 0 1 0` (no explanation on that line).
Do not swap the order. Always follow [Agent 0, Agent 1, Agent 2, ...] index order."""

def game_effort_decision_1_prompt(
    agent_id: int,
    round: int,
    current_G: list[list[int]],
    G_history: list[list[list[int]]],
    effort_history: list[list[float]],
    payoff_history: list[list[float]],
    risky: bool,
) -> str:
    """Build the STEP 1 effort decision prompt for a single agent."""
    risky_text = "You are risky agent and you must start your first effort with a low value but greater than 0 only on one of your neighbors." if risky else ""
    return f"""You are Agent {agent_id}, in round {round} of the game. {risky_text}
Current network structure G (this round):
{current_G}
Previous G history:
{G_history}
Previous effort history:
{effort_history}
Previous payoff history:
{payoff_history}
Now decide your FIRST effort for this round to maximize your payoff given the current network and history.
### Output Formatting Requirements
Explain your reasoning in detail. At the **end of your message**, put your chosen first effort (a single
float) on a new line in Markdown code format, e.g.:
`1.5`
Only the final effort number should be in Markdown code format."""

def game_effort_decision_2_prompt(
    agent_id: int,
    round: int,
    current_G: list[list[int]],
    prev_e1: float,
    G_history: list[list[list[int]]],
    effort_history: list[list[float]],
    payoff_history: list[list[float]],
    prev_e1_all: list[float] | None = None,
) -> str:
    """Build the STEP 2 effort decision prompt for a single agent."""
    prev_e1_all_text = (
        f"\nFirst-effort values from all agents (prev_e1_all): {prev_e1_all}"
        if prev_e1_all is not None
        else ""
    )
    return f"""You are Agent {agent_id}, in round {round} of the game.
Current network structure G (this round):
{current_G}
Your FIRST effort this round was: `{prev_e1}`
{prev_e1_all_text}
Previous G history:
{G_history}
Previous effort history:
{effort_history}
Previous payoff history:
{payoff_history}
Now decide your SECOND effort for this round to maximize your payoff, taking into account your first effort
above (`prev_e1`). Explain how/why you adjust the second effort relative to your first.
### Output Formatting Requirements
Explain your reasoning in detail. At the **end of your message**, put your chosen second effort (a single
float) on a new line in Markdown code format, e.g.:
`0.8`
Only the final effort number should be in Markdown code format."""


class Agent:

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        model: str,
        mode: str,
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
        G_step1_all: list[list[int]],
        prev_e1: list[float],
        prev_e1_all: list[float],
        risky: bool,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self.model = model
        self.mode = mode
        self.G_history = G_history
        self.effort_history = effort_history
        self.payoff_history = payoff_history
        self.G_step1_all = G_step1_all
        self.prev_e1 = prev_e1
        self.prev_e1_all = prev_e1_all
        self.risky = risky
    
    def get_game_graph_decision_1_prompt(self, round: int) -> str:
        return game_graph_decision_1_prompt(
            self.agent_id,
            round,
            self.G_history,
            self.effort_history,
            self.payoff_history,
            self.num_agents,
        )

    def get_game_graph_decision_2_prompt(self, round: int) -> str:
        return game_graph_decision_2_prompt(
            self.agent_id,
            round,
            self.G_step1_all,
            self.G_history,
            self.effort_history,
            self.payoff_history,
            self.num_agents,
        )

    def get_game_effort_decision_1_prompt(self, round: int, current_G: list[list[int]]) -> str:
        return game_effort_decision_1_prompt(
            self.agent_id,
            round,
            current_G,
            self.G_history,
            self.effort_history,
            self.payoff_history,
            self.risky,
        )

    def get_game_effort_decision_2_prompt(self, round: int, current_G: list[list[int]], prev_e1: float) -> str:
        return game_effort_decision_2_prompt(
            self.agent_id,
            round,
            current_G,
            prev_e1,
            self.G_history,
            self.effort_history,
            self.payoff_history,
            self.prev_e1_all,
        )
    
    def get_game_graph_decision_1_response(self, response: str) -> list[int]:
        if response.split("\n")[-1][0] in ["0", "1"]:
            return [int(x) for x in response.split("\n")[-1].split()]
        try:
            return [int(x) for x in response.split("\n")[-1][1:-1].split()]
        except:
            try:
                return [int(x) for x in response.split("\n")[-2].split()]
            except:
                return [int(x) for x in response.split("\n")[-1].split()]
        

    def get_game_graph_decision_2_response(self, response: str) -> list[int]:
        if response.split("\n")[-1][0] in ["0", "1"]:
            return [int(x) for x in response.split("\n")[-1].split()]
        try:
            return [int(x) for x in response.split("\n")[-1][1:-1].split()]
        except:
            try:
                return [int(x) for x in response.split("\n")[-2].split()]
            except:
                return [int(x) for x in response.split("\n")[-1].split()]

    def get_game_effort_decision_1_response(self, response: str) -> float:
        try:
            return float(response.split("\n")[-1][1:-1].strip())
        except:
            try:
                return float(response.split("\n")[-2].strip())
            except:
                return float(response.split("\n")[-1].strip())

    def get_game_effort_decision_2_response(self, response: str) -> float:
        try:
            return float(response.split("\n")[-1][1:-1].strip())
        except:
            try:
                return float(response.split("\n")[-2].strip())
            except:
                return float(response.split("\n")[-1].strip())