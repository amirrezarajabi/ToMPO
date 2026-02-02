import argparse
import math
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agent import (
    game_effort_decision_1_prompt,
    game_effort_decision_2_prompt,
    game_graph_decision_1_prompt,
    system_prompt,
)
from chatgpt import get_chatgpt_response


@dataclass
class TrainConfig:

    num_agents: int = 4
    num_rounds: int = 8
    mode: str = "single"
    alpha: float = 1.0
    cost_c: float = 1.0
    delta: float = 0.5
    max_effort: float = 3.0
    global_reward_weight: float = 0.2
    seed: int = 42
    total_timesteps: int = 10_000
    num_steps: int = 128
    update_epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    device: str = "cpu"
    save_path: str = "trained_policy.pt"
    use_llm_opponents: bool = True
    opponent_model: str = "gpt-5.2"
    opponent_env_path: str = ".env"


class LLMOpponent:

    def __init__(
        self,
        model_name: str,
        env_path: str,
        num_agents: int,
        max_effort: float,
        mode: str,
    ) -> None:
        self.model_name = model_name
        self.env_path = env_path
        self.num_agents = num_agents
        self.max_effort = max_effort
        self.mode = mode

    def propose_links(
        self,
        agent_id: int,
        round_idx: int,
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
    ) -> np.ndarray:
        prompt = game_graph_decision_1_prompt(
            agent_id=agent_id,
            round=round_idx,
            G_history=G_history,
            effort_history=effort_history,
            payoff_history=payoff_history,
            num_agents=self.num_agents,
        )
        response = get_chatgpt_response(
            prompt=prompt, model=self.model_name, system_prompt=system_prompt, env_path=self.env_path
        )
        return self._parse_link_response(response, agent_id)

    def propose_effort_first(
        self,
        agent_id: int,
        round_idx: int,
        current_G: list[list[int]],
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
    ) -> float:
        prompt = game_effort_decision_1_prompt(
            agent_id=agent_id,
            round=round_idx,
            current_G=current_G,
            G_history=G_history,
            effort_history=effort_history,
            payoff_history=payoff_history,
            risky=False,
        )
        response = get_chatgpt_response(
            prompt=prompt, model=self.model_name, system_prompt=system_prompt, env_path=self.env_path
        )
        return self._parse_effort_response(response)

    def propose_effort_second(
        self,
        agent_id: int,
        round_idx: int,
        current_G: list[list[int]],
        prev_e1: float,
        G_history: list[list[list[int]]],
        effort_history: list[list[float]],
        payoff_history: list[list[float]],
        prev_e1_all: list[float],
    ) -> float:
        prompt = game_effort_decision_2_prompt(
            agent_id=agent_id,
            round=round_idx,
            current_G=current_G,
            prev_e1=prev_e1,
            G_history=G_history,
            effort_history=effort_history,
            payoff_history=payoff_history,
            prev_e1_all=prev_e1_all,
        )
        response = get_chatgpt_response(
            prompt=prompt, model=self.model_name, system_prompt=system_prompt, env_path=self.env_path
        )
        return self._parse_effort_response(response)

    def _parse_link_response(self, response: str, agent_id: int) -> np.ndarray:
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        candidate = lines[-1] if lines else ""
        if candidate.startswith("`") and candidate.endswith("`"):
            candidate = candidate[1:-1].strip()
        parts = candidate.split()
        if len(parts) != self.num_agents:
            raise ValueError("LLM link response has invalid length.")
        parsed = [int(value) for value in parts]
        if parsed[agent_id] != 0:
            parsed[agent_id] = 0
        if any(value not in (0, 1) for value in parsed):
            raise ValueError("LLM link response must be binary.")
        return np.array(parsed, dtype=np.int32)

    def _parse_effort_response(self, response: str) -> float:
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        candidate = lines[-1] if lines else ""
        if candidate.startswith("`") and candidate.endswith("`"):
            candidate = candidate[1:-1].strip()
        effort = float(candidate)
        return float(np.clip(effort, 0.0, self.max_effort))


class NetworkEffortEnv:

    def __init__(self, config: TrainConfig) -> None:
        if config.mode not in {"single", "multi"}:
            raise ValueError("mode must be 'single' or 'multi'.")

        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.round_idx = 0
        self.effort_dim = 2 if config.mode == "multi" else 1
        self.opponent_policy = (
            LLMOpponent(
                model_name=config.opponent_model,
                env_path=config.opponent_env_path,
                num_agents=config.num_agents,
                max_effort=config.max_effort,
                mode=config.mode,
            )
            if config.use_llm_opponents
            else None
        )

        self.last_graph = np.zeros((config.num_agents, config.num_agents), dtype=np.float32)
        self.last_efforts = np.zeros(config.num_agents, dtype=np.float32)
        self.last_payoffs = np.zeros(config.num_agents, dtype=np.float32)
        self.G_history: list[list[list[int]]] = []
        self.effort_history: list[list[float]] = []
        self.payoff_history: list[list[float]] = []

    def reset(self) -> np.ndarray:
        self.round_idx = 0
        self.last_graph.fill(0.0)
        self.last_efforts.fill(0.0)
        self.last_payoffs.fill(0.0)
        self.G_history.clear()
        self.effort_history.clear()
        self.payoff_history.clear()
        return self._build_observation()

    def step(
        self, link_action: np.ndarray, effort_action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, dict]:
        num_agents = self.config.num_agents
        if link_action.shape != (num_agents - 1,):
            raise ValueError("link_action must have shape (num_agents - 1,).")
        if effort_action.shape != (self.effort_dim,):
            raise ValueError("effort_action must match effort_dim for the mode.")

        proposals = self._build_link_proposals(link_action)
        current_graph = self._finalize_graph(proposals)
        effort1, effort2, combined_effort = self._build_efforts(effort_action, current_graph)
        payoffs = self._compute_payoffs(current_graph, effort1, effort2)

        individual_reward = float(payoffs[0])
        global_reward = float(np.mean(payoffs))
        reward = (1.0 - self.config.global_reward_weight) * individual_reward + (
            self.config.global_reward_weight * global_reward
        )

        self.last_graph = current_graph
        self.last_efforts = combined_effort
        self.last_payoffs = payoffs
        self._record_history(current_graph, combined_effort, payoffs)
        self.round_idx += 1

        done = self.round_idx >= self.config.num_rounds
        return self._build_observation(), reward, done, {
            "individual_reward": individual_reward,
            "global_reward": global_reward,
        }

    def _build_observation(self) -> np.ndarray:
        round_feature = np.array([self.round_idx / max(1, self.config.num_rounds)], dtype=np.float32)
        return np.concatenate(
            [
                self.last_graph.flatten(),
                self.last_efforts,
                self.last_payoffs,
                round_feature,
            ]
        )

    def _build_link_proposals(self, agent_link: np.ndarray) -> np.ndarray:
        num_agents = self.config.num_agents
        proposals = np.zeros((num_agents, num_agents), dtype=np.int32)

        agent_idx = 0
        for idx, target in enumerate(range(1, num_agents)):
            proposals[agent_idx, target] = int(agent_link[idx])

        for opp in range(1, num_agents):
            proposals[opp] = self._opponent_link_policy(opp)

        np.fill_diagonal(proposals, 0)
        return proposals

    def _finalize_graph(self, proposals: np.ndarray) -> np.ndarray:
        num_agents = self.config.num_agents
        graph = np.zeros((num_agents, num_agents), dtype=np.float32)
        for i in range(num_agents):
            for j in range(num_agents):
                if i != j and proposals[i, j] == 1 and proposals[j, i] == 1:
                    graph[i, j] = 1.0
        return graph

    def _build_efforts(
        self, agent_effort: np.ndarray, current_graph: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        num_agents = self.config.num_agents
        effort1 = np.zeros(num_agents, dtype=np.float32)
        effort2 = np.zeros(num_agents, dtype=np.float32)
        effort1[0] = float(agent_effort[0])
        if self.config.mode == "multi":
            effort2[0] = float(agent_effort[1])

        if self.config.use_llm_opponents:
            self._populate_llm_efforts(effort1, effort2, current_graph)
        else:
            for opp in range(1, num_agents):
                opp_effort = self._opponent_effort_policy(opp)
                effort1[opp] = float(opp_effort[0])
                if self.config.mode == "multi":
                    effort2[opp] = float(opp_effort[1])

        combined = effort1 + effort2
        return effort1, effort2, combined

    def _opponent_link_policy(self, opp_idx: int) -> np.ndarray:
        num_agents = self.config.num_agents
        if self.opponent_policy is not None:
            try:
                return self.opponent_policy.propose_links(
                    agent_id=opp_idx,
                    round_idx=self.round_idx,
                    G_history=self.G_history,
                    effort_history=self.effort_history,
                    payoff_history=self.payoff_history,
                )
            except (ValueError, RuntimeError):
                pass

        threshold = 1.0
        noise_prob = 0.1
        links = np.zeros(num_agents, dtype=np.int32)
        for j in range(num_agents):
            if j == opp_idx:
                continue
            prefer = self.last_efforts[j] >= threshold
            if self.rng.random() < noise_prob:
                prefer = not prefer
            links[j] = int(prefer)
        return links

    def _opponent_effort_policy(self, opp_idx: int) -> Tuple[float, float]:
        base = 1.0 + 0.2 * math.tanh(self.last_payoffs[opp_idx])
        noise = float(self.rng.normal(0.0, 0.2))
        effort1 = float(np.clip(base + noise, 0.0, self.config.max_effort))
        if self.config.mode == "single":
            return effort1, 0.0
        effort2 = float(np.clip(base * 0.7 + noise, 0.0, self.config.max_effort))
        return effort1, effort2

    def _compute_payoffs(
        self, graph: np.ndarray, effort1: np.ndarray, effort2: np.ndarray
    ) -> np.ndarray:
        num_agents = self.config.num_agents
        payoffs = np.zeros(num_agents, dtype=np.float32)
        for i in range(num_agents):
            if self.config.mode == "single":
                neighbor_sum = float(np.sum(graph[i] * effort1))
                payoffs[i] = self.config.alpha * neighbor_sum - self.config.cost_c * effort1[i]
            else:
                neighbor_sum = float(
                    np.sum(graph[i] * (effort1 + self.config.delta * effort2))
                )
                payoffs[i] = self.config.alpha * neighbor_sum - self.config.cost_c * (
                    effort1[i] + effort2[i]
                )
        return payoffs

    def _populate_llm_efforts(
        self, effort1: np.ndarray, effort2: np.ndarray, current_graph: np.ndarray
    ) -> None:
        if self.opponent_policy is None:
            raise RuntimeError("LLM opponent policy is not initialized.")

        if self.config.mode == "single":
            for opp in range(1, self.config.num_agents):
                try:
                    effort1[opp] = float(
                        self.opponent_policy.propose_effort_first(
                            agent_id=opp,
                            round_idx=self.round_idx,
                            current_G=current_graph.tolist(),
                            G_history=self.G_history,
                            effort_history=self.effort_history,
                            payoff_history=self.payoff_history,
                        )
                    )
                except (ValueError, RuntimeError):
                    effort1[opp] = float(self._opponent_effort_policy(opp)[0])
            return

        first_efforts = [float(effort1[0])]
        for opp in range(1, self.config.num_agents):
            try:
                first_efforts.append(
                    float(
                        self.opponent_policy.propose_effort_first(
                            agent_id=opp,
                            round_idx=self.round_idx,
                            current_G=current_graph.tolist(),
                            G_history=self.G_history,
                            effort_history=self.effort_history,
                            payoff_history=self.payoff_history,
                        )
                    )
                )
                effort1[opp] = first_efforts[-1]
            except (ValueError, RuntimeError):
                effort1[opp] = float(self._opponent_effort_policy(opp)[0])
                first_efforts.append(float(effort1[opp]))

        for opp in range(1, self.config.num_agents):
            try:
                effort2[opp] = float(
                    self.opponent_policy.propose_effort_second(
                        agent_id=opp,
                        round_idx=self.round_idx,
                        current_G=current_graph.tolist(),
                        prev_e1=effort1[opp],
                        G_history=self.G_history,
                        effort_history=self.effort_history,
                        payoff_history=self.payoff_history,
                        prev_e1_all=first_efforts,
                    )
                )
            except (ValueError, RuntimeError):
                effort2[opp] = float(self._opponent_effort_policy(opp)[1])

    def _record_history(
        self, current_graph: np.ndarray, effort: np.ndarray, payoffs: np.ndarray
    ) -> None:
        self.G_history.append(current_graph.astype(int).tolist())
        self.effort_history.append(effort.tolist())
        self.payoff_history.append(payoffs.tolist())


class ActorCritic(nn.Module):

    def __init__(
        self, obs_dim: int, num_agents: int, max_effort: float, effort_dim: int
    ) -> None:
        super().__init__()
        hidden = 128
        self.max_effort = max_effort
        self.link_dim = num_agents - 1
        self.effort_dim = effort_dim

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.link_head = nn.Linear(hidden, self.link_dim)
        self.effort_head = nn.Linear(hidden, self.effort_dim)
        self.value_head = nn.Linear(hidden, 1)
        self.effort_log_std = nn.Parameter(torch.zeros(self.effort_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(obs)
        link_logits = self.link_head(features)
        effort_mean = self.effort_head(features)
        value = self.value_head(features).squeeze(-1)
        return link_logits, effort_mean, value

    def sample_action(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        link_logits, effort_mean, value = self.forward(obs)
        link_dist = torch.distributions.Bernoulli(logits=link_logits)
        link_action = link_dist.sample()

        effort_std = torch.exp(self.effort_log_std)
        effort_dist = torch.distributions.Normal(effort_mean, effort_std)
        effort_raw = effort_dist.rsample()
        effort_action = self._squash_effort(effort_raw)

        log_prob = link_dist.log_prob(link_action).sum(-1) + self._effort_log_prob(
            effort_dist, effort_raw
        )
        entropy = link_dist.entropy().sum(-1) + effort_dist.entropy().sum(-1)
        return link_action, effort_raw, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, link_action: torch.Tensor, effort_raw: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        link_logits, effort_mean, value = self.forward(obs)
        link_dist = torch.distributions.Bernoulli(logits=link_logits)
        effort_std = torch.exp(self.effort_log_std)
        effort_dist = torch.distributions.Normal(effort_mean, effort_std)

        log_prob = link_dist.log_prob(link_action).sum(-1) + self._effort_log_prob(
            effort_dist, effort_raw
        )
        entropy = link_dist.entropy().sum(-1) + effort_dist.entropy().sum(-1)
        return log_prob, entropy, value

    def _squash_effort(self, effort_raw: torch.Tensor) -> torch.Tensor:
        return 0.5 * (torch.tanh(effort_raw) + 1.0) * self.max_effort

    def _effort_log_prob(
        self, dist: torch.distributions.Normal, effort_raw: torch.Tensor
    ) -> torch.Tensor:
        log_prob = dist.log_prob(effort_raw)
        correction = torch.log(1.0 - torch.tanh(effort_raw).pow(2) + 1e-6)
        return (log_prob - correction).sum(-1)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train PPO in network-effort game.")
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--num-rounds", type=int, default=8)
    parser.add_argument("--mode", type=str, default="single", choices=["single", "multi"])
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-path", type=str, default="trained_policy.pt")
    parser.add_argument("--disable-llm-opponents", action="store_true")
    parser.add_argument("--opponent-model", type=str, default="gpt-5.2")
    parser.add_argument("--opponent-env-path", type=str, default=".env")
    args = parser.parse_args()

    return TrainConfig(
        num_agents=args.num_agents,
        num_rounds=args.num_rounds,
        mode=args.mode,
        total_timesteps=args.total_timesteps,
        num_steps=args.num_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        seed=args.seed,
        device=args.device,
        save_path=args.save_path,
        use_llm_opponents=not args.disable_llm_opponents,
        opponent_model=args.opponent_model,
        opponent_env_path=args.opponent_env_path,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    config = parse_args()
    set_seed(config.seed)

    env = NetworkEffortEnv(config)
    obs = env.reset()
    obs_dim = obs.shape[0]

    device = torch.device(config.device)
    effort_dim = 2 if config.mode == "multi" else 1
    model = ActorCritic(obs_dim, config.num_agents, config.max_effort, effort_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    num_updates = config.total_timesteps // config.num_steps
    obs_buffer = torch.zeros((config.num_steps, obs_dim), device=device)
    link_buffer = torch.zeros((config.num_steps, config.num_agents - 1), device=device)
    effort_raw_buffer = torch.zeros((config.num_steps, effort_dim), device=device)
    logprob_buffer = torch.zeros(config.num_steps, device=device)
    value_buffer = torch.zeros(config.num_steps, device=device)
    reward_buffer = torch.zeros(config.num_steps, device=device)
    done_buffer = torch.zeros(config.num_steps, device=device)

    next_obs = torch.tensor(obs, dtype=torch.float32, device=device)
    next_done = torch.tensor(0.0, device=device)

    for update in range(1, num_updates + 1):
        for step in range(config.num_steps):
            obs_buffer[step] = next_obs
            done_buffer[step] = next_done

            with torch.no_grad():
                link_action, effort_raw, logprob, value = model.sample_action(next_obs)

            link_np = link_action.cpu().numpy()
            effort_np = model._squash_effort(effort_raw).cpu().numpy()
            env_obs, reward, done, _info = env.step(link_np, effort_np)

            link_buffer[step] = link_action
            effort_raw_buffer[step] = effort_raw
            logprob_buffer[step] = logprob
            value_buffer[step] = value
            reward_buffer[step] = torch.tensor(reward, device=device)

            next_obs = torch.tensor(env_obs, dtype=torch.float32, device=device)
            next_done = torch.tensor(float(done), device=device)

            if done:
                next_obs = torch.tensor(env.reset(), dtype=torch.float32, device=device)
                next_done = torch.tensor(0.0, device=device)

        with torch.no_grad():
            next_value = model.forward(next_obs)[-1]
            advantages = torch.zeros_like(reward_buffer)
            last_gae = 0.0
            for t in reversed(range(config.num_steps)):
                if t == config.num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - done_buffer[t + 1]
                    next_values = value_buffer[t + 1]
                delta = reward_buffer[t] + config.gamma * next_values * next_nonterminal - value_buffer[t]
                advantages[t] = last_gae = (
                    delta + config.gamma * config.gae_lambda * next_nonterminal * last_gae
                )
            returns = advantages + value_buffer

        batch_size = config.num_steps
        indices = np.arange(batch_size)
        for _epoch in range(config.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, config.minibatch_size):
                end = start + config.minibatch_size
                mb_idx = indices[start:end]

                mb_obs = obs_buffer[mb_idx]
                mb_link = link_buffer[mb_idx]
                mb_effort_raw = effort_raw_buffer[mb_idx]
                mb_logprob = logprob_buffer[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_returns = returns[mb_idx]
                mb_values = value_buffer[mb_idx]

                new_logprob, entropy, new_values = model.evaluate_actions(
                    mb_obs, mb_link, mb_effort_raw
                )
                log_ratio = new_logprob - mb_logprob
                ratio = log_ratio.exp()

                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                value_loss = 0.5 * (mb_returns - new_values).pow(2).mean()
                entropy_loss = entropy.mean()

                loss = pg_loss - config.ent_coef * entropy_loss + config.vf_coef * value_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()

        if update % 10 == 0:
            print(f"Update {update}/{num_updates} | loss={loss.item():.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        config.save_path,
    )
    print(f"Saved policy to {config.save_path}")


if __name__ == "__main__":
    main()
