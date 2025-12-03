# Create a complete, self-contained Q-learning test generator for FSMs
# It will (1) define a minimal FSM simulator, (2) run Q-learning to maximize transition coverage,
# and (3) export the resulting test cases to a JSON file.

import json
import random
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional

random.seed(42)


@dataclass
class FSM:
    """Deterministic FSM for test generation."""
    states: Set[str]
    initial: str
    # transitions[(state, action)] = next_state
    transitions: Dict[Tuple[str, str], str]
    # enabled_actions[state] = [a1, a2, ...]
    enabled_actions_map: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.enabled_actions_map:
            # Build enabled actions from transitions
            m: Dict[str, List[str]] = defaultdict(list)
            for (s, a), s2 in self.transitions.items():
                m[s].append(a)
            self.enabled_actions_map = dict(m)

    def reset(self) -> str:
        return self.initial

    def enabled_actions(self, state: str) -> List[str]:
        return self.enabled_actions_map.get(state, [])

    def step(self, state: str, action: str) -> str:
        key = (state, action)
        if key not in self.transitions:
            raise ValueError(f"Invalid transition: ({state}, {action})")
        return self.transitions[key]


@dataclass
class QLearningTester:
    fsm: FSM
    alpha: float = 0.5
    gamma: float = 0.95
    epsilon_start: float = 0.20
    epsilon_end: float = 0.02
    episodes: int = 2000
    max_steps_per_ep: int = 50
    stagnation_penalty: float = -0.05
    new_edge_reward: float = 1.0
    k_path_bonus: float = 0.5
    k: int = 0  # 0 disables k-path coverage reward
    reset_cost: float = -0.1  # cost per episode reset (models reset overhead)

    def __post_init__(self):
        self.Q: Dict[Tuple[str, str], float] = defaultdict(float)
        self.covered_edges: Set[Tuple[str, str]] = set()
        self.all_edges: Set[Tuple[str, str]] = set(self.fsm.transitions.keys())
        self.best_suite: List[List[str]] = []
        self.best_coverage: int = 0

    def epsilon(self, episode: int) -> float:
        # Linear decay
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * max(0, (self.episodes - episode) / self.episodes)

    def choose_action(self, state: str, eps: float) -> Optional[str]:
        actions = self.fsm.enabled_actions(state)
        if not actions:
            return None
        if random.random() < eps:
            return random.choice(actions)
        # Greedy
        q_vals = [self.Q[(state, a)] for a in actions]
        max_q = max(q_vals)
        # break ties randomly among actions with max Q
        best_actions = [a for a, q in zip(actions, q_vals) if q == max_q]
        return random.choice(best_actions)

    def run(self, coverage_target: float = 1.0, budget_episodes: Optional[int] = None) -> Dict:
        """Run Q-learning to maximize transition coverage.
        coverage_target in [0,1]; 1.0 means cover all transitions.
        """
        if budget_episodes is None:
            budget_episodes = self.episodes

        # For k-path reward tracking
        recent_actions = deque(maxlen=max(1, self.k))
        k_paths_seen: Set[Tuple[Tuple[str, str], ...]] = set()

        suite: List[List[str]] = []
        coverage_history: List[float] = []

        for ep in range(1, budget_episodes + 1):
            s = self.fsm.reset()
            eps = self.epsilon(ep)
            episode_seq: List[str] = []
            total_reward = self.reset_cost  # reset cost
            steps_without_gain = 0
            recent_actions.clear()

            for t in range(self.max_steps_per_ep):
                a = self.choose_action(s, eps)
                if a is None:
                    break  # dead-end
                s2 = self.fsm.step(s, a)

                # Reward shaping
                r = 0.0
                edge = (s, a)
                new_coverage = False
                if edge not in self.covered_edges:
                    self.covered_edges.add(edge)
                    new_coverage = True
                    r += self.new_edge_reward

                # k-path bonus (if enabled)
                if self.k > 0:
                    recent_actions.append(edge)
                    if len(recent_actions) == self.k:
                        k_tuple = tuple(recent_actions)
                        if k_tuple not in k_paths_seen:
                            k_paths_seen.add(k_tuple)
                            r += self.k_path_bonus

                # stagnation penalty if no gain for several steps
                if not new_coverage:
                    steps_without_gain += 1
                    if steps_without_gain >= 5:
                        r += self.stagnation_penalty
                else:
                    steps_without_gain = 0

                # Q-update
                actions_next = self.fsm.enabled_actions(s2)
                max_q_next = max((self.Q[(s2, a2)] for a2 in actions_next), default=0.0)
                self.Q[(s, a)] += self.alpha * (r + self.gamma * max_q_next - self.Q[(s, a)])

                # advance
                episode_seq.append(a)
                s = s2

                # stop early if fully covered
                if len(self.covered_edges) == len(self.all_edges):
                    break

            if episode_seq:
                suite.append(episode_seq)

            coverage = len(self.covered_edges) / max(1, len(self.all_edges))
            coverage_history.append(coverage)

            # Keep the best partial suite up to now (by coverage, then shorter length)
            if len(self.covered_edges) > self.best_coverage:
                self.best_coverage = len(self.covered_edges)
                self.best_suite = list(suite)  # shallow copy

            # Early stop if we hit the target
            if coverage >= coverage_target:
                break

        result = {
            "total_edges": len(self.all_edges),
            "covered_edges": len(self.covered_edges),
            "coverage_ratio": len(self.covered_edges) / max(1, len(self.all_edges)),
            "episodes_run": ep,
            "test_suite": suite,
            "best_partial_suite": self.best_suite,
            "coverage_history": coverage_history,
            "params": {
                "alpha": self.alpha, "gamma": self.gamma,
                "epsilon_start": self.epsilon_start, "epsilon_end": self.epsilon_end,
                "episodes": self.episodes, "max_steps_per_ep": self.max_steps_per_ep,
                "stagnation_penalty": self.stagnation_penalty,
                "new_edge_reward": self.new_edge_reward,
                "k": self.k, "k_path_bonus": self.k_path_bonus,
                "reset_cost": self.reset_cost,
            }
        }
        return result


def demo_small_fsm() -> FSM:
    """A small FSM example.
    States: S0 (initial), S1, S2, S3
    Actions: a,b,c,d,e,f
    """
    states = {"S0", "S1", "S2", "S3"}
    initial = "S0"
    transitions = {
        ("S0", "a"): "S1",
        ("S0", "b"): "S2",
        ("S1", "c"): "S2",
        ("S1", "d"): "S3",
        ("S2", "e"): "S3",
        ("S2", "a"): "S1",
        ("S3", "f"): "S0",  # allow cycles to practice sync-ish behavior
    }
    return FSM(states=states, initial=initial, transitions=transitions)


def run_demo():
    fsm = demo_small_fsm()
    tester = QLearningTester(
        fsm=fsm,
        episodes=1500,
        max_steps_per_ep=30,
        epsilon_start=0.25,
        epsilon_end=0.02,
        k=2,  # enable k-path reward for 2-edges sequences
        k_path_bonus=0.4,
    )
    result = tester.run(coverage_target=1.0)

    # Save as JSON test suite
    out_path = "generated_tests_fsm_qlearning.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Coverage:", f"{100*result['coverage_ratio']:.1f}%")
    print("Episodes run:", result["episodes_run"])
    print("Total transitions:", result["total_edges"])
    print("Covered transitions:", result["covered_edges"])
    print("Number of test cases:", len(result["test_suite"]))
    print("Saved:", out_path)

    # Print a few cases
    for i, tc in enumerate(result["test_suite"][:5], 1):
        print(f"TC{i}:", " ".join(tc))


if __name__ == "__main__":
    run_demo()