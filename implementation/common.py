"""Shared code: env import, evaluation, run logging (CSV, checkpoints, test JSON), network, seeding."""

import copy
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

# the game and the env live one folder up
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import boss_env  # noqa: E402
import game as g  # noqa: E402
from boss_env import ACTIONS, GAMMA, OBS_NAMES, BossFightEnv  # noqa: E402

N_OBS = len(OBS_NAMES)
N_ACTIONS = len(ACTIONS)  # 19
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
CHECKPOINTS = os.path.join(HERE, "checkpoints")

EVAL_EPISODES = 100  # with 20, picking the best checkpoint was mostly luck (report sec. 28)
EVAL_SEED = 100_000  # eval fights: seeds 100000-100099
TEST_EPISODES = 100
TEST_SEED = 200_000  # test fights: never used for training or checkpoint selection


def greedy(net):
    """The policy of a trained network: the action with the highest output (Q-value for DQN, logit for PPO/A2C)."""

    def policy(obs):
        with torch.no_grad():
            return int(net(torch.from_numpy(obs)).argmax())

    return policy


def sampled(net, seed=0):
    """The stochastic policy of an actor network: an action drawn from softmax(logits), with its own generator."""
    generator = torch.Generator().manual_seed(seed)

    def policy(obs):
        with torch.no_grad():
            probs = torch.softmax(net(torch.from_numpy(obs)), -1)
        return int(torch.multinomial(probs, 1, generator=generator))

    return policy


def evaluate(policy, episodes=EVAL_EPISODES, first_seed=EVAL_SEED, level=g.FULL_FIGHT):
    """Play fights first_seed .. first_seed + episodes - 1. Returns win rate, mean return, mean boss HP left."""
    env = BossFightEnv(level=level)
    wins = 0
    returns = []
    boss_hp = []
    for episode in range(episodes):
        obs, info = env.reset(seed=first_seed + episode)
        done = False
        total = 0.0
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            total += reward
            done = terminated or truncated
        wins += info["result"] == "victory"
        returns.append(total)
        boss_hp.append(info["boss_hp"])
    return wins / episodes, float(np.mean(returns)), float(np.mean(boss_hp))


class RunLog:
    """One training run: evaluate() every EVAL_EVERY steps (CSV row, best and quarter checkpoints), finish() at the end (test JSON)."""

    COLUMNS = ["env_steps", "win_rate", "mean_return", "boss_hp_left", "train_episodes", "seconds"]

    def __init__(self, algo, seed, total_steps, extra_columns=(), gamma=GAMMA, level=g.FULL_FIGHT):
        self.name = algo if level == g.FULL_FIGHT else f"{algo}_level{level}"  # one results folder per level
        self.level = level
        self.seed = seed
        self.gamma = gamma
        self.extra_columns = list(extra_columns)
        self.quarter = total_steps // 4
        self.next_checkpoint = self.quarter
        self.best_score = (-1.0, -np.inf)  # best (win rate, mean return) so far
        self.start = time.perf_counter()

        os.makedirs(os.path.join(RESULTS, self.name), exist_ok=True)
        self.csv_path = os.path.join(RESULTS, self.name, f"seed{seed}.csv")
        for path in (self.csv_path, os.path.join(CHECKPOINTS, f"{self.name}_seed{seed}_best.pt")):
            if os.path.exists(path):
                raise SystemExit(f"{path} already exists: move the old run (results and checkpoints) first")
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(self.COLUMNS + self.extra_columns)

    def evaluate(self, net, step, episodes, extra=None, critic=None):
        win_rate, mean_return, boss_hp = evaluate(greedy(net), level=self.level)
        seconds = round(time.perf_counter() - self.start, 1)
        extra = extra or {}
        diagnostics = [round(extra.get(name, float("nan")), 5) for name in self.extra_columns]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([step, win_rate, mean_return, boss_hp, episodes, seconds] + diagnostics)
        tqdm.write(f"step {step:>9,}  win {win_rate:5.0%}  return {mean_return:+.2f}  boss hp left {boss_hp:5.1f}")

        if (win_rate, mean_return) > self.best_score:
            self.best_score = (win_rate, mean_return)
            save_checkpoint(net, self.name, self.seed, "best")
            if critic is not None:
                save_checkpoint(critic, self.name + "_critic", self.seed, "best")
        if step >= self.next_checkpoint:
            save_checkpoint(net, self.name, self.seed, step)
            if critic is not None:
                save_checkpoint(critic, self.name + "_critic", self.seed, step)
            self.next_checkpoint = (step // self.quarter + 1) * self.quarter

    def finish(self, net, settings, time_penalty, critic=None, stochastic=False):
        """Test the best and the final network on 100 fights never used before, then write the run's json.

        stochastic: also test the sampled policy (actor-critic methods; their greedy argmax is the main number).
        """
        save_checkpoint(net, self.name, self.seed, "final")
        if critic is not None:
            save_checkpoint(critic, self.name + "_critic", self.seed, "final")
        best_net = copy.deepcopy(net)
        best_net.load_state_dict(torch.load(os.path.join(CHECKPOINTS, f"{self.name}_seed{self.seed}_best.pt")))
        test = {}
        for label, tested in [("best", best_net), ("final", net)]:
            policies = [(label, greedy(tested))] + ([(label + "_sampled", sampled(tested))] if stochastic else [])
            for name, policy in policies:
                win_rate, mean_return, boss_hp = evaluate(policy, TEST_EPISODES, TEST_SEED, self.level)
                test[name] = {"win_rate": win_rate, "mean_return": mean_return, "boss_hp_left": boss_hp}

        summary = {
            "algo": self.name,
            "seed": self.seed,
            "env_version": BossFightEnv.version,
            "level": self.level,
            "gamma": self.gamma,
            "time_penalty": time_penalty,
            "game_py_sha256": sha256(g.__file__),
            "boss_env_py_sha256": sha256(boss_env.__file__),
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "gymnasium": boss_env.gym.__version__,
            },
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "settings": settings,
            "test": test,
        }
        path = os.path.join(RESULTS, self.name, f"seed{self.seed}.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"test on {TEST_EPISODES} unseen fights: best {test['best']['win_rate']:.0%}, "
            f"final {test['final']['win_rate']:.0%} -> {path}"
        )


def sha256(path):
    """First 12 hex digits of a file's sha256: changes whenever the file changes."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def average(stats):
    """Mean of each value over a list of dicts (one dict per gradient update). Empty list -> {}."""
    if not stats:
        return {}
    return {name: float(np.mean([s[name] for s in stats])) for name in stats[0]}


class NormalizedMLP(nn.Sequential):
    """Standardizes its input with the mean and variance of the observations seen in training, then runs the layers.
    The statistics are saved in the checkpoint; a checkpoint without them (before report sec. 28) gets raw inputs."""

    def __init__(self, n_in, *layers):
        super().__init__(*layers)
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("var", torch.ones(n_in))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        # std at least 0.01: an input that was constant so far must not explode when it first changes
        return super().forward(((x - self.mean) / self.var.clamp(min=1e-4).sqrt()).clamp(-10, 10))

    @torch.no_grad()
    def update_statistics(self, obs):
        """Merge a batch of observations (n, n_in) into the running mean and variance (Chan et al.)."""
        n = len(obs)
        total = self.count + n
        delta = obs.mean(0) - self.mean
        var = (self.var * self.count + obs.var(0, unbiased=False) * n + delta**2 * self.count * n / total) / total
        self.mean += delta * n / total
        self.var.copy_(var)
        self.count.copy_(total)

    def load_state_dict(self, state, *args, **kwargs):
        raw = {"mean": torch.zeros_like(self.mean), "var": torch.ones_like(self.var), "count": self.count * 0}
        return super().load_state_dict({**raw, **state}, *args, **kwargs)


def mlp(n_in, n_out, hidden=256, activation=nn.ReLU):
    return NormalizedMLP(
        n_in,
        nn.Linear(n_in, hidden),
        activation(),
        nn.Linear(hidden, hidden),
        activation(),
        nn.Linear(hidden, n_out),
    )


def actor_critic_init(actor, critic):
    """Orthogonal init of the actor-critic methods (Stable-Baselines3 / CleanRL): hidden layers gain sqrt(2),
    policy output 0.01 (the first policy is near uniform), value output 1; biases 0."""
    for net, last_gain in ((actor, 0.01), (critic, 1.0)):
        layers = [m for m in net if isinstance(m, nn.Linear)]
        for i, layer in enumerate(layers):
            nn.init.orthogonal_(layer.weight, last_gain if i == len(layers) - 1 else math.sqrt(2))
            nn.init.zeros_(layer.bias)


def save_checkpoint(net, algo, seed, steps):
    os.makedirs(CHECKPOINTS, exist_ok=True)
    path = os.path.join(CHECKPOINTS, f"{algo}_seed{seed}_{steps}.pt")
    torch.save(net.state_dict(), path)
    return path


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # small networks: one thread per run
