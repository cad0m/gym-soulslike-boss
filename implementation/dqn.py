"""DQN (Mnih et al., 2015); --double for Double DQN (van Hasselt et al., 2016).

python dqn.py --seed 0 --steps 4000000 [--double]
"""

import argparse

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from common import N_ACTIONS, N_OBS, BossFightEnv, RunLog, average, greedy, mlp, set_seed

GAMMA = 0.997  # must match the env's shaping discount (boss_env.GAMMA)
LR = 2.5e-4
BUFFER_SIZE = 200_000
BATCH_SIZE = 128
LEARNING_STARTS = 10_000  # random actions only, to fill the buffer
TRAIN_EVERY = 4  # one gradient step every 4 env steps
TARGET_EVERY = 2_000  # copy Q into the target network
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_FRACTION = 0.2  # epsilon reaches EPSILON_END after this fraction of training
MAX_GRAD_NORM = 10
EVAL_EVERY = 25_000
Q_CHECK_FIGHTS = 5  # greedy fights per evaluation for the predicted-Q vs real-return check

# extra CSV columns (means since the last evaluation)
DIAGNOSTICS = ["td_loss", "q_mean", "q_max", "target_mean", "grad_norm", "q_pred", "real_return", "top_action_share"]


class ReplayBuffer:
    """Fixed-size circular buffer of (obs, action, reward, next_obs, terminated) in numpy arrays."""

    def __init__(self, size):
        self.obs = np.zeros((size, N_OBS), dtype=np.float32)
        self.next_obs = np.zeros((size, N_OBS), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.terminated = np.zeros(size, dtype=np.float32)
        self.size = size
        self.index = 0  # where the next transition goes (the oldest one is overwritten when full)
        self.count = 0  # how many transitions are stored

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = terminated
        self.index = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.count, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminated[idx]),
        )


def epsilon_at(step, total_steps):
    """Linear decay from EPSILON_START to EPSILON_END over the first EPSILON_FRACTION of training."""
    decay_steps = EPSILON_FRACTION * total_steps
    return max(EPSILON_END, EPSILON_START - (EPSILON_START - EPSILON_END) * step / decay_steps)


def epsilon_greedy(policy, obs, epsilon):
    """Random action with probability epsilon, else the greedy action."""
    if np.random.rand() < epsilon:
        return np.random.randint(N_ACTIONS)
    return policy(obs)


def dqn_update(q, q_target, optimizer, batch, double):
    """One gradient step of Q(s, a) towards r + gamma * Q_target(s', a') (Double DQN: a' chosen by the online net)."""
    obs, actions, rewards, next_obs, terminated = batch
    with torch.no_grad():
        if double:
            best_next = q(next_obs).argmax(dim=1, keepdim=True)  # the online net picks the action ...
            next_value = q_target(next_obs).gather(1, best_next).squeeze(1)  # ... the target net scores it
        else:
            next_value = q_target(next_obs).max(dim=1).values
        target = rewards + GAMMA * (1 - terminated) * next_value

    q_value = q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)  # Q(s, a) of the action taken
    loss = nn.functional.smooth_l1_loss(q_value, target)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(q.parameters(), MAX_GRAD_NORM)  # norm before clipping
    optimizer.step()
    return {
        "td_loss": loss.item(),
        "q_mean": q_value.mean().item(),
        "q_max": q_value.max().item(),
        "target_mean": target.mean().item(),
        "grad_norm": grad_norm.item(),
    }


def q_vs_return(q):
    """Mean predicted Q vs real discounted return, on Q_CHECK_FIGHTS greedy fights."""
    policy = greedy(q)
    env = BossFightEnv(gamma=GAMMA)
    predicted, real, actions = [], [], np.zeros(N_ACTIONS)
    for fight in range(Q_CHECK_FIGHTS):
        obs, _ = env.reset(seed=300_000 + fight)
        rewards = []
        done = False
        while not done:
            with torch.no_grad():
                predicted.append(float(q(torch.from_numpy(obs)).max()))
            action = policy(obs)
            actions[action] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated or truncated
        discounted = 0.0
        for reward in reversed(rewards):
            discounted = reward + GAMMA * discounted
            real.append(discounted)
    return {
        "q_pred": float(np.mean(predicted)),
        "real_return": float(np.mean(real)),
        "top_action_share": float(actions.max() / actions.sum()),
    }


def train(seed, total_steps, double):
    set_seed(seed)
    q = mlp(N_OBS, N_ACTIONS)  # Q(s, .): one value per action
    q_target = mlp(N_OBS, N_ACTIONS)
    q_target.load_state_dict(q.state_dict())
    optimizer = torch.optim.Adam(q.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE)
    name = "double_dqn_v1" if double else "dqn_v1"
    run = RunLog(name if GAMMA == 0.997 else f"{name}_gamma{GAMMA}", seed, total_steps, DIAGNOSTICS, GAMMA)
    policy = greedy(q)
    env = BossFightEnv(gamma=GAMMA)
    obs, _ = env.reset(seed=seed)
    episodes = 0
    stats = []

    for step in tqdm(range(1, total_steps + 1), desc=f"{run.name} seed {seed}", mininterval=2):
        if step < LEARNING_STARTS:
            action = np.random.randint(N_ACTIONS)
        else:
            action = epsilon_greedy(policy, obs, epsilon_at(step, total_steps))
        next_obs, reward, terminated, truncated, _ = env.step(action)

        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
            episodes += 1

        if step >= LEARNING_STARTS and step % TRAIN_EVERY == 0:
            stats.append(dqn_update(q, q_target, optimizer, buffer.sample(BATCH_SIZE), double))
        if step % TARGET_EVERY == 0:
            q_target.load_state_dict(q.state_dict())
        if step % EVAL_EVERY == 0 or step == total_steps:
            run.evaluate(q, step, episodes, average(stats) | q_vs_return(q))
            stats = []

    settings = {name: value for name, value in globals().items() if name.isupper()}
    settings["total_steps"] = total_steps
    run.finish(q, settings, env.time_penalty)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--gamma", type=float, default=GAMMA)  # results go to <algo>_v1_gamma<value>/ when not 0.997
    args = parser.parse_args()
    GAMMA = args.gamma
    train(args.seed, args.steps, args.double)
