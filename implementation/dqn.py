"""DQN (Mnih et al., 2015); --double for Double DQN (van Hasselt et al., 2016); --munchausen for Munchausen DQN (Vieillard et al., 2020).

python dqn.py --seed 0 --steps 4000000 [--double | --munchausen 0.003] [--n-step 3] [--raw-inputs]
"""

import argparse

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from common import N_ACTIONS, N_OBS, BossFightEnv, RunLog, average, greedy, mlp, set_seed

GAMMA = 0.997  # as boss_env.GAMMA
LEVEL = 3  # fight difficulty, 1-3 (game.LEVELS)
LR = 1e-4
BUFFER_SIZE = 200_000
BATCH_SIZE = 128
LEARNING_STARTS = 10_000  # random actions only, to fill the buffer
TRAIN_EVERY = 4  # one gradient step every 4 env steps
TARGET_EVERY = 10_000  # copy Q into the target network; with 2,000 the Q-values blew up early (HYPERPARAMETERS.md)
EPSILON_START = 1.0
EPSILON_END = 0.01  # with 5 % random moves even the expert wins only a third of its fights
EPSILON_FRACTION = 0.2  # epsilon reaches EPSILON_END after this fraction of training
N_STEP = 1  # real rewards in a target before the network's own guess; 3 as in Rainbow stops the Q blow-up (report sec. 30)
MUNCHAUSEN_TAU = 0.0  # 0 = off. The paper's 0.03 is for Atari rewards of 1; one hit is worth 0.04 here, so 10 times less (report sec. 33)
MUNCHAUSEN_ALPHA = 0.9  # as in the paper
MAX_GRAD_NORM = 10
RAW_INPUTS = False  # True = observations not standardized, which DQN learns better from (report sec. 35)
EVAL_EVERY = 100_000
Q_CHECK_FIGHTS = 5  # greedy fights per evaluation for the predicted-Q vs real-return check

# extra CSV columns (means since the last evaluation)
DIAGNOSTICS = ["td_loss", "q_mean", "q_max", "target_mean", "grad_norm", "q_pred", "real_return", "top_action_share"]


class ReplayBuffer:
    """Fixed-size circular buffer of (obs, action, reward, next_obs, discount) in numpy arrays.

    reward sums N_STEP discounted rewards (fewer at the end of a fight), next_obs is the state after them, and
    discount multiplies the value of next_obs: GAMMA^steps, or 0 when the fight is over."""

    def __init__(self, size):
        self.obs = np.zeros((size, N_OBS), dtype=np.float32)
        self.next_obs = np.zeros((size, N_OBS), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.discounts = np.zeros(size, dtype=np.float32)
        self.size = size
        self.index = 0  # where the next transition goes (the oldest one is overwritten when full)
        self.count = 0  # how many transitions are stored
        self.waiting = []  # the last (obs, action, reward), until N_STEP rewards are known

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        self.waiting.append((obs, action, reward))
        while self.waiting and (len(self.waiting) == N_STEP or terminated or truncated):
            n_step_reward = sum(GAMMA**k * r for k, (_, _, r) in enumerate(self.waiting))
            discount = 0.0 if terminated else GAMMA ** len(self.waiting)
            self.store(*self.waiting.pop(0)[:2], n_step_reward, next_obs, discount)

    def store(self, obs, action, reward, next_obs, discount):
        i = self.index
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.discounts[i] = discount
        self.index = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.count, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.discounts[idx]),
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
    """One gradient step of Q(s, a) towards r + discount * Q_target(s', a') (Double DQN: a' chosen by the online net).

    Munchausen DQN: the policy is softmax(Q_target / tau); the max becomes its soft value, and the reward gets
    alpha * tau * log pi(a|s) (between -1 and 0), which widens the gap between the best action and the others."""
    obs, actions, rewards, next_obs, discounts = batch
    with torch.no_grad():
        if MUNCHAUSEN_TAU:
            next_value = MUNCHAUSEN_TAU * torch.logsumexp(q_target(next_obs) / MUNCHAUSEN_TAU, dim=1)
            log_pi = torch.log_softmax(q_target(obs) / MUNCHAUSEN_TAU, dim=1).gather(1, actions.unsqueeze(1)).squeeze(1)
            # with n-step rewards only the first action gets the bonus
            rewards = rewards + MUNCHAUSEN_ALPHA * (MUNCHAUSEN_TAU * log_pi).clamp(-1, 0)
        elif double:
            best_next = q(next_obs).argmax(dim=1, keepdim=True)  # the online net picks the action ...
            next_value = q_target(next_obs).gather(1, best_next).squeeze(1)  # ... the target net scores it
        else:
            next_value = q_target(next_obs).max(dim=1).values
        target = rewards + discounts * next_value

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
    env = BossFightEnv(level=LEVEL)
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
    name = f"munchausen{MUNCHAUSEN_TAU}_dqn_v1" if MUNCHAUSEN_TAU else "double_dqn_v1" if double else "dqn_v1"
    if N_STEP != 1:
        name += f"_{N_STEP}step"
    if BUFFER_SIZE != 200_000:
        name += f"_buffer{BUFFER_SIZE}"
    if RAW_INPUTS:
        name += "_raw"
    run = RunLog(name if GAMMA == 0.997 else f"{name}_gamma{GAMMA}", seed, total_steps, DIAGNOSTICS, GAMMA, LEVEL)
    policy = greedy(q)
    env = BossFightEnv(level=LEVEL)
    obs, _ = env.reset(seed=seed)
    episodes = 0
    stats = []

    for step in tqdm(range(1, total_steps + 1), desc=f"{run.name} seed {seed}", mininterval=2):
        if step < LEARNING_STARTS:
            action = np.random.randint(N_ACTIONS)
        else:
            action = epsilon_greedy(policy, obs, epsilon_at(step, total_steps))
        next_obs, reward, terminated, truncated, _ = env.step(action)

        buffer.add(obs, action, reward, next_obs, terminated, truncated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
            episodes += 1

        if step >= LEARNING_STARTS and step % TRAIN_EVERY == 0:
            batch = buffer.sample(BATCH_SIZE)
            if not RAW_INPUTS:
                q.update_statistics(batch[0])  # the target network gets them with its next copy
            stats.append(dqn_update(q, q_target, optimizer, batch, double))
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
    parser.add_argument("--n-step", type=int, default=N_STEP)  # results go to <algo>_v1_<n>step/ when not 1
    parser.add_argument("--buffer", type=int, default=BUFFER_SIZE)  # results go to <algo>_v1_buffer<size>/ when not 200,000
    parser.add_argument("--munchausen", type=float, default=MUNCHAUSEN_TAU)  # results go to munchausen<tau>_dqn_v1/
    parser.add_argument("--gamma", type=float, default=GAMMA)  # results go to <algo>_v1_gamma<value>/ when not 0.997
    parser.add_argument("--level", type=int, default=LEVEL, choices=[1, 2, 3])  # results go to <algo>_level<n>/ when not 3
    parser.add_argument("--raw-inputs", action="store_true")  # results go to <algo>_v1_raw/
    args = parser.parse_args()
    if args.double and args.munchausen:
        parser.error("--munchausen has no max over actions, so --double does not apply")
    GAMMA = args.gamma
    LEVEL = args.level
    N_STEP = args.n_step
    BUFFER_SIZE = args.buffer
    MUNCHAUSEN_TAU = args.munchausen
    RAW_INPUTS = args.raw_inputs
    train(args.seed, args.steps, args.double)
