"""A2C (Mnih et al., 2016).

python a2c.py --seed 0 --steps 4000000 [--gamma 0.99] [--entropy-coef 0.01] [--normalize-adv] [--n-steps 20] [--n-envs 2]
"""

import argparse

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from common import N_ACTIONS, N_OBS, BossFightEnv, RunLog, actor_critic_init, average, mlp, set_seed

N_ENVS = 8  # fights played side by side
N_STEPS = 5  # steps per fight in one rollout
GAMMA = 0.997  # as boss_env.GAMMA
LEVEL = 3  # fight difficulty, 1-3 (game.LEVELS)
GAE_LAMBDA = 1.0
LR = 7e-4  # at the start; linear decay to 0 at the end of the run, as in the A3C paper
RMSPROP_ALPHA = 0.99  # RMSprop as in the A2C paper and the Stable-Baselines3 default
RMSPROP_EPS = 1e-5
# round-6 defaults; rounds 7-8 used --entropy-coef 0.01 --normalize-adv
ENTROPY_COEF = 0.0
NORMALIZE_ADVANTAGES = False
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5
EVAL_EVERY = 100_000

# extra CSV columns (means since the last evaluation)
DIAGNOSTICS = ["policy_loss", "value_loss", "entropy", "grad_norm", "adv_abs_mean"]


class Rollout:
    """Storage of one rollout; every array has shape (N_STEPS, N_ENVS, ...)."""

    def __init__(self):
        self.obs = np.zeros((N_STEPS, N_ENVS, N_OBS), dtype=np.float32)
        self.actions = np.zeros((N_STEPS, N_ENVS), dtype=np.int64)
        self.rewards = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        self.dones = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        self.values = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)  # V(s) from the critic


def make_envs(seed):
    """N_ENVS fights, each with its own seed. Returns the envs and their first observations."""
    envs = []
    obs = np.zeros((N_ENVS, N_OBS), dtype=np.float32)
    for i in range(N_ENVS):
        env = BossFightEnv(level=LEVEL)
        obs[i], _ = env.reset(seed=seed * 1000 + i)
        envs.append(env)
    return envs, obs


def collect_rollout(envs, obs, actor, critic, rollout):
    """Play N_STEPS steps in every fight. Returns the next observations and the number of finished fights."""
    finished = 0
    for t in range(N_STEPS):
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs)
            actions = torch.distributions.Categorical(logits=actor(obs_tensor)).sample()
            rollout.values[t] = critic(obs_tensor).squeeze(1).numpy()
        rollout.obs[t] = obs
        rollout.actions[t] = actions.numpy()

        for i in range(N_ENVS):
            next_obs, reward, terminated, truncated, _ = envs[i].step(int(actions[i]))
            if truncated:  # time limit, not a real end: bootstrap from the critic
                with torch.no_grad():
                    reward += GAMMA * float(critic(torch.from_numpy(next_obs)))
            rollout.rewards[t, i] = reward
            rollout.dones[t, i] = terminated or truncated
            if terminated or truncated:
                next_obs, _ = envs[i].reset()
                finished += 1
            obs[i] = next_obs
    return obs, finished


def compute_gae(rollout, critic, next_obs):
    """Generalized Advantage Estimation. Returns the advantages and the critic targets."""
    with torch.no_grad():
        next_value = critic(torch.from_numpy(next_obs)).squeeze(1).numpy()  # V of the state after the rollout
    advantages = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
    last_advantage = np.zeros(N_ENVS, dtype=np.float32)
    for t in reversed(range(N_STEPS)):
        if t < N_STEPS - 1:
            next_value = rollout.values[t + 1]
        not_done = 1.0 - rollout.dones[t]
        delta = rollout.rewards[t] + GAMMA * next_value * not_done - rollout.values[t]
        last_advantage = delta + GAMMA * GAE_LAMBDA * not_done * last_advantage
        advantages[t] = last_advantage
    returns = advantages + rollout.values
    return advantages, returns


def a2c_update(actor, critic, optimizer, rollout, advantages, returns):
    """One gradient step on the whole rollout."""
    total = N_STEPS * N_ENVS
    obs = torch.from_numpy(rollout.obs.reshape(total, N_OBS))
    actions = torch.from_numpy(rollout.actions.reshape(total))
    advantages = torch.from_numpy(advantages.reshape(total))
    returns = torch.from_numpy(returns.reshape(total))
    adv_abs_mean = advantages.abs().mean().item()  # logged before normalizing
    if NORMALIZE_ADVANTAGES:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    dist = torch.distributions.Categorical(logits=actor(obs))
    policy_loss = -(dist.log_prob(actions) * advantages).mean()
    value_loss = ((critic(obs).squeeze(1) - returns) ** 2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

    optimizer.zero_grad()
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), MAX_GRAD_NORM)
    optimizer.step()
    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "grad_norm": grad_norm.item(),
        "adv_abs_mean": adv_abs_mean,
    }


def train(seed, total_steps):
    set_seed(seed)
    actor = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)  # pi(a|s): 19 logits
    critic = mlp(N_OBS, 1, hidden=64, activation=nn.Tanh)  # V(s): one number
    actor_critic_init(actor, critic)  # same init as PPO (Stable-Baselines3 uses it for both)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.RMSprop(parameters, lr=LR, alpha=RMSPROP_ALPHA, eps=RMSPROP_EPS)
    name = "a2c_v1" if GAMMA == 0.997 else f"a2c_v1_gamma{GAMMA}"
    if ENTROPY_COEF:
        name += f"_entropy{ENTROPY_COEF}"
    if N_STEPS != 5:
        name += f"_n{N_STEPS}"
    if N_ENVS != 8:
        name += f"_envs{N_ENVS}"
    run = RunLog(name, seed, total_steps, DIAGNOSTICS, GAMMA, LEVEL)
    envs, obs = make_envs(seed)
    rollout = Rollout()
    stats = []

    steps = 0
    episodes = 0
    next_eval = EVAL_EVERY
    bar = tqdm(total=total_steps, desc=f"{run.name} seed {seed}", mininterval=2)
    while steps < total_steps:
        optimizer.param_groups[0]["lr"] = LR * (1 - steps / total_steps)
        obs, finished = collect_rollout(envs, obs, actor, critic, rollout)
        steps += N_STEPS * N_ENVS
        episodes += finished
        bar.update(N_STEPS * N_ENVS)

        advantages, returns = compute_gae(rollout, critic, obs)
        stats.append(a2c_update(actor, critic, optimizer, rollout, advantages, returns))
        # after the update, so that a rollout is played and learned with the same statistics
        for net in (actor, critic):
            net.update_statistics(torch.from_numpy(rollout.obs.reshape(-1, N_OBS)))

        if steps >= next_eval or steps >= total_steps:
            next_eval += EVAL_EVERY
            run.evaluate(actor, steps, episodes, average(stats), critic)
            stats = []
    bar.close()

    settings = {name: value for name, value in globals().items() if name.isupper()}
    settings["total_steps"] = total_steps
    settings["LR_SCHEDULE"] = "linear to 0"
    run.finish(actor, settings, envs[0].time_penalty, critic, stochastic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=GAMMA)  # results go to a2c_v1_gamma<value>/ when not 0.997
    parser.add_argument("--entropy-coef", type=float, default=ENTROPY_COEF)  # results go to a2c_v1_entropy<value>/ when not 0
    parser.add_argument("--normalize-adv", action="store_true")
    parser.add_argument("--n-steps", type=int, default=N_STEPS)  # results go to a2c_v1..._n<steps>/ when not 5
    parser.add_argument("--n-envs", type=int, default=N_ENVS)  # ..._envs<fights>/ when not 8
    parser.add_argument("--level", type=int, default=LEVEL, choices=[1, 2, 3])  # results go to <algo>_level<n>/ when not 3
    args = parser.parse_args()
    GAMMA = args.gamma
    LEVEL = args.level
    ENTROPY_COEF = args.entropy_coef
    NORMALIZE_ADVANTAGES = args.normalize_adv
    N_STEPS = args.n_steps
    N_ENVS = args.n_envs
    train(args.seed, args.steps)
