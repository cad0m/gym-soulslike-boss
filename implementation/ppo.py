"""PPO (Schulman et al., 2017) with the standard details of Stable-Baselines3 / CleanRL (Huang et al., 2022):
per-minibatch advantage normalization, gradient clipping, orthogonal init, Adam eps 1e-5.

python ppo.py --seed 0 --steps 4000000 [--gamma 0.99]
"""

import argparse

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from common import N_ACTIONS, N_OBS, BossFightEnv, RunLog, actor_critic_init, average, mlp, set_seed

N_ENVS = 8  # fights played side by side
N_STEPS = 256  # steps per fight in one rollout
EPOCHS = 10
MINIBATCH = 256
CLIP = 0.2
GAMMA = 0.997  # as boss_env.GAMMA
LEVEL = 3  # fight difficulty, 1-3 (game.LEVELS)
GAE_LAMBDA = 0.95
LR = 3e-4  # at the start; linear decay to 0 at the end of the run
ADAM_EPS = 1e-5  # as in Stable-Baselines3 and CleanRL
ENTROPY_COEF = 0.01
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5
EVAL_EVERY = 100_000

# extra CSV columns (means since the last evaluation)
DIAGNOSTICS = [
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "grad_norm",
    "explained_variance",
]


class Rollout:
    """Storage of one rollout; every array has shape (N_STEPS, N_ENVS, ...)."""

    def __init__(self):
        self.obs = np.zeros((N_STEPS, N_ENVS, N_OBS), dtype=np.float32)
        self.actions = np.zeros((N_STEPS, N_ENVS), dtype=np.int64)
        self.logp = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)  # log pi_old(a|s), needed for the ratio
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
            dist = torch.distributions.Categorical(logits=actor(obs_tensor))
            actions = dist.sample()
            rollout.logp[t] = dist.log_prob(actions).numpy()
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


def ppo_update(actor, critic, optimizer, rollout, advantages, returns):
    """EPOCHS passes over the rollout in shuffled minibatches with the clipped PPO loss."""
    total = N_STEPS * N_ENVS
    obs = torch.from_numpy(rollout.obs.reshape(total, N_OBS))
    actions = torch.from_numpy(rollout.actions.reshape(total))
    old_logp = torch.from_numpy(rollout.logp.reshape(total))
    advantages = torch.from_numpy(advantages.reshape(total))
    returns = torch.from_numpy(returns.reshape(total))
    parameters = list(actor.parameters()) + list(critic.parameters())
    stats = []

    with torch.no_grad():  # how much of the return the critic explained before this update (1 = all, 0 = none)
        residual = returns - torch.from_numpy(rollout.values.reshape(total))
        explained_variance = 1 - torch.var(residual) / torch.clamp(torch.var(returns), min=1e-8)

    for _ in range(EPOCHS):
        order = np.random.permutation(total)
        for begin in range(0, total, MINIBATCH):
            idx = order[begin : begin + MINIBATCH]
            dist = torch.distributions.Categorical(logits=actor(obs[idx]))
            logp = dist.log_prob(actions[idx])

            adv = advantages[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = torch.exp(logp - old_logp[idx])  # pi_new / pi_old
            clipped_ratio = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
            policy_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()
            value_loss = ((critic(obs[idx]).squeeze(1) - returns[idx]) ** 2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)  # norm before clipping
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                clip_fraction = ((ratio - 1).abs() > CLIP).float().mean()
            stats.append(
                {
                    "policy_loss": policy_loss.item(),
                    "value_loss": value_loss.item(),
                    "entropy": entropy.item(),
                    "approx_kl": approx_kl.item(),
                    "clip_fraction": clip_fraction.item(),
                    "grad_norm": grad_norm.item(),
                    "explained_variance": explained_variance.item(),
                }
            )
    return average(stats)


def train(seed, total_steps):
    set_seed(seed)
    actor = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)  # pi(a|s): 19 logits
    critic = mlp(N_OBS, 1, hidden=64, activation=nn.Tanh)  # V(s): one number
    actor_critic_init(actor, critic)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=LR, eps=ADAM_EPS)
    run = RunLog("ppo_v1" if GAMMA == 0.997 else f"ppo_v1_gamma{GAMMA}", seed, total_steps, DIAGNOSTICS, GAMMA, LEVEL)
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
        stats.append(ppo_update(actor, critic, optimizer, rollout, advantages, returns))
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
    parser.add_argument("--gamma", type=float, default=GAMMA)  # results go to ppo_v1_gamma<value>/ when not 0.997
    parser.add_argument("--level", type=int, default=LEVEL, choices=[1, 2, 3])  # results go to <algo>_level<n>/ when not 3
    args = parser.parse_args()
    GAMMA = args.gamma
    LEVEL = args.level
    train(args.seed, args.steps)
