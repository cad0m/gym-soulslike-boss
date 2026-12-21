"""Math checks of implementation/ppo.py against brute-force versions. Run: python tests/test_ppo.py"""

import math
import os
import sys
import traceback

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementation"))

import ppo  # noqa: E402
from common import N_ACTIONS, N_OBS, actor_critic_init, mlp, set_seed  # noqa: E402


def random_rollout(rng):
    r = ppo.Rollout()
    r.rewards[:] = rng.normal(0, 0.3, r.rewards.shape)
    r.values[:] = rng.normal(0, 0.5, r.values.shape)
    r.dones[:] = rng.random(r.dones.shape) < 0.05
    return r


class ConstantCritic(nn.Module):
    """V(s) = a fixed number, so the bootstrap value of the state after the rollout is known."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 1), self.value)


def test_gae_matches_brute_force():
    """A_t = sum_l (gamma*lambda)^l delta_{t+l}, cut at the first episode end; returns = A + V."""
    rng = np.random.default_rng(0)
    roll = random_rollout(rng)
    last_value = 0.37
    adv, ret = ppo.compute_gae(roll, ConstantCritic(last_value), np.zeros((ppo.N_ENVS, N_OBS), np.float32))
    g, lam = ppo.GAMMA, ppo.GAE_LAMBDA
    T = ppo.N_STEPS
    for i in range(ppo.N_ENVS):
        values = np.append(roll.values[:, i], last_value)
        for t in range(T):
            total, weight = 0.0, 1.0
            for k in range(t, T):
                not_done = 1.0 - roll.dones[k, i]
                delta = roll.rewards[k, i] + g * values[k + 1] * not_done - values[k]
                total += weight * delta
                if not_done == 0:
                    break
                weight *= g * lam
            assert abs(adv[t, i] - total) < 1e-4, (t, i, adv[t, i], total)
    assert np.allclose(ret, adv + roll.values)


def test_lambda_one_gives_monte_carlo_returns():
    """With lambda = 1 the critic target is the discounted return to the episode end (or bootstrap at the cut)."""
    rng = np.random.default_rng(1)
    roll = random_rollout(rng)
    saved = ppo.GAE_LAMBDA
    ppo.GAE_LAMBDA = 1.0
    try:
        _, ret = ppo.compute_gae(roll, ConstantCritic(0.0), np.zeros((ppo.N_ENVS, N_OBS), np.float32))
    finally:
        ppo.GAE_LAMBDA = saved
    for i in range(ppo.N_ENVS):
        G = 0.0
        for t in reversed(range(ppo.N_STEPS)):
            G = roll.rewards[t, i] + ppo.GAMMA * G * (1 - roll.dones[t, i])
            assert abs(ret[t, i] - G) < 1e-3, (t, i)


def test_clipped_loss_gradient():
    """At ratio 1 the clipped loss has the vanilla policy gradient; beyond the clip on the good side it has none."""
    logits = torch.zeros(1, N_ACTIONS, requires_grad=True)
    dist = torch.distributions.Categorical(logits=logits)
    a = torch.tensor([3])
    adv = torch.tensor([1.0])
    old = dist.log_prob(a).detach()
    for shift, expect_zero in ((0.0, False), (math.log(1.5), True)):
        logp = dist.log_prob(a) + shift  # ratio = exp(shift)
        ratio = torch.exp(logp - old)
        loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - ppo.CLIP, 1 + ppo.CLIP) * adv).mean()
        (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
        if expect_zero:
            assert grad.abs().max() == 0
        else:
            (vanilla,) = torch.autograd.grad(-(dist.log_prob(a) * adv).mean(), logits, retain_graph=True)
            assert torch.allclose(grad, vanilla)


def test_initial_policy_is_near_uniform():
    set_seed(0)
    actor = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    critic = mlp(N_OBS, 1, hidden=64, activation=nn.Tanh)
    actor_critic_init(actor, critic)
    x = torch.rand(2048, N_OBS) * 2 - 1
    with torch.no_grad():
        p = torch.softmax(actor(x), -1)
        entropy = -(p * p.log()).sum(-1).mean()
    assert abs(entropy - math.log(N_ACTIONS)) < 1e-3, float(entropy)
    for net in (actor, critic):
        assert all(m.bias.abs().max() == 0 for m in net if isinstance(m, nn.Linear))


def test_one_update_on_a_real_rollout():
    """One PPO update on real fights: finite stats, a small KL, a clip fraction in range, explained variance <= 1."""
    set_seed(0)
    actor = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    critic = mlp(N_OBS, 1, hidden=64, activation=nn.Tanh)
    actor_critic_init(actor, critic)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=ppo.LR, eps=ppo.ADAM_EPS)
    envs, obs = ppo.make_envs(0)
    roll = ppo.Rollout()
    obs, finished = ppo.collect_rollout(envs, obs, actor, critic, roll)
    assert finished > 0  # random early play dies, so episode ends are exercised
    adv, ret = ppo.compute_gae(roll, critic, obs)
    stats = ppo.ppo_update(actor, critic, optimizer, roll, adv, ret)
    assert all(np.isfinite(v) for v in stats.values()), stats
    assert stats["approx_kl"] < 0.05 and 0 <= stats["clip_fraction"] < 0.3, stats
    assert stats["explained_variance"] <= 1, stats
    assert abs(stats["entropy"] - math.log(N_ACTIONS)) < 0.1, stats


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        try:
            test()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
