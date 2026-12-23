"""Math checks of implementation/ppo.py against brute-force versions. Run: python tests/test_ppo.py"""

import math
import os
import sys
import tempfile
import traceback

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementation"))

import common  # noqa: E402
import dqn  # noqa: E402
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


def test_input_statistics():
    """Batch by batch, the statistics equal the mean and variance of all the data, and the layers see the scaled input."""
    data = torch.randn(1000, N_OBS) * torch.linspace(0.05, 1, N_OBS) + 0.3
    data[:, 0] = 0.5  # a constant input
    net = mlp(N_OBS, 3)
    for batch in data.split([1, 199, 300, 500]):
        net.update_statistics(batch)
    assert torch.allclose(net.mean, data.mean(0), atol=1e-5)
    assert torch.allclose(net.var, data.var(0, unbiased=False), atol=1e-5)
    scaled = (data - data.mean(0)) / data.std(0, unbiased=False).clamp(min=0.01)
    assert torch.allclose(net(data), nn.Sequential(*net)(scaled.clamp(-10, 10)), atol=1e-3)


def test_checkpoints_keep_the_statistics():
    x = torch.rand(50, N_OBS)
    net, copy = mlp(N_OBS, 3), mlp(N_OBS, 3)
    net.update_statistics(x)
    copy.load_state_dict(net.state_dict())
    assert torch.equal(net(x), copy(x))
    old = {name: value for name, value in net.state_dict().items() if name[0].isdigit()}  # saved before they existed
    copy.load_state_dict(old)
    assert torch.allclose(copy(x), nn.Sequential(*net)(x), atol=1e-6)


def test_ratio_is_one_before_the_update():
    """After the statistics have changed, a new rollout is still learned with the policy that played it."""
    set_seed(0)
    actor = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)
    critic = mlp(N_OBS, 1, hidden=64, activation=nn.Tanh)
    envs, obs = ppo.make_envs(0)
    roll = ppo.Rollout()
    for _ in range(2):
        obs, _ = ppo.collect_rollout(envs, obs, actor, critic, roll)
        with torch.no_grad():
            logits = actor(torch.from_numpy(roll.obs))
        logp = torch.distributions.Categorical(logits=logits).log_prob(torch.from_numpy(roll.actions))
        assert np.allclose(logp.numpy(), roll.logp, atol=1e-4)
        for net in (actor, critic):
            net.update_statistics(torch.from_numpy(roll.obs.reshape(-1, N_OBS)))


def test_old_runs_are_never_overwritten():
    saved = common.RESULTS, common.CHECKPOINTS
    with tempfile.TemporaryDirectory() as folder:
        common.RESULTS = common.CHECKPOINTS = folder
        try:
            common.RunLog("x", 0, 100)
            common.RunLog("x", 1, 100)  # another seed is fine
            try:
                common.RunLog("x", 0, 100)
            except SystemExit:
                return
            raise AssertionError("an existing run was overwritten")
        finally:
            common.RESULTS, common.CHECKPOINTS = saved


def test_n_step_targets_match_brute_force():
    """Rewards, next states and discounts of the replay buffer, for wins/deaths and for fights cut by the time limit."""
    rng = np.random.default_rng(0)
    old = dqn.N_STEP
    try:
        for n in (1, 3):
            dqn.N_STEP = n
            buffer = dqn.ReplayBuffer(100)
            expected = []
            for length, terminated in ((7, True), (5, False), (2, True), (1, True), (2, False), (4, True)):
                states = rng.random((length + 1, N_OBS)).astype(np.float32)
                rewards = rng.random(length)
                for t in range(length):
                    last = t == length - 1
                    buffer.add(states[t], t, rewards[t], states[t + 1], last and terminated, last and not terminated)
                    end = min(t + n, length)
                    reward = sum(dqn.GAMMA**k * rewards[t + k] for k in range(end - t))
                    expected.append((states[t], t, reward, states[end], 0 if terminated and end == length else dqn.GAMMA ** (end - t)))
            assert buffer.count == len(expected) == 21
            for i, (obs, action, reward, next_obs, discount) in enumerate(expected):
                assert (buffer.obs[i] == obs).all() and buffer.actions[i] == action and (buffer.next_obs[i] == next_obs).all()
                assert abs(buffer.rewards[i] - reward) < 1e-6 and abs(buffer.discounts[i] - discount) < 1e-6
    finally:
        dqn.N_STEP = old


def test_munchausen_update_matches_the_paper_formula():
    """First loss of dqn_update with Munchausen against the paper's sums, written action by action."""
    set_seed(0)
    q, q_target = mlp(N_OBS, N_ACTIONS), mlp(N_OBS, N_ACTIONS)
    rng = np.random.default_rng(0)
    obs, next_obs = (torch.from_numpy(rng.normal(size=(8, N_OBS)).astype(np.float32)) for _ in range(2))
    actions = torch.from_numpy(rng.integers(0, N_ACTIONS, 8))
    rewards = torch.from_numpy(rng.normal(size=8).astype(np.float32))
    discounts = torch.tensor([dqn.GAMMA, 0.0] * 4)
    tau, losses = 0.05, []
    with torch.no_grad():
        for i in range(8):
            now, after = (q_target(x[i : i + 1])[0].double().numpy() for x in (obs, next_obs))
            pi_now, pi_after = (np.exp((x - x.max()) / tau) / np.exp((x - x.max()) / tau).sum() for x in (now, after))
            soft_value = sum(p * (x - tau * math.log(p)) for p, x in zip(pi_after, after) if p > 0)
            bonus = min(0.0, max(-1.0, tau * math.log(pi_now[actions[i]])))
            error = abs(float(q(obs[i : i + 1])[0, actions[i]]) - (float(rewards[i]) + 0.9 * bonus + float(discounts[i]) * soft_value))
            losses.append(0.5 * error**2 if error < 1 else error - 0.5)
    old = dqn.MUNCHAUSEN_TAU
    try:
        dqn.MUNCHAUSEN_TAU = tau
        stats = dqn.dqn_update(q, q_target, torch.optim.Adam(q.parameters()), (obs, actions, rewards, next_obs, discounts), False)
    finally:
        dqn.MUNCHAUSEN_TAU = old
    assert abs(stats["td_loss"] - np.mean(losses)) < 1e-5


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
