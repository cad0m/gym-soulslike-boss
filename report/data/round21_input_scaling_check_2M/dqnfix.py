"""Short DQN tests on level 3: python dqnfix.py <name> <total steps> seed=0 [n=10] [buf=1000000] [mun=0.003] [frac=0.2] [end=0.01] [single]
Same dqn.py, only the named settings change. Results go to the scratchpad only (dqnfix/<name>/). The test fights are never played."""
import os, sys
import torch
from torch import nn
sys.path[:0] = ["implementation", "."]
import common, dqn as m
name, steps = sys.argv[1], int(sys.argv[2])
opt = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
seed = int(opt.get("seed", 0))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqnfix", name)
os.makedirs(out, exist_ok=True)
common.RESULTS = common.CHECKPOINTS = out
common.RunLog.finish = lambda *a, **k: None
m.N_STEP = int(opt.get("n", 3)); m.BUFFER_SIZE = int(opt.get("buf", 200_000))
m.EPSILON_FRACTION = float(opt.get("frac", 0.2)); m.EPSILON_END = float(opt.get("end", 0.01))
TAU, ALPHA = float(opt.get("mun", 0)), 0.9
def munchausen_update(q, q_target, optimizer, batch, double):
    """Vieillard et al. 2020: soft value of the next state + alpha * clipped tau * log pi(a|s) of the action taken (first step only)."""
    obs, actions, rewards, next_obs, discounts = batch
    with torch.no_grad():
        nq = q_target(next_obs); logp = torch.log_softmax(nq / TAU, 1)
        value = (logp.exp() * (nq - TAU * logp)).sum(1)
        bonus = (TAU * torch.log_softmax(q_target(obs) / TAU, 1)).gather(1, actions.unsqueeze(1)).squeeze(1).clamp(-1, 0)
        target = rewards + ALPHA * bonus + discounts * value
    qv = q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = nn.functional.smooth_l1_loss(qv, target)
    optimizer.zero_grad(); loss.backward()
    g = nn.utils.clip_grad_norm_(q.parameters(), m.MAX_GRAD_NORM); optimizer.step()
    return {"td_loss": loss.item(), "q_mean": qv.mean().item(), "q_max": qv.max().item(), "target_mean": target.mean().item(), "grad_norm": g.item()}
if "soft" in opt:  # moves drawn from softmax(Q / temperature); the temperature follows a target entropy (2.94 = uniform -> soft=)
    import numpy as np
    END, temp = float(opt["soft"]), [1.0]
    base_greedy = m.greedy
    def greedy_with_net(net):
        def p(obs): return base(obs)
        base = base_greedy(net); p.net = net
        return p
    def softmax_action(policy, obs, epsilon):
        with torch.no_grad(): q = policy.net(torch.from_numpy(obs)).numpy().astype(np.float64)
        z = (q - q.max()) / temp[0]; pr = np.exp(z); pr /= pr.sum()
        entropy = -(pr * np.log(pr + 1e-12)).sum()
        temp[0] *= float(np.exp(1e-3 * (END + (np.log(len(q)) - END) * epsilon - entropy)))
        return int(np.random.choice(len(q), p=pr))
    m.greedy, m.epsilon_greedy = greedy_with_net, softmax_action
if "raw" in sys.argv: common.NormalizedMLP.update_statistics = lambda self, obs: None  # inputs not standardized
if TAU: m.dqn_update = munchausen_update
m.train(seed, steps, "single" not in sys.argv)
