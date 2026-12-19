"""Record one fight as a GIF.

python record.py <checkpoint | rule-based | random> [--seed N] [--every K] [--shrink S]
"""

import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # draw without opening a window

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from baselines import rule_based  # noqa: E402
from common import HERE, N_ACTIONS, N_OBS, BossFightEnv, greedy, mlp  # noqa: E402


def load_policy(what):
    if what == "rule-based":
        return rule_based, "rule-based"
    if what == "random":
        rng = np.random.default_rng(0)
        return (lambda obs: int(rng.integers(N_ACTIONS))), "random"
    name = os.path.splitext(os.path.basename(what))[0]
    if name.startswith("dqn") or name.startswith("double_dqn"):
        net = mlp(N_OBS, N_ACTIONS)  # same shape as in dqn.py
    else:
        net = mlp(N_OBS, N_ACTIONS, hidden=64, activation=nn.Tanh)  # the actor of ppo.py
    net.load_state_dict(torch.load(what))
    return greedy(net), name


parser = argparse.ArgumentParser()
parser.add_argument("what", help="checkpoint path, 'rule-based' or 'random'")
parser.add_argument("--seed", type=int, default=100_000)
parser.add_argument("--every", type=int, default=2)
parser.add_argument("--shrink", type=int, default=3)
args = parser.parse_args()

policy, name = load_policy(args.what)
env = BossFightEnv(render_mode="rgb_array")
obs, info = env.reset(seed=args.seed)
frames = [env.render()[:: args.shrink, :: args.shrink]]
done = False
step = 0
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    done = terminated or truncated
    step += 1
    if step % args.every == 0 or done:
        frames.append(env.render()[:: args.shrink, :: args.shrink])
for _ in range(15):  # hold the last frame for one second
    frames.append(frames[-1])

os.makedirs(os.path.join(HERE, "gifs"), exist_ok=True)
suffix = "_full" if args.shrink == 1 else ""
out = os.path.join(HERE, "gifs", f"{name}{suffix}.gif")
imageio.mimsave(out, frames, duration=1000 * args.every / 15, loop=0)
print(f"{info['result'] or 'time limit'} after {step} steps -> {out}")
