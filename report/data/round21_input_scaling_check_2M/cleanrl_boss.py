"""CleanRL's DQN (dqn_atari.py settings, 120-84 network, MSE, no clipping, raw inputs, 1-step), written without our dqn.py, on the boss fight.
Changed for this game: gamma 0.997 and 2M steps. Validation fights only (seeds 100000+)."""
import sys; sys.path[:0]=["."]
import numpy as np, torch, random, torch.nn as nn, torch.nn.functional as F
from boss_env import BossFightEnv
seed=int(sys.argv[1]); N=2_000_000; B=1_000_000
torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
mk=lambda: nn.Sequential(nn.Linear(44,120),nn.ReLU(),nn.Linear(120,84),nn.ReLU(),nn.Linear(84,19))
q,t=mk(),mk(); t.load_state_dict(q.state_dict()); opt=torch.optim.Adam(q.parameters(),lr=1e-4)
O=np.zeros((B,44),np.float32); O2=np.zeros((B,44),np.float32); A=np.zeros((B,1),np.int64); R=np.zeros(B,np.float32); D=np.zeros(B,np.float32)
def act(o):
    with torch.no_grad(): return int(q(torch.as_tensor(o)[None]).argmax(1))
def test():
    env=BossFightEnv(level=3); w=hp=0
    for e in range(50):
        o,_=env.reset(seed=100_000+e); d=False
        while not d: o,r,te,tr,i=env.step(act(o)); d=te or tr
        w+=i["result"]=="victory"; hp+=env.s.boss_hp
    return w/50,hp/50
env=BossFightEnv(level=3); o,_=env.reset(seed=seed); qm=[]
for s in range(N):
    eps=max((.01-1)/(.1*N)*s+1,.01)
    a=random.randrange(19) if random.random()<eps else act(o)
    n,r,te,tr,_=env.step(a); i=s%B; O[i]=o; O2[i]=n; A[i]=a; R[i]=r; D[i]=te; o=n
    if te or tr: o,_=env.reset()
    if s>80_000:
        if s%4==0:
            k=np.random.randint(0,min(s+1,B),32)
            with torch.no_grad(): y=torch.from_numpy(R[k])+.997*t(torch.from_numpy(O2[k])).max(1)[0]*(1-torch.from_numpy(D[k]))
            v=q(torch.from_numpy(O[k])).gather(1,torch.from_numpy(A[k])).squeeze(); loss=F.mse_loss(y,v); opt.zero_grad(); loss.backward(); opt.step(); qm.append(v.max().item())
        if s%1000==0: t.load_state_dict(q.state_dict())
    if (s+1)%200_000==0:
        w,hp=test(); print(f"seed {seed} step {s+1:,} wins {w:.0%} boss hp {hp:.0f} highest Q {max(qm[-5000:] or [0]):.2f}",flush=True)
