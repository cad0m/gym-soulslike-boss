"""One update of our dqn.py vs CleanRL's DQN lines (dqn.py, master) and the Double DQN formula of van Hasselt 2016, on real fight data."""
import sys, copy; sys.path[:0]=["implementation","."]
import numpy as np, torch, torch.nn.functional as F, dqn
from boss_env import BossFightEnv
torch.manual_seed(0); np.random.seed(0)
env=BossFightEnv(level=3); buf=dqn.ReplayBuffer(20000); raw=[]; o,_=env.reset(seed=600)
for i in range(20000):
    a=np.random.randint(19); n,r,te,tr,_=env.step(a); buf.add(o,a,r,n,te,tr); raw.append((o.copy(),a,r,n.copy(),te)); o=n
    if te or tr: o,_=env.reset()
print("fights ended in the data:", sum(x[4] for x in raw))
for double in (False,True):
    worst=0; q=dqn.mlp(44,19); t=dqn.mlp(44,19); q.update_statistics(buf.sample(5000)[0]); t.load_state_dict({**t.state_dict(),"mean":q.mean,"var":q.var,"count":q.count})
    q2=copy.deepcopy(q); o1=torch.optim.Adam(q.parameters(),lr=1e-4); o2=torch.optim.Adam(q2.parameters(),lr=1e-4)
    for k in range(300):
        idx=np.random.randint(0,20000,128)
        batch=tuple(torch.from_numpy(x[idx]) for x in (buf.obs,buf.actions,buf.rewards,buf.next_obs,buf.discounts))
        dqn.dqn_update(q,t,o1,batch,double)
        # CleanRL side: reads the raw transitions, not our buffer
        s=torch.tensor(np.array([raw[i][0] for i in idx])); a=torch.tensor([[raw[i][1]] for i in idx]); r=torch.tensor([raw[i][2] for i in idx],dtype=torch.float32); s2=torch.tensor(np.array([raw[i][3] for i in idx])); d=torch.tensor([float(raw[i][4]) for i in idx])
        with torch.no_grad():
            nxt=t(s2)[torch.arange(128),q2(s2).argmax(1)] if double else t(s2).max(dim=1)[0]
            target=r.flatten()+0.997*nxt*(1-d.flatten())
        old=q2(s).gather(1,a).squeeze(); err=(target-old).abs().max().item()
        loss=F.smooth_l1_loss(old,target)
        o2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(q2.parameters(),10); o2.step(); worst=max(worst,err)
        if k%100==99: t.load_state_dict(q.state_dict())
    diff=max((x-y).abs().max().item() for x,y in zip(q.parameters(),q2.parameters()))
    print("Double DQN" if double else "DQN", "largest weight difference after 300 updates:", diff, "| largest TD error", round(worst,2))
