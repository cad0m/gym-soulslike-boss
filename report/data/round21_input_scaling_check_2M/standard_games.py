"""Our dqn.py (buffer, update, exploration, network) on standard games with CleanRL's DQN settings."""
import sys; sys.path[:0]=["implementation","."]
import numpy as np, torch, gymnasium as gym; from multiprocessing import Pool
def run(job):
    name,double,seed=job
    import dqn; from common import greedy
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    env=gym.make(name); dqn.N_OBS=env.observation_space.shape[0]; dqn.N_ACTIONS=int(env.action_space.n)
    dqn.GAMMA=.99; dqn.EPSILON_END=.05; dqn.EPSILON_FRACTION=.5; total=500_000
    q=dqn.mlp(dqn.N_OBS,dqn.N_ACTIONS); t=dqn.mlp(dqn.N_OBS,dqn.N_ACTIONS); t.load_state_dict(q.state_dict())
    opt=torch.optim.Adam(q.parameters(),lr=2.5e-4); buf=dqn.ReplayBuffer(10_000); pol=greedy(q); o,_=env.reset(seed=seed)
    for s in range(1,total+1):
        a=dqn.epsilon_greedy(pol,o,dqn.epsilon_at(s,total)); n,r,te,tr,_=env.step(a); buf.add(o,a,r,n,te,tr); o=n
        if te or tr: o,_=env.reset()
        if s>10_000 and s%10==0:
            b=buf.sample(128); q.update_statistics(b[0]); dqn.dqn_update(q,t,opt,b,double)
        if s%500==0: t.load_state_dict(q.state_dict())
    R=[]
    for e in range(30):
        o,_=env.reset(seed=10_000+e); g=0; d=False
        while not d: o,r,te,tr,_=env.step(pol(o)); g+=r; d=te or tr
        R.append(g)
    return f"{name:12s} {'Double DQN' if double else 'DQN':10s} seed {seed}: mean score {np.mean(R):7.1f}"
if __name__=="__main__":
    jobs=[(n,d,s) for n in ("CartPole-v1","Acrobot-v1") for d in (False,True) for s in range(3)]
    with Pool(10) as p:
        for r in p.imap(run,jobs): print(r,flush=True)
