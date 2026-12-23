"""CartPole: CleanRL's DQN recipe written without our code, vs our dqn.py, vs ours with one difference removed.
Scores: train = mean of the last 100 training episodes (CleanRL's metric), greedy = 20 fights every 50k steps."""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import sys; sys.path[:0]=["implementation","."]
import numpy as np, torch, random, gymnasium as gym, torch.nn as nn, torch.nn.functional as F; from multiprocessing import Pool
N=500_000
def greedy_score(f):
    env=gym.make("CartPole-v1"); R=[]
    for e in range(20):
        o,_=env.reset(seed=10_000+e); g=0; d=False
        while not d: o,r,te,tr,_=env.step(f(o)); g+=r; d=te or tr
        R.append(g)
    return round(np.mean(R))
def reference(seed):
    mk=lambda: nn.Sequential(nn.Linear(4,120),nn.ReLU(),nn.Linear(120,84),nn.ReLU(),nn.Linear(84,2))
    q,t=mk(),mk(); t.load_state_dict(q.state_dict()); opt=torch.optim.Adam(q.parameters(),lr=2.5e-4)
    B=10_000; O=np.zeros((B,4),np.float32); O2=O.copy(); A=np.zeros((B,1),np.int64); R=np.zeros(B,np.float32); D=np.zeros(B,np.float32)
    act=lambda o: int(q(torch.as_tensor(o)[None]).argmax(1))
    env=gym.make("CartPole-v1"); o,_=env.reset(seed=seed); ep=0; T=[]; G=[]
    for s in range(N):
        eps=max((.05-1)/(.5*N)*s+1,.05)
        with torch.no_grad(): a=random.randrange(2) if random.random()<eps else act(o)
        n,r,te,tr,_=env.step(a); i=s%B; O[i]=o; O2[i]=n; A[i]=a; R[i]=r; D[i]=te; ep+=r; o=n
        if te or tr: T.append(ep); ep=0; o,_=env.reset()
        if s>10_000:
            if s%10==0:
                k=np.random.randint(0,min(s+1,B),128)
                with torch.no_grad(): y=torch.from_numpy(R[k])+.99*t(torch.from_numpy(O2[k])).max(1)[0]*(1-torch.from_numpy(D[k]))
                loss=F.mse_loss(y,q(torch.from_numpy(O[k])).gather(1,torch.from_numpy(A[k])).squeeze()); opt.zero_grad(); loss.backward(); opt.step()
            if s%500==0: t.load_state_dict(q.state_dict())
        if (s+1)%50_000==0:
            with torch.no_grad(): G.append(greedy_score(act))
    return T,G
def ours(seed,norm,huber):
    import dqn; from common import greedy
    dqn.N_OBS,dqn.N_ACTIONS,dqn.GAMMA,dqn.EPSILON_END,dqn.EPSILON_FRACTION=4,2,.99,.05,.5
    if not huber: dqn.nn.functional.smooth_l1_loss=F.mse_loss; dqn.MAX_GRAD_NORM=1e9
    q,t=dqn.mlp(4,2),dqn.mlp(4,2); t.load_state_dict(q.state_dict()); opt=torch.optim.Adam(q.parameters(),lr=2.5e-4); buf=dqn.ReplayBuffer(10_000); pol=greedy(q)
    env=gym.make("CartPole-v1"); o,_=env.reset(seed=seed); ep=0; T=[]; G=[]
    for s in range(1,N+1):
        a=dqn.epsilon_greedy(pol,o,dqn.epsilon_at(s,N)); n,r,te,tr,_=env.step(a); buf.add(o,a,r,n,te,tr); ep+=r; o=n
        if te or tr: T.append(ep); ep=0; o,_=env.reset()
        if s>10_000 and s%10==0:
            b=buf.sample(128)
            if norm: q.update_statistics(b[0])
            dqn.dqn_update(q,t,opt,b,False)
        if s%500==0: t.load_state_dict(q.state_dict())
        if s%50_000==0: G.append(greedy_score(pol))
    return T,G
def run(job):
    kind,seed=job; torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    T,G={"CleanRL recipe":lambda:reference(seed),"ours":lambda:ours(seed,True,True),"ours, no input scaling":lambda:ours(seed,False,True),"ours, MSE, no clipping":lambda:ours(seed,True,False),"ours, neither":lambda:ours(seed,False,False)}[kind]()
    return f"{kind:24s} seed {seed}: train last 100 = {np.mean(T[-100:]):5.0f}   greedy every 50k: {G}"
if __name__=="__main__":
    jobs=[(k,s) for s in range(4) for k in ("CleanRL recipe","ours","ours, no input scaling","ours, MSE, no clipping","ours, neither")]
    with Pool(10, maxtasksperchild=1) as p:
        for r in p.imap_unordered(run,jobs): print(r,flush=True)
