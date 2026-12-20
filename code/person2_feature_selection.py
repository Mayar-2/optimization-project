"""Binary GA, SA and PSO with equal validation evaluation budgets."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
FEATURES = [f'feature_{i}' for i in range(1,129)]
LABELS = [1,2,3,4,5]
LAMBDA = .01
POP_SIZE = 20
MUTATION_RATE = .2
TOURNAMENT_SIZE = 3

class Evaluator:
    def __init__(self, train, val, budget):
        self.x = train[FEATURES].to_numpy(); self.y = train.label.to_numpy()
        self.v = val[FEATURES].to_numpy(); self.t = val.label.to_numpy()
        self.budget = budget; self.history = []; self.best = None
    def evaluate(self, mask):
        assert len(self.history) < self.budget and mask.any()
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(self.x[:,mask], self.y)
        pred = model.predict(self.v[:,mask])
        f1 = f1_score(self.t,pred,labels=LABELS,average='macro',zero_division=0)
        acc = accuracy_score(self.t,pred)
        score = f1 - LAMBDA * mask.mean()
        result = dict(fitness=float(score),macro_f1=float(f1),accuracy=float(acc),n_features=int(mask.sum()),mask=mask.copy())
        if self.best is None or score > self.best['fitness']:
            self.best = result
        self.history.append(self.best['fitness'])
        return score

def repair(mask,rng):
    if not mask.any(): mask[rng.integers(len(mask))] = True
    return mask

def init_population(rng):
    return np.array([repair(rng.random(128)<.5,rng) for _ in range(POP_SIZE)])

def tournament_selection(pop,fitness,rng):
    idx = rng.integers(0,len(pop),size=TOURNAMENT_SIZE)
    return pop[idx[np.argmax(fitness[idx])]]

def crossover(p1,p2,rng):
    # Binary equivalent of the supplied arithmetic crossover: choose a parent per gene.
    return np.where(rng.random(len(p1))<.5,p1,p2)

def mutate(child,rng):
    child = child.copy()
    if rng.random()<MUTATION_RATE:
        child[rng.integers(len(child))] ^= True
    return repair(child,rng)

def ga(ev,rng):
    pop=init_population(rng)
    fitness=np.array([ev.evaluate(p) for p in pop])
    while len(ev.history)<ev.budget:
        elite=np.argmax(fitness)
        new=[pop[elite].copy()]; scores=[fitness[elite]]
        while len(new)<POP_SIZE and len(ev.history)<ev.budget:
            p1=tournament_selection(pop,fitness,rng); p2=tournament_selection(pop,fitness,rng)
            child=mutate(crossover(p1,p2,rng),rng)
            new.append(child); scores.append(ev.evaluate(child))
        pop=np.array(new); fitness=np.array(scores)

def sa(ev,rng):
    current=init_population(rng)[0]; score=ev.evaluate(current)
    while len(ev.history)<ev.budget:
        progress=len(ev.history)/max(1,ev.budget-1)
        temp=.1*(.001/.1)**progress
        candidate=current.copy(); candidate[rng.integers(128)] ^= True
        candidate=repair(candidate,rng); value=ev.evaluate(candidate)
        delta=value-score
        if delta>=0 or rng.random()<np.exp(delta/temp): current,score=candidate,value

def bpso(ev,rng):
    pos=init_population(rng); vel=np.zeros_like(pos,dtype=float)
    pbest=pos.copy(); scores=np.array([ev.evaluate(p) for p in pos])
    while len(ev.history)<ev.budget:
        gbest=pbest[np.argmax(scores)].copy()
        for i in range(POP_SIZE):
            if len(ev.history)>=ev.budget: break
            x=pos[i].astype(float)
            vel[i]=np.clip(.7*vel[i]+1.5*rng.random(128)*(pbest[i].astype(float)-x)+1.5*rng.random(128)*(gbest.astype(float)-x),-6,6)
            pos[i]=repair(rng.random(128)<1/(1+np.exp(-vel[i])),rng)
            score=ev.evaluate(pos[i])
            if score>scores[i]: pbest[i]=pos[i].copy(); scores[i]=score

def load_split(path):
    df=pd.read_csv(path)
    if list(df.columns)!=FEATURES+['label'] or not np.isfinite(df.to_numpy(dtype=float)).all() or df.empty:
        raise ValueError(f'Invalid schema or nonfinite/empty data: {path}')
    return df

def main():
    p=argparse.ArgumentParser(); p.add_argument('--budget',type=int,default=200); p.add_argument('--runs',type=int,default=3); p.add_argument('--root',type=Path,default=ROOT); args=p.parse_args()
    if args.budget<POP_SIZE or args.runs<1: p.error('budget >= 20 and runs >= 1 required')
    data=args.root/'data'; out=args.root/'results'/'person2'; out.mkdir(parents=True,exist_ok=True)
    train=load_split(data/'historical_train.csv'); val=load_split(data/'historical_validation.csv')
    if set(train.label)!=set(LABELS) or not set(val.label)<=set(LABELS): raise ValueError('Unexpected historical classes')
    if set(val.label)!=set(LABELS): print('WARNING: validation lacks some known classes; fixed five-class macro-F1 includes zero scores for absent classes.')
    baseline=Evaluator(train,val,1); baseline.evaluate(np.ones(128,dtype=bool))
    rows=[]; histories=[]; masks={}
    for name,algorithm in [('GA',ga),('SA',sa),('BPSO',bpso)]:
        for run in range(args.runs):
            seed=42+run; ev=Evaluator(train,val,args.budget); start=time.perf_counter(); algorithm(ev,np.random.default_rng(seed)); elapsed=time.perf_counter()-start
            result=ev.best.copy(); mask=result.pop('mask'); masks[(name,seed)]=mask
            rows.append(dict(algorithm=name,seed=seed,seconds=elapsed,evaluations=len(ev.history),**result))
            histories.extend(dict(algorithm=name,seed=seed,evaluation=i+1,best_fitness=v) for i,v in enumerate(ev.history))
            print(rows[-1],flush=True)
    runs=pd.DataFrame(rows); runs.to_csv(out/'runs.csv',index=False)
    pd.DataFrame([dict(algorithm=k[0],seed=k[1],**{f:int(v) for f,v in zip(FEATURES,m)}) for k,m in masks.items()]).to_csv(out/'masks.csv',index=False)
    summary=runs.groupby('algorithm').agg(mean_fitness=('fitness','mean'),std_fitness=('fitness','std'),mean_f1=('macro_f1','mean'),std_f1=('macro_f1','std'),mean_accuracy=('accuracy','mean'),mean_features=('n_features','mean'),mean_seconds=('seconds','mean')).sort_values('mean_fitness',ascending=False)
    summary.to_csv(out/'comparison.csv'); winner=summary.index[0]; best=runs[runs.algorithm==winner].sort_values('fitness',ascending=False).iloc[0]; mask=masks[(winner,int(best.seed))]; selected=np.array(FEATURES)[mask].tolist()
    history=pd.DataFrame(histories); history.to_csv(out/'convergence.csv',index=False)
    for name,g in history.groupby('algorithm'): plt.plot(g.groupby('evaluation').best_fitness.mean(),label=name)
    plt.xlabel('Classifier evaluations'); plt.ylabel('Mean best-so-far fitness'); plt.legend(); plt.tight_layout(); plt.savefig(out/'convergence.png',dpi=150); plt.close()
    baseline_result={k:v for k,v in baseline.best.items() if k!='mask'}
    (out/'selected_features.json').write_text(json.dumps(dict(algorithm=winner,features=selected,baseline=baseline_result,best_run=json.loads(best.to_json()),settings=dict(budget=args.budget,runs=args.runs,lambda_=LAMBDA,population=POP_SIZE,mutation_rate=MUTATION_RATE,tournament_size=TOURNAMENT_SIZE,sa_temperature=[.1,.001],bpso_w=.7,bpso_c1=1.5,bpso_c2=1.5,model='LogisticRegression')),indent=2))
    # Export only after selection is frozen. Never score final test here.
    target=data/'selected'; target.mkdir(exist_ok=True)
    for name in ['historical_train','historical_validation','historical_test','historical_data','future_data','covariate_shift','label_shift','concept_drift','concept_drift_15','concept_drift_45','emerging_class','emerging_adaptation']:
        path=data/(name+'.csv')
        if path.exists(): pd.read_csv(path)[selected+['label']].to_csv(target/(name+'.csv'),index=False)
    print(summary); print('Winner:',winner,'Selected:',selected)
if __name__=='__main__': main()
