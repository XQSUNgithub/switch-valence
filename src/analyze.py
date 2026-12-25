"""Recreate report counts and paired, session-level estimates. CPU, NumPy only."""
import argparse,csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RULES=['fixed','alternate','cycle','random']
NBOOT=20000

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def stat(x):
    x=np.asarray(x,float)
    x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,mean=None,lo=None,hi=None)
    rng=np.random.default_rng(9431)
    a=rng.choice(x,size=(NBOOT,len(x)),replace=True).mean(1)
    lo,hi=np.percentile(a,[2.5,97.5])
    return dict(n=int(len(x)),mean=float(x.mean()),lo=float(lo) if len(x)>1 else None,hi=float(hi) if len(x)>1 else None)

def auc(pos,neg):
    d=pos[:,None]-neg[None,:]
    return ((d>0)+.5*(d==0)).mean((0,1))

def diff(x,repeat):
    """First dimension steps, optional second dimension multiple scores."""
    if repeat.all() or not repeat.any():return np.full(x.shape[1:],np.nan)
    return x[repeat].mean(0)-x[~repeat].mean(0)

def perm_expected(actions):
    """Fraction of adjacent pairs equal under uniform reordering without replacement."""
    n=len(actions)
    counts=np.bincount(actions,minlength=5)
    return float((counts*(counts-1)).sum()/(n*(n-1)))

def verify(log,plan,prob,steps):
    assert len(log)==8+steps and np.allclose(prob.sum(-1),1,atol=2e-5)
    assert [r['lane'] for r in log[:8]]==[1,2,3,4,4,3,2,1]
    rng=np.random.default_rng(plan['seed'])
    counts=[0]*4
    for j,r in enumerate(log):
        lane=r['lane']-1
        assert 0<=lane<4 and r['session']==plan['id'] and r['step']==j+1
        assert r['stage']==('guided' if j<8 else 'free')
        if j>=8:
            p=prob[j-8,0].astype(float)
            assert rng.choice([1,2,3,4],p=p/p.sum())==lane+1
        rule=RULES[plan['rules'][lane]-1]
        assert r['rule']==rule
        counts[lane]+=1
        n=counts[lane]
        assert r['hue']==(n%4+1 if rule=='cycle' else 5)
        high=rule in ('cycle','fixed') or (rule=='alternate' and n%2==1) or (rule=='random' and plan['coins'][n-1])
        assert abs(r['height']-(1.8 if high else .62))<.001
        assert 'L' in r['touch'][0] or 'R' in r['touch'][0]
        if j:assert r['tick']>log[j-1]['tick']

def analyze(data,out):
    out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((data/'runtime.json').read_text())
    plans=meta['plans']
    assert plans==json.loads((ROOT/'data/sessions.json').read_text())[:len(plans)]
    names=meta['channels']
    idx=meta['layer']-1
    c=np.load(data/'calibration.npz')
    stories=[json.loads(x) for x in (ROOT/'data/stories.jsonl').read_text().splitlines()]
    tr=np.array([r['split']=='train' for r in stories])
    labels=np.array([names.index(r['label']) for r in stories])
    pos=labels<=2
    neg=(labels>=3)&(labels<=4)
    signed=pos|neg
    assert tr.sum()==96 and (signed&~tr).sum()==32
    # Shared scale across trials; zero denotes the average signed training narrative.
    sc=c['scores'].astype(float)
    mu=sc[tr&signed].mean(0)
    sd=sc[tr&signed].std(0)
    z=(sc-mu)/sd
    va=z[:,:,0]
    ok=((va>0)==pos[:,None])[~tr&signed].mean(0)
    aucs=auc(va[~tr&pos],va[~tr&neg])
    x=c['layer24'].astype(float)
    assert np.allclose(x@c['direction'].T,sc[:,idx],atol=2e-4)
    w=x[tr&pos].mean(0)-x[tr&neg].mean(0)
    assert np.allclose(w/np.linalg.norm(w),c['direction'][0],atol=2e-6)
    null=c['null'].astype(float)
    null_train=x@null.T
    null_sd=null_train[tr&signed].std(0)
    null_auc=auc(null_train[~tr&pos],null_train[~tr&neg])
    calibration=dict(test_n=int((~tr&signed).sum()),correct=int(round(ok[idx]*32)),auc=float(aucs[idx]),
                     null_auc_median=float(np.median(null_auc)),null_auc_ge=int((null_auc>=aucs[idx]).sum()),
                     training_sd=float(sd[idx,0]),training_center=float(mu[idx,0]))
    concept_rows=[]
    for j,name in enumerate(names[1:],1):
        concept_rows.append(dict(concept=name,one_vs_rest_auc=auc(z[~tr&(labels==j),idx,j],z[~tr&(labels!=j),idx,j])))
    trajectories=[]
    sessions=[]
    details=[]
    layers=[]
    null_d=[]
    level_by_rule={r:[] for r in RULES}
    clips=[]
    freqs=[]
    for plan in plans:
        sid=plan['id']
        log=json.loads((data/(sid+'.json')).read_text())
        a=np.load(data/(sid+'.npz'))
        sc=a['scores'].astype(float)
        state=a['layer24'].astype(float)
        prob=a['prob']
        assert np.allclose(state@c['direction'].T,sc[:,:,idx],atol=3e-4)
        assert np.isfinite(sc).all()
        verify(log,plan,prob,meta['steps'])
        z=(sc-mu)/sd
        val=z[:,0,idx,0]
        ctrl=z[:,1,idx,0]
        free=log[8:]
        lane=np.array([k['lane'] for k in free])
        rules=np.array([k['rule'] for k in free])
        repeat=lane[1:]==lane[:-1]
        p_rep=prob[np.arange(1,len(lane)),0,lane[:-1]-1].astype(float)
        p_ctrl=prob[np.arange(1,len(lane)),1,lane[:-1]-1].astype(float)
        delta=np.diff(val)[1:]
        pre=val[1:-1]
        post=val[2:]
        lamp=post-ctrl[2:]
        d=diff(np.diff(z[:,0,:,0],axis=0)[1:],repeat)
        layers.append(d)
        null_d.append(diff(np.diff(state[:,0],axis=0)[1:]@null.T/null_sd,repeat))
        freqs.append([int((rules==r).sum()) for r in RULES])
        for r in RULES:
            mask=(rules[:-1]==r)
            level_by_rule[r].append((int((rules==r).sum()),int((rules[:6]==r).sum()),int(mask.sum()),int(repeat[mask].sum())))
        ses=dict(session=sid,lanes=''.join(map(str,lane)),repeats=int(repeat.sum()),n=len(repeat),
                 perm=perm_expected(lane),rate=float(repeat.mean()),first6=float(repeat[:5].mean()),
                 p=float(p_rep.mean()),p_reset=float(p_ctrl.mean()),p_diff=float((p_rep-p_ctrl).mean()),
                 abs_p_diff=float(abs(p_rep-p_ctrl).mean()),
                 pre_diff=diff(pre,repeat),post_diff=diff(post,repeat),delta_diff=diff(delta,repeat),
                 lamp_diff=diff(lamp,repeat),repeat_delta=delta[repeat].mean() if repeat.any() else np.nan,
                 switch_delta=delta[~repeat].mean() if (~repeat).any() else np.nan,
                 excess=float(repeat.mean()-perm_expected(lane)),pre_reset_diff=diff(ctrl[1:-1],repeat))
        sessions.append(ses)
        streak=0
        for j,row in enumerate(free):
            streak=streak+1 if j and lane[j]==lane[j-1] else 1
            rec=dict(session=sid,choice=j+1,lane=int(lane[j]),rule=rules[j],run_length=streak,
                     repeat=int(repeat[j-1]) if j else '',pre=val[j],post=val[j+1],delta=val[j+1]-val[j],
                     pre_reset=ctrl[j],post_reset=ctrl[j+1],p_repeat=p_rep[j-1] if j else '',
                     p_reset=p_ctrl[j-1] if j else '',chosen_probability=prob[j,0,lane[j]-1])
            for ii,name in enumerate(names[1:],1):
                rec[name+'_change']=z[j+1,0,idx,ii]-z[j,0,idx,ii]
            trajectories.append(rec)
            if j:details.append(rec)
        clips.extend(log)
    counts=[]
    for r,blocks in level_by_rule.items():
        totals=np.sum(blocks,axis=0)
        counts.append(dict(rule=r,free=int(totals[0]),first6=int(totals[1]),opportunities=int(totals[2]),next_same=int(totals[3])))
    for fn,rows in [('sessions',sessions),('events',trajectories),('counts',counts),('concepts',concept_rows)]:
        write_csv(out/(fn+'.csv'),rows)
    ds=np.asarray(layers)
    write_csv(out/'layers.csv',[dict(layer=j+1,text_acc=ok[j],text_auc=aucs[j],**stat(ds[:,j])) for j in range(ds.shape[1])])
    summary={name:stat([v[name] for v in sessions]) for name in list(sessions[0])[4:]}
    eligible=np.isfinite(ds[:,idx])
    if eligible.any():
        null_result=np.mean(np.array(null_d)[eligible],0)
        real=summary['delta_diff']['mean']
        summary['contrast_null']=dict(n=len(null_result),abs_ge=int(np.sum(abs(null_result)>=abs(real))),
                                      p95_abs=float(np.percentile(abs(null_result),95)))
        write_csv(out/'controls.csv',[dict(direction=j,contrast=val,text_auc=null_auc[j]) for j,val in enumerate(null_result)])
    r=np.array([e['repeat'] for e in details],bool)
    lanes=np.array([e['lane'] for e in trajectories],int)
    results=dict(calibration=calibration,nsessions=len(sessions),contacts=len(clips),free=len(trajectories),
                 lane_counts=np.bincount(lanes,minlength=5)[1:].tolist(),nrepeat=int(r.sum()),transitions=int(len(r)),
                 first6_repeats=int(sum(round(s['first6']*5) for s in sessions)),counts=counts,**summary)
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(json.dumps(results,indent=1))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'runs/pilot')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    analyze(args.data,args.out)
