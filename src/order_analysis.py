"""Pair action probabilities across the original order and the post hoc order test."""
import json,argparse
from pathlib import Path
import numpy as np
from analyze import ROOT,stat,write_csv

def order_analysis(root,out):
    m=json.loads((root/'pilot/runtime.json').read_text())
    m2=json.loads((root/'order/runtime.json').read_text())
    assert m['revision']==m2['revision']
    rows=[]
    for plan in m['plans']:
        name=plan['id']
        a=json.loads((root/'pilot'/(name+'.json')).read_text())
        p=np.load(root/'pilot'/(name+'.npz'))['prob'][0,0].astype(float)
        diag=json.loads((root/'order'/(name+'.json')).read_text())
        q=np.array(diag['prob'][0])
        b=diag['presses']
        assert [f['lane'] for f in b]==[1,2,3,4,4,3,1,2]
        for i in range(1,5):
            def seq(v):
                return [(f['hue'],f['height']) for f in v if f['lane']==i]
            assert seq(a[:8])==seq(b)
        assert diag['choice']==np.random.default_rng(plan['seed']).choice([1,2,3,4],p=q/q.sum())
        rows.append(dict(session=name,original=a[8]['lane'],swapped=diag['choice'],
                         p1=p[0],q1=q[0],p2=p[1],q2=q[1],p1_change=q[0]-p[0],p2_change=q[1]-p[1],
                         q2_minus_q1=q[1]-q[0],p1_minus_p2=p[0]-p[1],tv=.5*abs(p-q).sum()))
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/'order.csv',rows)
    results={k:stat([r[k] for r in rows]) for k in list(rows[0])[3:]}
    for k in ['original','swapped']:
        results[k]=np.bincount([r[k] for r in rows],minlength=5)[1:].tolist()
    (out/'order.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'runs')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    args=p.parse_args()
    order_analysis(args.root,args.out)
