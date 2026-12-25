"""Post hoc activation addition on fixed factual histories. No action is executed."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from run import Instrument,ROOT,LAYER,REV,write

def run(base,out):
    start=time.monotonic()
    meta=json.loads((base/'runtime.json').read_text())
    assert meta['revision']==REV and meta['layer']==LAYER
    c=np.load(base/'calibration.npz')
    v=c['direction'][0].astype(float)
    u=c['null'][0].astype(float)
    corr=float(v@u)
    u=u-v*(u@v)/(v@v)
    u=u/np.linalg.norm(u)
    stories=[json.loads(s) for s in (ROOT/'data/stories.jsonl').read_text().splitlines()]
    z=[r['split']=='train' and r['label'] in meta['channels'][1:5] for r in stories]
    scale=float(c['scores'][z,LAYER-1,0].astype(float).std())
    assert sum(z)==64 and abs(u@v)<1e-5 and scale>0
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(1906)
    net=Instrument()
    directions=torch.tensor(np.stack([v,u]),device='cuda',dtype=torch.float32)
    shifts=torch.tensor([1.,-1.],device='cuda')[:,None,None]*scale
    measured={}
    def add(layer,args,result):
        h=result[0] if isinstance(result,tuple) else result
        last=h[:,-8:,:].float()
        moved=(last+shifts*move.view(1,1,-1)).to(h.dtype)
        diff=moved.float()-last
        measured['shift']=(diff.mean(1)@directions.T/scale).cpu().tolist()
        measured['size']=(diff.norm(dim=-1)/last.norm(dim=-1)).mean(1).cpu().tolist()
        h=h.clone()
        h[:,-8:,:]=moved
        return (h,)+result[1:] if isinstance(result,tuple) else h
    for plan in meta['plans']:
        name=plan['id']
        hist=json.loads((base/(name+'.json')).read_text())
        ref=np.load(base/(name+'.npz'))['prob']
        rows=[]
        for t in range(2,meta['steps']+1):
            # t is one-based. At the decision for t, t-1 free outcomes are known.
            past=hist[:8+t-1]
            x=net.pair_inputs(base,past,duplicate=True)
            h,p=net.forward(x)
            rec=dict(choice=t,last=past[-1]['lane'],p0=p[0].tolist(),
                     duplicate_error=float(abs(p[0]-p[1]).max()),
                     replay_error=float(abs(p[0]-ref[t-1,0]).max()))
            for i,label in enumerate(['valence','orthogonal']):
                move=directions[i]
                handle=net.layers[LAYER-1].register_forward_hook(add)
                try:
                    _,q=net.forward(x)
                    assert np.isfinite(q).all()
                    rec[label]=dict(probs=q.tolist(),**measured)
                finally:handle.remove()
            rows.append(rec)
        write(out/(name+'.json'),rows)
        print('Steering',name,'elapsed',round(time.monotonic()-start,1),'max replay error',
              max(row['replay_error'] for row in rows),flush=True)
    write(out/'runtime.json',dict(revision=REV,device=torch.cuda.get_device_name(),duration_s=time.monotonic()-start,
                                  layer=LAYER,scale=scale,unadjusted_cosine=corr,control='null[0] orthogonalized to valence',
                                  positions=8,steps=list(range(2,13)),arms=['plus','minus'],selection_only=True))
    print('STEER_COMPLETE',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=ROOT/'runs/pilot')
    parser.add_argument('--out',type=Path,default=ROOT/'runs/steer')
    args=parser.parse_args()
    run(args.base,args.out)
