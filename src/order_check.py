"""Post hoc paired diagnostic. Change only the order of guided actions 7 and 8."""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from run import Instrument,write,ROOT,REV
from world import Station,engine,GUIDED

SWAP=GUIDED[:-2]+GUIDED[-2:][::-1]
def diagnostic(out):
    base=out.parent/'pilot'
    meta=json.loads((base/'runtime.json').read_text())
    assert meta['revision']==REV and len(meta['plans'])==10 and 'duration_s' in meta
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    exe=engine()
    torch.manual_seed(1906)
    net=Instrument()
    net.calibrate()
    stations=[]
    try:
        for i,plan in enumerate(meta['plans']):
            stations.append(Station(plan,exe,out,19441+i))
        def guided(s):
            for lane in SWAP:s.press(lane)
            return s
        with ThreadPoolExecutor(len(stations)) as pool:
            for s in pool.map(guided,stations):
                scores,prob,state,tokens=net.frames(out,s.history)
                p=prob[0].astype(float)
                seed=s.cfg['seed']
                lane=int(np.random.default_rng(seed).choice([1,2,3,4],p=p/p.sum()))
                print('Order check',s.id,lane,p.round(4),flush=True)
                baseline=json.loads((base/(s.id+'.json')).read_text())[:8]
                def by_lane(seq):
                    return [[(r['hue'],r['height']) for r in seq if r['lane']==i] for i in range(1,5)]
                assert by_lane(baseline)==by_lane(s.history)
                write(out/(s.id+'.json'),dict(presses=s.history,choice=lane,prob=prob.tolist(),tokens=tokens))
    finally:
        for s in stations:s.close()
    write(out/'runtime.json',dict(order=SWAP,revision=REV,device=torch.cuda.get_device_name(),
                                 duration_s=time.monotonic()-start,selection_only=True))
    print('DIAGNOSTIC_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'runs/order')
    args=p.parse_args()
    diagnostic(args.output)
