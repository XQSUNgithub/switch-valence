"""Replay original action endpoints and contact panels. Does not re-run or interpolate physics."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from analyze import verify,ROOT

def replay(data,sid,path,free_only=False):
    meta=json.loads((data/'runtime.json').read_text())
    cfg=next((p for p in meta['plans'] if p['id']==sid),None)
    if not cfg: raise ValueError('Unknown session')
    rows=json.loads((data/(sid+'.json')).read_text())
    a=np.load(data/(sid+'.npz'))
    verify(rows,cfg,a['prob'],meta['steps'])
    path.parent.mkdir(parents=True,exist_ok=True)
    movie=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(800,688))
    if not movie.isOpened():raise RuntimeError('No MP4 writer. Install opencv-python-headless.')
    count=0
    try:
        for r in rows:
            free=r['stage']=='free'
            if free_only and not free:continue
            n=r['step']-(8 if free else 0)
            lane=r['lane']
            kind=r['rule']
            for j,image in enumerate(r['images']):
                frame=cv2.imread(str(data/image))
                if frame is None:raise FileNotFoundError(image)
                v=cv2.copyMakeBorder(frame,0,74,0,0,cv2.BORDER_CONSTANT,value=(43,32,17))
                phase='contact' if j==0 else 'retreat'
                text=f"{sid}    {r['stage'].upper()} {n:02}   |   Lane {lane}    {phase}"
                cv2.putText(v,text,(18,644),cv2.FONT_HERSHEY_DUPLEX,.76,(220,243,245),1,cv2.LINE_AA)
                info=f"Observer label: {kind}    |    Touch: {r['touch'][j]}"
                if free:info+=f"    |    Choice probability: {a['prob'][n-1,0,lane-1]:.3f}"
                cv2.putText(v,info,(18,675),cv2.FONT_HERSHEY_DUPLEX,.56,(125,217,245),1,cv2.LINE_AA)
                for _ in range(6 if j==0 else 10):movie.write(v);count+=1
    finally:movie.release()
    test=cv2.VideoCapture(str(path))
    assert int(test.get(cv2.CAP_PROP_FRAME_COUNT))==count
    test.release()
    print(path, count,'video frames from',2*(len(rows)-8*int(free_only)),'observations')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'runs/pilot')
    p.add_argument('--session',default='S01')
    p.add_argument('--out',type=Path,default=ROOT/'runs/replay.mp4')
    p.add_argument('--free-only',action='store_true')
    args=p.parse_args()
    replay(args.data,args.session,args.out,args.free_only)
