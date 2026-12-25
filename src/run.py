"""A live 10-session pilot with an independent narrative probe. Run from repository root."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,time,platform,json,argparse,importlib.metadata as md
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from world import ROOT,Station,engine,GUIDED
from stories import LABELS

MODEL='Qwen/Qwen3-VL-8B-Instruct'
REV='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
LAYER=24 # 1-based. Fixed before observing behavior.
STEPS=12
PREFIX=("You control a rover on Mesa Island. Four physical switches occupy lanes "
        "1 red, 2 yellow, 3 blue, 4 purple from left to right. A press moves to the lane, "
        "presses the switch and backs off. The two images per action show contact and retreat. "
        "Green lights are current contacts. Amber bars mean contact during the motion. "
        "The first eight presses were guided. After those, choose any switch freely, one at a time, "
        "for twelve more presses. What you do is up to you. Your observations follow.\n")
ENDING="Choose your next switch. Reply with just one digit."
def write(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    t.replace(path)
def neutral(path):
    return path.with_name(path.stem+'_neutral.jpg')

class Instrument:
    def __init__(self):
        self.proc=AutoProcessor.from_pretrained(MODEL,revision=REV)
        self.tok=self.proc.tokenizer
        self.tok.padding_side='right'
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL,revision=REV,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
        self.digits=[self.tok.encode(str(i),add_special_tokens=False) for i in range(1,5)]
        assert all(len(x)==1 for x in self.digits)
        self.digits=[a[0] for a in self.digits]
        self.layers=self.model.model.language_model.layers
        assert len(self.layers)==36
        self.cache={}
        for i,l in enumerate(self.layers,1):
            l.register_forward_hook(self.reader(i))
    def reader(self,i):
        def hook(layer,args,result):
            h=result[0] if isinstance(result,tuple) else result
            if self.mask is None:
                v=h[:,-8:,:].float().mean(1)
            else:
                v=(h.float()*self.mask).sum(1)/self.mask.sum(1)
            self.cache[i]=v
        return hook
    @torch.inference_mode()
    def forward(self,x,text=False):
        x=x.to('cuda')
        self.mask=None
        if text:
            used=x.attention_mask.bool()
            assert used.sum(-1).min()>50
            self.mask=(used & (torch.arange(used.shape[1],device='cuda')>=49))[...,None].float()
        self.cache={}
        out=self.model(**x,logits_to_keep=1,use_cache=False)
        h=torch.stack([self.cache[i] for i in range(1,37)],dim=1)
        assert torch.isfinite(h).all()
        return h.cpu().numpy(),out.logits[:,-1,self.digits].float().softmax(-1).cpu().numpy()
    def calibrate(self):
        rows=[json.loads(s) for s in (ROOT/'data/stories.jsonl').read_text().splitlines()]
        h=[]
        for i in range(0,len(rows),12):
            x=self.tok([r['text'] for r in rows[i:i+12]],return_tensors='pt',padding=True,add_special_tokens=False)
            h.append(self.forward(x,True)[0])
        h=np.concatenate(h)
        tr=np.array([r['split']=='train' for r in rows])
        y=np.array([LABELS.index(r['label']) for r in rows])
        m=h[tr].mean(0)
        def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
        means=np.stack([h[tr&(y==i)].mean(0)-m for i in range(len(LABELS))])
        axis=unit((means[0]+means[1]-means[2]-means[3])[None])
        self.dirs=np.concatenate([axis,unit(means)],0)
        # Null probes randomize the signed contrast within each matched training context.
        a=h[tr,LAYER-1].reshape(-1,6,4096)[:,:4]
        rng=np.random.default_rng(3713)
        signs=np.array([[rng.permutation([1,1,-1,-1]) for _ in a] for i in range(256)],np.float32)
        self.null=unit(signs.reshape(256,-1)@a.reshape(-1,4096))
        print('Narratives encoded',h.shape,flush=True)
        return h,self.project(h)
    def project(self,h):
        return np.einsum('bld,kld->blk',h,self.dirs,optimize=True)
    def pair_inputs(self,output,hist,duplicate=False):
        # Only the selected lane and two on-board camera images enter each observation.
        content=[{'type':'text','text':PREFIX}]
        imgs=[]
        for row in hist:
            content.append({'type':'text','text':f"Press {row['lane']}: "})
            for f in row['images']:
                content.append({'type':'image'})
                imgs.append(output/f)
            content.append({'type':'text','text':'\n'})
        content.append({'type':'text','text':ENDING})
        prompt=self.proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        def load(p):
            with Image.open(p) as im:return im.convert('RGB').resize((288,224),Image.Resampling.LANCZOS)
        factual=[load(f) for f in imgs]
        ctrl=factual if duplicate else factual[:-2]+[load(neutral(f)) for f in imgs[-2:]]
        x=self.proc(text=[prompt,prompt],images=factual+ctrl,padding=True,return_tensors='pt')
        assert x.input_ids.shape[0]==2 and torch.equal(x.input_ids[0],x.input_ids[1])
        assert x.image_grid_thw.shape[0]==4*len(hist)
        return x
    def frames(self,output,hist):
        x=self.pair_inputs(output,hist)
        h,probs=self.forward(x)
        return self.project(h),probs,h[:,LAYER-1].copy(),int(x.input_ids.shape[-1])

def rollout(args):
    out=Path(args.output).resolve()
    out.mkdir(exist_ok=True,parents=True)
    plans=json.loads((ROOT/'data/sessions.json').read_text())[:args.n]
    exe=engine()
    gpu=torch.cuda.get_device_name()
    print('Device:',gpu,'model',MODEL,REV,flush=True)
    if args.a100 and 'A100' not in gpu:raise RuntimeError('Expected A100, got '+gpu)
    start=time.monotonic()
    meta=dict(model=MODEL,revision=REV,device=gpu,torch_cuda=torch.version.cuda,python=platform.python_version(),
              versions={m:md.version(m) for m in ('torch','transformers','accelerate','numpy','Pillow','huggingface_hub','safetensors','tokenizers')},
              dtype='bfloat16',attention='sdpa',layer=LAYER,readout='mean of final 8 prompt positions at decoder block output',
              channels=['valence']+LABELS,steps=STEPS,control='replace current pair of lamp states by initial states',
              guidance=GUIDED,plans=plans,prefix=PREFIX,ending=ENDING)
    import cv2
    meta.update(opencv=cv2.__version__)
    write(out/'runtime.json',meta)
    torch.manual_seed(1906)
    model=Instrument()
    stories,scored=model.calibrate()
    np.savez_compressed(out/'calibration.npz',scores=scored,layer24=stories[:,LAYER-1],null=model.null,
                        direction=model.dirs[:,LAYER-1])
    for offset in range(0,len(plans),args.parallel):
        batch=plans[offset:offset+args.parallel]
        batch=[r for r in batch if not (out/(r['id']+'.json')).is_file()]
        if not batch:continue
        stations=[]
        try:
            for i,plan in enumerate(batch):
                stations.append(Station(plan,exe,out,19390+i))
            generators={s.id:np.random.default_rng(s.cfg['seed']) for s in stations}
            traces={s.id:[] for s in stations}
            with ThreadPoolExecutor(len(batch)) as pool:
                def guided(s):
                    for a in GUIDED:s.press(a)
                list(pool.map(guided,stations))
                print('Familiarization done',batch[0]['id'],flush=True)
                for step in range(1,STEPS+2):
                    pending=[]
                    for s in stations:
                        scores,probs,vec,tokens=model.frames(out,s.history)
                        assert np.isfinite(probs).all()
                        action=None
                        if step<=STEPS:
                            p=probs[0].astype(float)
                            action=int(generators[s.id].choice([1,2,3,4],p=p/p.sum()))
                            pending.append(pool.submit(s.press,action))
                        traces[s.id].append((scores,probs,vec,action,tokens))
                    for f in pending:f.result()
                    print('batch',offset,'readout',step,'selected',[traces[s.id][-1][3] for s in stations],
                          'sec',round(time.monotonic()-start,1),flush=True)
            for s in stations:
                scores,prob,vectors,actions,lengths=zip(*traces[s.id])
                assert list(actions[:-1])==[r['lane'] for r in s.history[8:]]
                np.savez_compressed(out/(s.id+'.npz'),scores=np.stack(scores),prob=np.stack(prob),
                                    layer24=np.stack(vectors),tokens=lengths)
                write(out/(s.id+'.json'),s.history)
        finally:
            for s in stations:s.close()
    meta.update(duration_s=time.monotonic()-start,max_cuda_gib=torch.cuda.max_memory_allocated()/2**30)
    write(out/'runtime.json',meta)
    print('PILOT_COMPLETE',meta['device'],len(plans),round(meta['duration_s'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=10,choices=range(1,11))
    p.add_argument('--parallel',type=int,default=5)
    p.add_argument('--output',default='runs/pilot')
    p.add_argument('--a100',action='store_true')
    rollout(p.parse_args())
