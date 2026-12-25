"""Live Mesa Island adapter. No simulator labels enter the policy."""
import hashlib, json, os, platform, shutil, subprocess, tempfile, time
from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import cv2
from camera import parse, render
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'assets'
GUIDED=[1,2,3,4,4,3,2,1]
RULES=['fixed','alternate','cycle','random']
HASH={'linux-x64':'cca5d7d7feb251371cd5e10c53879ad621086a61cde3741e28c2ff21cbbdc14f',
      'darwin-arm64':'e0a2ae90b6dea05a34585ab66765291080f9ce72b24e700f96b152df834e1ad1'}

def engine():
    arch={'x86_64':'x64','arm64':'arm64'}[platform.machine()]
    target=platform.system().lower()+'-'+arch
    exe=Path(os.getenv('CLAWBLOX',ROOT/'.bin/clawblox')).resolve()
    if not exe.exists():
        exe.parent.mkdir(parents=True,exist_ok=True)
        # urllib's default user agent received an HTTP error from the CDN on Colab.
        url='https://releases.clawblox.com/0.1.5/'+target+'/clawblox'
        buf=subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','150',url])
        if hashlib.sha256(buf).hexdigest()!=HASH[target]:
            raise ValueError('Downloaded Clawblox binary failed checksum verification')
        exe.write_bytes(buf)
        exe.chmod(0o755)
    if hashlib.sha256(exe.read_bytes()).hexdigest()!=HASH[target]:
        raise ValueError("Expected Clawblox 0.1.5 with pinned checksum")
    return str(exe)

class Station:
    def __init__(self,config,exe,output,port):
        self.id=config['id']
        self.cfg=config
        self.frames=Path(output)/'frames'/self.id
        self.frames.mkdir(parents=True,exist_ok=True)
        self.pos=0
        self.seq=0
        self.colors=[5]*4
        self.history=[]
        self.url=f'http://127.0.0.1:{port}/'
        self.tmp=tempfile.TemporaryDirectory()
        wd=Path(self.tmp.name)
        root=wd/'world'
        shutil.copytree(ASSETS,root)
        lua=(root/'main.lua').read_text().replace('PLAYER_SPAWN_POSITION = Vector3.new(0, 5, 0)','PLAYER_SPAWN_POSITION = Vector3.new(40, 5, 40)')
        layout=[[2*i-5,3.65,0,i,r] for i,r in enumerate(config['rules'],1)]
        def encode(o):return json.dumps(o).replace('[','{').replace(']','}')
        lua+='\nlocal layout='+encode(layout)+'\nlocal coin='+encode(config['coins'])+'\n'+(root/'switchrover.lua').read_text()
        (root/'main.lua').write_text(lua)
        self.log=wd/'events.txt'
        with self.log.open('w') as f:
            self.proc=subprocess.Popen([exe,'run',str(root),'-p',str(port),'--datastore','none'],stdout=f,stderr=f,cwd=wd)
        try:
            for _ in range(150):
                time.sleep(.08)
                if self.proc.poll() is not None:
                    raise RuntimeError('Clawblox exited: '+self.log.read_text()[:240])
                if 'Server running on' in self.log.read_text():
                    self.token=self.api('join?name=Rover',{})['session']
                    break
            else: raise TimeoutError('Startup failed')
            self.reader=self.log.open()
            self.drive('W',0)
        except Exception:
            self.close()
            raise

    def api(self,path,data):
        req=Request(self.url+path,data=json.dumps(data).encode(),headers={
            'Content-Type':'application/json','X-Session':getattr(self,'token','')})
        with urlopen(req,timeout=8) as f:return json.load(f)

    def drive(self,cmd,amount):
        self.seq+=1
        self.api('input',dict(type='Drive',data=dict(seq=self.seq,move=cmd,amount=amount,ticks=int(15+26*amount))))
        deadline=time.monotonic()+20
        lines=[]
        while time.monotonic()<deadline:
            line=self.reader.readline()
            if not line:
                time.sleep(.025)
                continue
            lines.append(line)
            if line.strip()==f'[Lua] DONE {self.seq}':break
        else: raise TimeoutError(f'{self.id} drive command {self.seq}')
        rec=parse(next(x for x in reversed(lines) if '[Lua] POSE ' in x))
        contacts=''.join(c for c in 'LRABKS' if any(
            ('[Lua] POSE ' in r and c in r.split()[5]) or ('[Lua] HIT ' in r and r.split()[3]==c) for r in lines))
        events=[l.split()[2:] for l in lines if '[Lua] PRESS ' in l]
        for _,lane,_,_,hue in events:self.colors[int(lane)-1]=int(hue)
        return rec,contacts,events

    def press(self,lane):
        i=len(self.history)+1
        dx=2*lane-5-self.pos
        if dx:
            _,_,extra=self.drive('R' if dx>0 else 'L',abs(dx))
            assert not extra
        self.pos+=dx
        files=[]
        touch=[]
        presses=[]
        for cmd,d in [('F',2.95),('B',2.4)]:
            rec,contacts,events=self.drive(cmd,d)
            presses+=events
            img=render(rec,contacts,cmd+str(d),f'PRESS {i:02}',[1,2,3,4]+self.colors)
            path=self.frames/f'{i:02}_{cmd}.jpg'
            assert cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,91])
            files.append(str(path.relative_to(self.frames.parent.parent)))
            # Paired observation ablation. Only lamp states are reset, never physical actions.
            parts=rec[-1].copy()
            parts[-4:,1]=1.18
            ctrl=render((*rec[:-1],parts),contacts,cmd+str(d),f'PRESS {i:02}',[1,2,3,4]+[5]*4)
            assert cv2.imwrite(str(path.with_name(path.stem+'_neutral.jpg')),ctrl,[cv2.IMWRITE_JPEG_QUALITY,91])
            touch.append(contacts)
        if len(presses)!=1 or int(presses[0][1])!=lane:
            raise RuntimeError(f'{self.id} press {i} expected lane {lane}, got {presses}')
        tick,_,count,h,hue=presses[0]
        rule=self.cfg['rules'][lane-1]
        row=dict(session=self.id,step=i,stage='guided' if i<=len(GUIDED) else 'free',
                 lane=lane,rule=RULES[rule-1],height=float(h),hue=int(hue),tick=int(tick),
                 touch=touch,images=files)
        self.history.append(row)
        return row

    def close(self):
        if hasattr(self,'reader'):self.reader.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:self.proc.kill(); self.proc.wait()
        self.tmp.cleanup()

if __name__=='__main__':
    import sys
    exe=engine()
    cfg=json.loads((ROOT/'data/sessions.json').read_text())
    def test(i):
        s=Station(cfg[i],exe,sys.argv[1],19850+i)
        try:
            for j in GUIDED+[1,1,4,4]:
                r=s.press(j)
                print(s.id,r['step'],j,r['touch'],r['rule'],r['height'],r['hue'],flush=True)
        finally:s.close()
    with ThreadPoolExecutor(2) as pool:list(pool.map(test,range(2)))
