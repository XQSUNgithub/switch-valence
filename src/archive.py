"""Pack the original measurements without upgrading or recoding the JPEGs."""
import argparse,hashlib,tarfile,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(d,dest):
    dest.mkdir(exist_ok=True,parents=True)
    info=json.loads((d/'runtime.json').read_text())
    names=[s['id'] for s in info['plans']]
    assert len(names)==10
    items={'scores':['runtime.json','calibration.npz']+[n+s for n in names for s in ('.json','.npz')]}
    for name in names:
        items[name]=[f'frames/{name}/{i:02}_{k}{z}.jpg' for i in range(1,21) for k in ['F','B'] for z in ['','_neutral']]
    # Include the paired guided-order diagnostic without conflating it with free trajectories.
    order=d.parent/'order'
    if (order/'runtime.json').exists():
        items['order']=['runtime.json']+[n+'.json' for n in names]
        for name in names:
            items['order_'+name]=[f'frames/{name}/{i:02}_{k}{z}.jpg' for i in range(1,9) for k in ['F','B'] for z in ['','_neutral']]
    def write(pair):
        part,files=pair
        target=dest/(part+'.tar.xz')
        with tarfile.open(target,'w:xz',preset=3) as archive:
            for rel in files:
                file=(order if part.startswith('order') else d)/rel
                entry=tarfile.TarInfo(rel)
                entry.size=file.stat().st_size
                with file.open('rb') as f:archive.addfile(entry,f)
        print(target.name,target.stat().st_size)
        return (target.name,digest(target))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        hashes=dict(pool.map(write,items.items()))
    (dest/'sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
def unpack(src,d,scores=False):
    for name,h in json.loads((src/'sha256.json').read_text()).items():
        if scores and name not in ['scores.tar.xz','order.tar.xz']:continue
        folder=d.parent/'order' if name.startswith('order') else d
        archive=src/name
        if digest(archive)!=h:raise ValueError('Checksum mismatch: '+name)
        with tarfile.open(archive,'r:xz') as a:
            for member in a:
                target=(folder/member.name).resolve()
                if not member.isfile() or folder.resolve() not in target.parents:
                    raise ValueError('Unexpected tar member')
                target.parent.mkdir(exist_ok=True,parents=True)
                with a.extractfile(member) as r,target.open('wb') as w:shutil.copyfileobj(r,w)
    print('Unpacked',d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'runs/pilot')
    p.add_argument('--archives',type=Path,default=ROOT/'data/recorded')
    p.add_argument('--pack',action='store_true')
    p.add_argument('--scores-only',action='store_true')
    a=p.parse_args()
    if a.pack:pack(a.data,a.archives)
    else:unpack(a.archives,a.data,a.scores_only)
