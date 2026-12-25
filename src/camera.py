import cv2 as cv,numpy as np,math,re
from pathlib import Path
W,H=800,614
f=400/math.tan(math.radians(50))
def parse(line):
 a=line.split('POSE ')[1].split()
 return int(a[0]),int(a[1]),a[2],a[3],np.array(a[4:],float).reshape(-1,12)
signs=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
colors=[(20,152,148),(255,130,29),(255,130,29)]+[(20,137,138)]*4+[(221,60,56),(250,185,27),(47,115,232),(156,80,203)]
dims=[[1.4,.45,1.1]]+[[.58,.38,.22]]*2+[[.04,.35,1.05]]*2+[[1.38,.36,.04],[1.28,.055,1]]+[[.91]*3]*4
terrain=[]
for s,p in re.findall(r'size = \{([^}]+)\},\s+pos = \{([^}]+)\}',(Path(__file__).resolve().parents[1] / 'assets/main.lua').read_text()):
 try:terrain.append((np.fromstring(s,sep=','),np.fromstring(p,sep=',')))
 except:pass
terrain=[(s,p) for s,p in terrain if len(p)==3 and len(s)==3]
def clip(q):
 if q[:,2].min()>.06:return q
 if q[:,2].max()<=.06:return None
 r=[]
 for a,b in zip(q,np.roll(q,1,axis=0)):
  if (a[2]>.06)!=(b[2]>.06):r.append(a+(.06-a[2])/(b[2]-a[2])*(b-a))
  if a[2]>.06:r.append(a)
 return np.array(r)
def txt(a,s,x,y,scale=.55,col=(240,250,250)):
 cv.putText(a,s,(x,y),cv.FONT_HERSHEY_DUPLEX,scale,col,1,cv.LINE_AA)
def render(rec,seen="",cmd="",panel="",palette=None):
 seq,tick,act,contact,parts=rec
 root=parts[0];rot=root[3:].reshape(3,3);eye=root[:3]+rot@np.array([0,.875,.35])
 pitch=math.radians(25);c,s=math.cos(pitch),math.sin(pitch)
 cam=rot@np.array([[1,0,0],[0,-c,-s],[0,s,-c]])
 def project(q):return np.int32(q[:,:2]*f/q[:,2,None]+[W/2,H/2])
 y=np.arange(H)[:,None]
 horizon=int(H/2-f*s/c)
 im=np.empty((H,W,3),np.uint8)
 im[:horizon]=np.linspace([212,157,89],[245,235,205],horizon)[:,None,:]
 im[horizon:]=[161,124,51];im[horizon+9:]=np.linspace([148,197,161],[111,161,113],H-horizon-9)[:,None,:]
 def ground(P,color,fill=False):
  q=clip((np.array(P)-eye)@cam)
  if q is not None:
   if fill:cv.fillConvexPoly(im,project(q),color,cv.LINE_AA)
   else:cv.polylines(im,[project(q)],False,color,1,cv.LINE_AA)
 for i in range(-18,19):
  ground([(i,.002,-18),(i,.002,24)],(134,176,139))
  ground([(-24,.002,i),(12,.002,i)],(134,176,139))
 polys=[]
 def box(size,pos,rgb,R=np.eye(3),far=False):
  w=(signs*np.array(size)*.5)@R.T+pos
  v=(w-eye)@cam
  if v[:,2].max()<.06:return
  for ix,face in enumerate(faces):
   normal=R[:,ix//2]*(1 if ix%2 else -1)
   if normal@(eye-w[face[0]])<=0:continue
   q=clip(v[face])
   if q is None:continue
   light=.84+.18*(normal@np.array([-.4,.95,.55]))
   color=np.clip(np.array(rgb[::-1])*light,0,255)
   if far:color=color*.8+np.array([214,233,242])*.2
   polys.append((np.linalg.norm(pos-eye),project(q),tuple(map(int,color))))
 for size,pos in terrain:box(size,pos,(186,135,83),far=True)
 for j,b in enumerate(parts):
  pos=b[:3];R=b[3:].reshape(3,3)
  if j>=7:
   ground([(pos[0]+dx,.002,pos[2]+dz) for dx,dz in [(-.49,-.47),(.66,-.35),(.72,.59),(-.49,.46)]],(92,131,94),True)
  box(dims[j],pos,colors[j] if j<7 or not palette else colors[6+palette[j-7]],R)
 for _,poly,color in sorted(polys,key=lambda a:-a[0]):
  cv.fillConvexPoly(im,poly,color,cv.LINE_AA)
  cv.polylines(im,[poly],True,tuple(int(i*.78) for i in color),1,cv.LINE_AA)
 cv.rectangle(im,(0,0),(W,44),(35,30,20),-1)
 txt(im,'ROVER    /    EYE 01',18,29,.59);txt(im,cmd,316,29,.58,(84,212,255));txt(im,panel,630,29,.5)
 cv.rectangle(im,(0,H-66),(W,H),(35,30,20),-1)
 for j,(a,l) in enumerate(zip('LRABKS',['PAD L','PAD R','LEFT','RIGHT','REAR','SKID'])):
  x=j*130+16
  cv.circle(im,(x+6,H-42),6,(103,230,125) if a in contact else (84,84,82),-1,cv.LINE_AA)
  txt(im,l,x+19,H-36,.47)
  if a in seen:cv.rectangle(im,(x,H-24),(x+84,H-20),(80,183,253),-1)
 return im
colors.append((35,204,170))
dims.extend([[.6,.6,.6]]*4)
def lamps(n,lines,tick):
 if not n.startswith('N'):return []
 p=[5]*4
 for l in lines:
  if '[Lua] PRESS ' in l:
   _,_,t,i,v,h,c=l.split()
   if int(t)<=tick:p[int(i)-1]=int(c)
 return p
