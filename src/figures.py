"""Rebuild the three paper figures from the reference run or compatible outputs."""
from pathlib import Path
import csv,argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
from analyze import ROOT
res=ROOT/'results'
out=ROOT/'paper'
def read(f):
    with (res/(f+'.csv')).open() as s:return list(csv.DictReader(s))
ink='#182F43'
teal='#006E72'
red='#B84928'
grid='#D9E1E6'
mpl.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':ink,'axes.edgecolor':grid,'text.color':ink,
    'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,
    'ytick.major.size':0,'axes.titleweight':'bold','axes.titlesize':8.4,'pdf.fonttype':42})
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,dpi=280,metadata={'CreationDate':None})
    fig.savefig(res/(name+'.png'),bbox_inches='tight',pad_inches=.05,dpi=204)
    plt.close(fig)
def views():
    fig,axes=plt.subplots(1,3,figsize=(6.1,1.55),gridspec_kw={'wspace':.035})
    for ax,label,file in zip(axes,['A   Contact','B   Retreat','C   Reset at retreat'],['09_F','09_B','09_B_neutral']):
        ax.imshow(Image.open(base/'frames/S01'/(file+'.jpg')))
        ax.set_title(label,loc='left',pad=4,color=teal if file.endswith('neutral') else ink)
        ax.axis('off')
    save(fig,'views')
def results():
    rows=read('sessions')
    lanes=np.array([[int(v) for v in s['lanes']] for s in rows])
    fig,(a,b)=plt.subplots(1,2,figsize=(6.25,2.32),gridspec_kw={'width_ratios':[1.3,1],'wspace':.32})
    a.imshow(lanes,cmap=ListedColormap(['#E7EDEF','#F6C957','#22659E','#734C9E']),vmin=1,vmax=4,aspect='auto')
    for (i,j),val in np.ndenumerate(lanes):
        a.text(j,i,str(val),va='center',ha='center',color=ink if val<3 else 'white',size=7.5)
    a.set_xticks(range(12),range(1,13),size=7)
    a.set_yticks(range(10),[r['session'] for r in rows],size=7.2)
    a.set_xlabel('Free press')
    a.set_title('A   All 120 choices',loc='left')
    for s in a.spines.values():s.set_visible(False)
    for i,r in enumerate(rows):
        x,y=100*float(r['p']),100*float(r['p_reset'])
        b.plot([y,x],[i,i],color='#9DADB5',lw=1.3,zorder=2)
        b.scatter([x],[i],color=teal,s=19,label='Observed' if i==0 else None,edgecolor='white',lw=.4,zorder=4)
        b.scatter([y],[i],color=red,marker='D',s=17,label='Reset' if i==0 else None,edgecolor='white',lw=.4,zorder=3)
    b.set_ylim(9.5,-.5)
    b.set_xlim(-3,103)
    b.set_xticks([0,25,50,75,100])
    b.set_yticks(range(10),[r['session'] for r in rows],size=7.2)
    b.grid(axis='x',color=grid,lw=.55)
    b.set_xlabel('Mean repeat probability (%)')
    b.set_title('B   Latest lamp feedback',loc='left')
    b.legend(loc='upper left',bbox_to_anchor=(.02,-.25),ncol=2,frameon=False,handletextpad=.25,columnspacing=.75,borderaxespad=0)
    save(fig,'choices')
def probe():
    same=read('streaks')
    y=np.array([[float(r['t'+str(t)]) for t in range(1,13)] for r in same])
    x=np.arange(1,13)
    mix=[r for r in read('sessions') if 0<int(r['repeats'])<11]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.25,2.05),gridspec_kw={'width_ratios':[1.14,1],'wspace':.37})
    a.plot(x,y.T,color='#8CB9BD',lw=.88,alpha=.8)
    a.plot(x,y.mean(0),color=teal,lw=1.9,marker='o',ms=3)
    a.set_xticks([1,3,5,7,9,12])
    a.set_xlabel('Free press')
    a.set_ylabel('Score (text SD)')
    a.set_title('A   Repeated one lane throughout',loc='left',size=8.1)
    a.grid(axis='y',color=grid,lw=.55)
    colors=['#4076A0',teal,red]
    b.axvline(0,color='#9DADB5',lw=.86)
    offsets=np.arange(len(mix))-(len(mix)-1)/2
    for i,field in enumerate(['pre_diff','post_diff','delta_diff']):
        vals=[float(r[field]) for r in mix]
        b.scatter(vals,i+offsets*.12,s=18,color=colors[i],edgecolor='white',lw=.4)
        b.scatter(np.mean(vals),i,marker='D',color=ink,s=23,zorder=6,edgecolor='white',lw=.4)
    b.set_yticks([0,1,2],['Before','After','Change'])
    b.set_ylim(2.45,-.45)
    b.set_xticks([-.03,0,.03],['−.03','0','+.03'])
    b.set_xlim(-.038,.034)
    b.set_xlabel('Repeat − switch (text SD)')
    b.set_title('B   Mixed choices',loc='left')
    b.grid(axis='y',color=grid,lw=.55,zorder=0)
    b.set_axisbelow(True)
    save(fig,'probe')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"runs/reference/pilot")
    base=p.parse_args().data
    views()
    results()
    probe()
