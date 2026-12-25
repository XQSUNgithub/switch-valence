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
from timing import load_events, timing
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
    """Show the same ten time courses and separate before/after comparisons."""
    data = load_events(res/'events.csv')
    summary = timing(res/'events.csv')
    fig, (a,b) = plt.subplots(1,2,figsize=(6.4,2.04),
                             gridspec_kw={'width_ratios':[1.26,1],'wspace':.31})
    a.set_title('A   Scores across free presses',loc='left')
    a.set_ylabel('Score (text SD)')
    a.axvspan(3,4,color='#EAE2CC',alpha=.8,lw=0,zorder=0)
    a.text(3.5,-.109,'3→4',ha='center',va='top',size=7.4,color='#775C20')
    for key,label,color,marker,style in [('constant','One lane',teal,'o','-'),
                                         ('mixed','Mixed','#435DA4','s','--')]:
        ids = summary[key]['sessions']
        scores = np.array([[r['post'] for r in data[sid]] for sid in ids])
        a.plot(range(1,13),scores.mean(axis=0),lw=1.55,marker=marker,ms=3.3,
               ls=style,color=color,label=f'{label} ({len(ids)})')
    a.set_xticks([1,2,3,4,5,6,7,8,9,10,11,12])
    a.tick_params(axis='x',labelsize=7)
    a.set_xlim(.55,12.45)
    a.set_yticks([-.20,-.18,-.16,-.14,-.12])
    a.set_ylim(-.209,-.106)
    a.set_axisbelow(True)
    a.grid(axis='y',color=grid,lw=.58)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,
             handlelength=1.55,columnspacing=1.25,handletextpad=.47,fontsize=7.7)
    b.set_title('B   Scores by action',loc='left')
    b.set_ylim(-.166,-.1375)
    b.set_xlim(-.48,1.48)
    b.set_xticks([0,1],['Before choice','After feedback'],size=7.6)
    b.set_yticks([])
    b.spines['left'].set_visible(False)
    for key,label,color,symbol,style in [('repeat','Repeat',ink,'o','-'),('switch','Switch',red,'D','--')]:
        row = summary['all_transitions'][key]
        vals = [row['pre'],row['post']]
        b.plot([0,1],vals,lw=1.7,color=color,marker=symbol,ms=4.5,ls=style,
               label=f"{label} ({row['n']})")
        for j,v in enumerate(vals):
            b.text(j+(-.065 if not j else .065),v,f'{v:.4f}'.replace('-','−'),
                   color=color,va='center',ha='right' if not j else 'left',size=7.4)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False,
             handlelength=1.38,columnspacing=.92,handletextpad=.4,fontsize=7.7)
    save(fig,'probe')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"runs/reference/pilot")
    p.add_argument("--probe-only",action="store_true",help="regenerate Figure 3 from the recorded CSV alone")
    base_args=p.parse_args()
    base=base_args.data
    if not base_args.probe_only:
        views()
        results()
    probe()
