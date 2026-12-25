"""Descriptive changes for constant-choice runs, omitted from within-session contrasts."""
from analyze import ROOT,stat,write_csv
import argparse,csv,json
import numpy as np

def summarize(out):
    with (out/'events.csv').open() as f:
        ev=list(csv.DictReader(f))
    streaks=[]
    eligible=[]
    for sid in sorted({r['session'] for r in ev}):
        rows=[r for r in ev if r['session']==sid]
        assert len(rows)==12
        scores=np.array([float(r['post']) for r in rows])
        is_repeat=np.array([int(r['repeat']) for r in rows[1:]],bool)
        assert np.allclose(np.diff(scores),[float(r['delta']) for r in rows[1:]])
        if not is_repeat.all():
            if is_repeat.any():eligible.append(sid)
            continue
        delta=np.diff(scores)
        streaks.append(dict(session=sid,lane=rows[0]['lane'],rule=rows[0]['rule'],
                            start=scores[0],end=scores[-1],change=scores[-1]-scores[0],
                            slope=np.polyfit(np.arange(1,13),scores,1)[0],
                            increases=int((delta>0).sum()),decreases=int((delta<0).sum()),
                            **{f't{j+1}':x for j,x in enumerate(scores)}))
    res={'n':len(streaks),'mixed':eligible}
    if streaks:
        write_csv(out/'streaks.csv',streaks)
        res.update({k:stat([x[k] for x in streaks]) for k in ['start','end','change','slope']})
        res.update(n_endpoint_increase=sum(int(r['change']>0) for r in streaks),
                   n_monotone=sum(int(r['decreases']==0) for r in streaks),
                   n_up=sum(r['increases'] for r in streaks),n_down=sum(r['decreases'] for r in streaks))
    with (out/'sessions.csv').open() as f:
        sess=[r for r in csv.DictReader(f) if r['session'] in eligible]
    res['mixed_repeats']=sum(int(r['repeats']) for r in sess)
    res['mixed_switches']=sum(int(r['n'])-int(r['repeats']) for r in sess)
    for key in ['repeat_delta','switch_delta','delta_diff']:
        res['mixed_'+key]=stat([float(r[key]) for r in sess])
    if len(sess)>1:
        res['leave_one_out']={r['session']:float(np.mean([float(k['delta_diff']) for k in sess if k!=r])) for r in sess}
    (out/'streaks.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(json.dumps(res,indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=lambda x:ROOT/x,default=ROOT/'results')
    summarize(p.parse_args().out)
