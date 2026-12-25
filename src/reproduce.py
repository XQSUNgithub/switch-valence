"""Build both report tables from archived data and check the released reference numbers."""
import argparse,json
from pathlib import Path
import numpy as np
from analyze import ROOT,analyze
from archive import unpack
from order_analysis import order_analysis
from streaks import summarize

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,default=ROOT/'runs/reference',help='dedicated directory for extracted reference data')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--all-images',action='store_true',help='also extract archived frames for replay')
    args=p.parse_args()
    root=args.runs.resolve()
    out=args.out.resolve()
    unpack(ROOT/'data/recorded',root/'pilot',scores=not args.all_images)
    analyze(root/'pilot',out)
    order_analysis(root,out)
    summarize(out)
    main=json.loads((out/'summary.json').read_text())
    check=json.loads((out/'order.json').read_text())
    streak=json.loads((out/'streaks.json').read_text())
    assert [main[k] for k in ('contacts','free','nrepeat','transitions')]==[200,120,92,110]
    assert main['lane_counts']==[104,3,8,5]
    assert main['calibration']['correct']==32 and main['contrast_null']['abs_ge']==117
    assert check['original']==[10,0,0,0] and check['swapped']==[7,0,3,0]
    assert streak['mixed']==['S01','S05','S09'] and streak['n_endpoint_increase']==7
    assert (streak['n_up'],streak['n_down'])==(42,35)
    assert np.isclose(streak['change']['mean'],.0495140762)
    for k,v in dict(rate=.8363636364,perm=.8166666667,p=.8500914156,p_reset=.3505226831,
                    pre_diff=.0174205249,post_diff=-.002721588,delta_diff=-.020142113).items():
        assert np.isclose(main[k]['mean'],v),k
    print('\nTable 1 (% or percentage points)')
    for k in ['perm','rate','excess','p','p_reset','p_diff']:
        print(f"{k:12s} {100*main[k]['mean']:7.2f}  [{100*main[k]['lo']:.2f}, {100*main[k]['hi']:.2f}]")
    print('\nTable 2 (training-text SD)')
    for k in ['mixed_repeat_delta','mixed_switch_delta','mixed_delta_diff']:
        print(f"{k:23s} {streak[k]['mean']:+.4f}")
    print('Reference checks passed. See',out)
if __name__=='__main__':main()
