"""Describe timing using the saved block-24 event CSV only (Python standard library).

Keep the original transition labels and histories. Omitting t excludes the single
difference s[t]-s[t-1] in each mixed session. No rows are joined across a gap.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MEASURES = ('pre', 'post', 'delta')


def load_events(path):
    groups = defaultdict(list)
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            groups[row['session']].append(dict(
                t=int(row['choice']), lane=int(row['lane']),
                kind={'': 'first', '1': 'repeat', '0': 'switch'}[row['repeat']],
                **{k: float(row[k]) for k in MEASURES}))
    for sid, rows in groups.items():
        rows.sort(key=lambda r: r['t'])
        assert [r['t'] for r in rows] == list(range(1, 13)), sid
        assert rows[0]['kind'] == 'first'
        for left, right in zip(rows, rows[1:]):
            assert (right['kind'] == 'repeat') == (right['lane'] == left['lane'])
            assert right['kind'] in ('repeat', 'switch')
            assert math.isclose(left['post'], right['pre'], abs_tol=1e-8)
            assert math.isclose(right['post'] - right['pre'], right['delta'], abs_tol=1e-8)
    return dict(sorted(groups.items()))


def endpoints(group):
    first = [rows[0]['post'] for rows in group.values()]
    last = [rows[-1]['post'] for rows in group.values()]
    fourth = [rows[3] for rows in group.values()]
    return dict(sessions=list(group), mean_start=mean(first), mean_end=mean(last),
                mean_change=mean(b-a for a, b in zip(first, last)),
                ending_higher=sum(b > a for a, b in zip(first, last)),
                step4_mean=mean(r['delta'] for r in fourth),
                step4_rises=sum(r['delta'] > 0 for r in fourth),
                step4_switches=sum(r['kind'] == 'switch' for r in fourth))


def paired(group, omit=None):
    """Compute each event-type mean within a session, then weight sessions equally."""
    sessions = {}
    for sid, rows in group.items():
        session = {}
        for kind in ('repeat', 'switch'):
            subset = [r for r in rows[1:] if r['kind'] == kind and r['t'] != omit]
            if not subset:
                raise ValueError(f'{sid} lacks a {kind} for the requested comparison')
            session[kind] = dict(n=len(subset), **{k: mean(r[k] for r in subset) for k in MEASURES})
        session['contrast'] = session['repeat']['delta'] - session['switch']['delta']
        sessions[sid] = session
    result = {}
    for kind in ('repeat', 'switch'):
        rows = [s[kind] for s in sessions.values()]
        result[kind] = dict(n=sum(r['n'] for r in rows),
                            **{k: mean(r[k] for r in rows) for k in MEASURES})
    diff = {k: result['repeat'][k] - result['switch'][k] for k in MEASURES}
    assert math.isclose(diff['post'] - diff['pre'], diff['delta'], abs_tol=1e-8)
    assert math.isclose(diff['delta'], mean(s['contrast'] for s in sessions.values()), abs_tol=1e-8)
    return dict(**result, repeat_minus_switch=diff, by_session=sessions)


def timing(events_path):
    data = load_events(events_path)
    constant = {s: rs for s, rs in data.items() if len({r['lane'] for r in rs}) == 1}
    mixed = {s: rs for s, rs in data.items() if {r['kind'] for r in rs[1:]} == {'repeat','switch'}}
    if not constant or not mixed:
        raise ValueError('This comparison requires both constant and mixed sessions.')
    base = paired(mixed)
    minus4 = paired(mixed, omit=4)
    original = base['repeat_minus_switch']['delta']
    reduced = minus4['repeat_minus_switch']['delta']
    return dict(source='events.csv', units='signed training-text SD',
                constant=endpoints(constant), mixed=endpoints(mixed),
                step4_by_session={s: rows[3] for s, rows in data.items()},
                all_transitions=base, omit_step4_post_hoc=minus4,
                magnitude_reduction_percent=100*(1-abs(reduced/original)) if original else None)


def write_timing(out):
    summary = timing(out/'events.csv')
    (out/'timing.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    for group in ('constant', 'mixed'):
        g = summary[group]
        print(f"{group}: last minus first {g['mean_change']:+.5f}, press 4 change {g['step4_mean']:+.5f}")
    for name in ('all_transitions', 'omit_step4_post_hoc'):
        r = summary[name]
        d = r['repeat_minus_switch']
        print(f"{name}: {r['repeat']['n']} repeats, {r['switch']['n']} switches. "
              f"Pre {d['pre']:+.5f}, post {d['post']:+.5f}, difference in changes {d['delta']:+.5f}")
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'results', help='folder containing events.csv')
    write_timing(p.parse_args().out)
