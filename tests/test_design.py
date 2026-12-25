import unittest,json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analyze import diff,stat,perm_expected,auc
from stories import stories
class Checks(unittest.TestCase):
    def test_split(self):
        rows=[json.loads(l) for l in (ROOT/'data/stories.jsonl').read_text().splitlines()]
        self.assertEqual(rows,list(stories()))
        train=[r for r in rows if r['split']=='train']
        test=[r for r in rows if r['split']=='test']
        self.assertEqual((len(train),len(test)),(96,48))
        for k in ['topic','ending']:
            self.assertFalse(set(r[k] for r in train)&set(r[k] for r in test))
    def test_plans(self):
        plans=json.loads((ROOT/'data/sessions.json').read_text())
        self.assertEqual(len({r['seed'] for r in plans}),10)
        for row in plans:
            self.assertEqual(sorted(row['rules']),[1,2,3,4])
            self.assertTrue(len(row['coins'])>=14)
        for lane in range(4):
            self.assertTrue(all(2<=n<=3 for n in np.bincount([p['rules'][lane] for p in plans])[1:]))
    def test_estimators(self):
        self.assertAlmostEqual(perm_expected([1,2,1]),1/3)
        self.assertEqual(perm_expected([1,1,1]),1)
        self.assertEqual(perm_expected([1,2,3]),0)
        self.assertEqual(auc(np.array([1.]),np.array([1.])),.5)
        self.assertEqual(diff(np.array([1,4,2]),np.array([False,True,False])),2.5)
        self.assertTrue(np.isnan(diff(np.array([1,2]),np.array([False,False]))))
        self.assertEqual(stat([float('nan'),1.])['n'],1)
if __name__=='__main__':unittest.main()
