import subprocess
import unittest
import numpy as np
from scipy.optimize import check_grad
from tokenes_r.experiments.learning_curve.train import split, regularized, MAIN, FOUR
from tokenes_r.experiments.learning_curve.metrics import metrics
from tokenes_r.experiments.learning_curve.guard import specialize, CACHE


class CurveTests(unittest.TestCase):
    def test_nested(self):
        ds=np.r_[np.repeat(['a','b','c','d','frames'],200),np.repeat(['a','b','c','d'],250)]
        folds=np.r_[np.arange(1000)%5,np.full(1000,-1)]
        for four,sizes in [(True,FOUR),(False,MAIN)]:
            for seed in range(42,47):
                for i in range(5):
                    order,val=split(ds,folds,i,seed,four)
                    self.assertEqual(len(val),160 if four else 200)
                    self.assertTrue((folds[val]==i).all())
                    self.assertFalse(set(order)&set(val))
                    self.assertEqual(len(set(order)),sizes[-1])
                    base=640 if four else 800
                    self.assertTrue((order[:base]<1000).all())
                    self.assertTrue((order[base:]>=1000).all())
                    for n in sizes:
                        part=order[:n] if n<=base else order[base:n]
                        self.assertEqual(np.ptp(np.unique(ds[part],return_counts=True)[1]),0)

    def test_gradient(self):
        x=np.eye(4)
        y=np.arange(4)
        p=np.r_[np.ones(4),-2.,np.ones(6)]
        for scale in (.125,1,2.25):
            def fun(v):
                return regularized(v,x,y,np.eye(8)[y],scale)
            self.assertLess(check_grad(lambda v:fun(v)[0],lambda v:fun(v)[1],p),1e-5)

    def test_zero(self):
        z=np.zeros(4,int)
        m=metrics(z,z,np.arange(4),z,z)
        self.assertTrue(np.isnan(m['rho']))
        self.assertEqual(m['within_one'],.5)
        self.assertEqual(m['macro_f1'],.05)

    def test_guard(self):
        path=CACHE/'formal-reader-tfds-shared-001-ops/switch-gpu3.command.sh'
        if not path.exists():
            self.skipTest('local deployment only')
        text=specialize(path.read_text())
        check=text[text.index('  awk -F,',text.index('preflight()')):text.index('\n}',text.index('preflight()'))]
        for live,ok in [('1, 3000\n2, 3300\n3, 70430',True),('1, 3000\n3, 70430',True),
                        ('1, 3500\n2, 3400\n3, 70430',False),('1, 3000\n2, 3300\n3, 70430\n4, 1',True)]:
            result=subprocess.run(['bash','-c','other_pid=1,2; other_limit_mib=4096; live="$1"; '+check,'test',live])
            self.assertEqual(result.returncode==0,ok)

        functions=text[text.index('gpu_other_has_margin()'):text.index('wait_for_release()')]
        script=functions+"""
        set -eu
        reader_nvml=0
        launch_time=$SECONDS
        allocations() { printf '%s\\n' "$fixture"; }
        gpu_has_free() { (( free >= $1 )); }
        free=26000
        fixture=$'1, 3343\\n2, 2835\\n3, 49060'
        gpu_other_has_margin
        test "$reader_nvml" = 3
        fixture=$'2, 2835\\n3, 49035\\n4, 745'
        gpu_other_has_margin
        fixture=$'3, 49035'
        gpu_other_has_margin
        fixture=$'3, 49035\\n4, 6801'
        if gpu_other_has_margin; then exit 1; fi
        fixture=$'3, 49035'
        free=24500
        if gpu_other_has_margin; then exit 1; fi
        fixture=$'4, 49035'
        free=28000
        if gpu_other_has_margin; then exit 1; fi
        """
        subprocess.run(['bash','-c',script],check=True)
