"""Meaningful scientific invariants, not mirrors of implementation."""
import unittest,inspect
import numpy as np
from depth_curve import apply_map,BinnedAbsoluteLoss,fit_curve
from focus_blur import render
from stereo_complete import complete,usable
from dev_core import legacy

class ScientificInvariants(unittest.TestCase):
    def test_guard_rejects_test_or_unknown_id_before_read(self):
        official=set(legacy.development_ids());other=next(i for i in range(1449) if i not in official)
        with self.assertRaises(AssertionError):legacy.assert_development([other])
        with self.assertRaises(AssertionError):legacy.assert_development([999999])
        legacy.assert_development([451])
    def test_cdf_loss_and_gradient_match_explicit_binned_samples(self):
        rng=np.random.default_rng(7);p=rng.uniform(.1,9,(5,80));g=rng.uniform(.2,8,(5,80));loss=BinnedAbsoluteLoss(p,g,bins=80)
        q=loss.centers*.94;actual,grad=loss.evaluate(q);b=np.clip(np.rint(p/(20/80)).astype(int),0,80)
        expected=np.mean(np.abs(np.clip(q[b],.001,10)-g)/g);self.assertAlmostEqual(actual,expected,places=10)
        j=12;eps=1e-6;hi=q.copy();lo=q.copy();hi[j]+=eps;lo[j]-=eps
        self.assertAlmostEqual(grad[j],(loss.evaluate(hi)[0]-loss.evaluate(lo)[0])/(2*eps),places=6)
    def test_curve_recovers_known_scaling_and_preserves_order(self):
        rng=np.random.default_rng(6);p=rng.uniform(.2,7,(12,500));g=p*.93
        model,info=fit_curve(p,g,[0,.75,1.5,3,5,10,20],tolerance=.03)
        q=apply_map(p.astype(np.float32),model);self.assertLess(np.mean(np.abs(q-g)/g),.002);self.assertTrue(info['feasible'])
        ordered=apply_map(np.linspace(.001,30,10000,dtype=np.float32)[None,:],model);self.assertTrue((np.diff(ordered)>=0).all())
    def test_renderer_constant_color_and_invalid_input(self):
        rgb=np.full((64,96,3),[.2,.4,.7],np.float32);d=np.linspace(.2,6,96,dtype=np.float32)[None,:].repeat(64,0)
        for c in [dict(sampling='old'),dict(sampling='g4',matte='shift',shift=.15),dict(sampling='g2',matte='foreground_boost',power=1.,strength=.5),dict(sampling='g2',matte='one_sided',width=.24,guided=True)]:
            self.assertLess(np.max(np.abs(render(rgb,d,2.,8,c)-rgb)),2e-5)
        with self.assertRaises(ValueError):render(rgb,d*0,2.,8)
    def test_renderer_known_foreground_and_background(self):
        yy,xx=np.indices((120,180));texture=((xx//3+yy//3)%2).astype(np.float32)
        image=np.repeat((texture*.6+.2)[...,None],3,2);depth=np.where(xx<90,1.,4.).astype(np.float32)
        q=render(image,depth,1.5,8,dict(sampling='g4',matte='shift',shift=.15))
        self.assertLess(np.mean(np.abs(q[:,10:70]-image[:,10:70])),.003)
        self.assertLess(q[:,120:170].std(),.03)
        self.assertLess(q[:,110:170].std(),image[:,110:170].std()/3)
    def test_stereo_original_values_invariant_and_degenerate_fallback(self):
        yy,xx=np.indices((64,80));relative=(xx/80+yy/64).astype(np.float32);d=relative*12+4;trusted=np.ones(d.shape,bool)
        holes=(xx>25)&(xx<45)&(yy>18)&(yy<45);d=d.astype(np.float32);d[holes]=-1;trusted[holes]=False
        calib=dict(doffs=3.,ndisp=64,focal_px=900,baseline=180);rgb=np.full((*d.shape,3),120,np.uint8)
        q,info=complete(rgb,d,relative,trusted,calib,dict(balance=.5,residual=dict(steps=12)))
        valid=usable(d,calib);self.assertTrue(np.array_equal(q[valid],d[valid]));self.assertTrue(usable(q,calib).all())
        q,info=complete(rgb,d,np.ones_like(relative),trusted,calib,dict(balance=.5));self.assertEqual(info['status'],'degenerate_relative');self.assertTrue(usable(q,calib).all())
        q,info=complete(rgb,np.full_like(d,-1),relative,np.zeros_like(trusted),calib,{})
        self.assertEqual(info['fallback'],'fixed_half_disparity_range');self.assertTrue(usable(q,calib).all())
    def test_runtime_interfaces_have_no_ground_truth(self):
        for func in [apply_map,render,complete]:self.assertNotIn('gt',inspect.signature(func).parameters)

if __name__=='__main__':unittest.main(verbosity=2)
