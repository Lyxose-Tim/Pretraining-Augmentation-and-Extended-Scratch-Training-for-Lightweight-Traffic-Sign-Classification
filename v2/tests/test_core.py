"""Regression checks for registered training and inference invariants."""
import ast
import copy
import json
from pathlib import Path
import random
import unittest
import numpy as np
import torch
from PIL import Image
from v2.common import ROOT,load_config,matrix_rows
from v2.data import image_transform
from v2.models import ARCHS,build_model
from v2.train import lr_at
from v2.matrix import resolve
from v2.stats import holm,seed_test
from v2.evaluate import guard

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg=load_config(ROOT/'configs/v2/base.yaml')
    def test_T1_backbone_shapes(self):
        for arch in ARCHS:
            with self.subTest(arch=arch):
                model=build_model(arch,False,43).eval()
                with torch.inference_mode():self.assertEqual(tuple(model(torch.zeros(2,3,128,128)).shape),(2,43))
    def test_T2_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in build_model('mobilenet_v3_small',False,43).parameters()),1561931)
    def test_T5_lr_schedule(self):
        n=510;cfg=copy.deepcopy(self.cfg)
        self.assertEqual(lr_at(cfg,n-1,n),cfg['lr'])
        self.assertLess(lr_at(cfg,cfg['epochs']*n-1,n),cfg['lr']*.001)
        cfg['schedule']='constant';cfg['warmup_epochs']=0
        self.assertTrue(all(lr_at(cfg,t,n)==cfg['lr'] for t in range(cfg['epochs']*n)))
    def test_T6_pilot_guard(self):
        for rid in ('P_S1_const_lr3e-4_s101','PB_resnet18_lr3e-4_s101','PM_FULL_s101','SMOKE_A'):
            with self.assertRaisesRegex(RuntimeError,'Pilot and smoke'):guard(rid)
    def test_pilot_matrix_resolution(self):
        configs=[resolve(r) for r in matrix_rows() if r['step_id']=='S2.1']
        self.assertEqual(len(configs),8)
        self.assertEqual(sorted({c['lr'] for c in configs}),[.0003,.001,.002])
    def test_F06_explicit_paths(self):
        rows=[r for r in matrix_rows() if r['exp_id'] in ('E13','E17') and r['kind']=='train']
        self.assertEqual(len(rows),40)
        for row in rows:
            self.assertIn(';train_manifest=data/manifests_v2/',row['config_diff'])
            self.assertIn(';val_manifest=null',row['config_diff'])
            self.assertIn(';test_manifest=data/manifests_v2/',row['config_diff'])
    def test_v1_transform_equivalence(self):
        # Build the original transform from its class using a training manifest only.
        from datasets.gtsrb import GTSRB
        cfg=copy.deepcopy(self.cfg);old=copy.deepcopy(cfg)
        old['input_size']=[128,128];old['translate_fraction']=[.05,.05]
        legacy=GTSRB(ROOT/'data/manifests/train.csv',old,True).tf
        current=image_transform(cfg,True)
        image=Image.fromarray(np.arange(31*47*3,dtype=np.uint8).reshape(31,47,3))
        torch.manual_seed(101);a=legacy(image)
        torch.manual_seed(101);b=current(image)
        self.assertTrue(torch.equal(a,b))
    def test_holm_known_vector(self):
        rows=[{'family':'primary','p_raw':v} for v in [.01,.04,.03,.2]]
        holm(rows)
        self.assertEqual([round(r['p_holm'],8) for r in rows],[.04,.09,.09,.2])
    def test_seed_test_pair_scale(self):
        result=seed_test([.01,.02,.03,.04,.05])
        self.assertAlmostEqual(result['mean_diff'],.03)
        self.assertEqual(result['df'],4)
        self.assertLess(result['ci_low'],.03);self.assertGreater(result['ci_high'],.03)
    def test_v1_corruption_copied_exactly(self):
        old=ast.parse((ROOT/'scripts/phase2_analysis.py').read_text())
        new=ast.parse((ROOT/'v2/robust.py').read_text())
        oldfn=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='corrupt')
        newfn=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='corrupt')
        self.assertEqual(ast.dump(oldfn),ast.dump(newfn))

if __name__=='__main__':unittest.main()
