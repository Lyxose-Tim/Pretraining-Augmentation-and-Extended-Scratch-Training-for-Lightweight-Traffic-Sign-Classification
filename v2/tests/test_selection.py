"""Verify registered selection rules without reading experiment results."""
import unittest
from unittest.mock import patch
from v2 import select

def candidate(name,mean,schedule='cosine',lr=.0003,values=None):
    values=values or [mean,mean]
    return {'name':name,'mean':mean,'valid':True,'config':{'schedule':schedule,'lr':lr},
            'runs':[{'run_id':name+'_s'+str(seed),'seed':seed,'value':value,'status':'SUCCEEDED'} for seed,value in zip((101,202),values)]}

class SelectionTests(unittest.TestCase):
    def test_S1_all_candidates_in_band_then_cosine_and_small_lr(self):
        candidates=[candidate('constant',.98,'constant'),candidate('cos_low',.9792),candidate('cos_high',.9798,lr=.001),candidate('outside',.978,lr=.0001)]
        with patch.object(select,'candidates',return_value=candidates),patch.object(select,'save_selection') as save:
            self.assertEqual(select.pilot('S1'),0)
            self.assertEqual(save.call_args.args[2]['name'],'cos_low')
    def test_S2_reject_if_one_seed_is_worse(self):
        base=candidate('base',.962);new=candidate('new',.965,values=[.961,.969])
        prior={'selected':'base','config':base['config'],'reference_pilot_runs':['base_s101','base_s202']}
        with patch.object(select,'candidates',return_value=[new]),patch.object(select,'read_json',return_value=prior),patch.object(select,'evidence',return_value={k:base[k] for k in ('runs','mean','valid')}),patch.object(select,'save_selection') as save:
            self.assertEqual(select.pilot('S2'),0)
            self.assertEqual(save.call_args.args[2]['name'],'base')
    def test_S3_adopt_when_threshold_and_both_seeds_pass(self):
        base=candidate('base',.96);new=candidate('new',.963,values=[.9625,.9635])
        prior={'selected':'base','config':base['config'],'reference_pilot_runs':['base_s101','base_s202']}
        with patch.object(select,'candidates',return_value=[new]),patch.object(select,'read_json',return_value=prior),patch.object(select,'evidence',return_value={k:base[k] for k in ('runs','mean','valid')}),patch.object(select,'save_selection') as save:
            self.assertEqual(select.pilot('S3'),0)
            self.assertEqual(save.call_args.args[2]['name'],'new')
if __name__=='__main__':unittest.main()
