# Created by hanjunyi
"""Speculative prefix/rollback/EOS contracts with deterministic toy target."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.speculative import SpeculativeDecoder,EOS


class Target:
    def __init__(self):self.position=3;self.inputs=[];self.linear=object()
    def normalized_hidden(self,x):return x
    def step_hidden(self,token):
        self.inputs.append(token);self.position+=1
        return np.full(2048,token,np.float32)
    def lm_token(self,hidden,_):return int(hidden[0])+1,None


class Draft:
    def __init__(self,offset=1):self.position=0;self.offset=offset;self.calls=[]
    def snapshot(self):return self.position
    def restore(self,position):self.position=position
    def step(self,hidden,token,position,draft=False):
        if position!=self.position:raise ValueError('Bad shifted position')
        self.position+=1;self.calls.append((position,token,draft))
        return np.full(2048,token,np.float32)
    def token(self,hidden):return int(hidden[0])+self.offset


def snapshot(target):return target.position,list(target.inputs)
def restore(target,state):target.position=state[0];target.inputs=list(state[1])


class SpecTests(unittest.TestCase):
    def run_case(self,offset,remaining):
        target=Target();draft=Draft(offset)
        prompt=np.stack([np.full(2048,t,np.float32) for t in [0,1,2]])
        engine=SpeculativeDecoder(target,draft,[0,1,2],prompt,steps=2)
        self.assertEqual(engine.first(),3)
        with patch('runtime.speculative.checkpoint',snapshot),patch('runtime.speculative.restore',restore):
            output=engine.round(remaining)
        return output,target,draft,engine

    def test_all_accept_and_bonus(self):
        out,target,draft,engine=self.run_case(1,10)
        self.assertEqual(out,[4,5,6]);self.assertEqual(target.inputs,[3,4,5])
        self.assertEqual(target.position,6);self.assertEqual(draft.position,5)
        self.assertEqual(engine.stats['accepted_tokens'],2)

    def test_rejection_restores_only_confirmed_inputs(self):
        out,target,draft,engine=self.run_case(2,10)
        self.assertEqual(out,[4]);self.assertEqual(target.inputs,[3])
        self.assertEqual(target.position,4);self.assertEqual(draft.position,3)
        self.assertEqual(engine.stats['rejected_rounds'],1)
        with patch('runtime.speculative.checkpoint',snapshot),patch('runtime.speculative.restore',restore):
            self.assertEqual(engine.round(10),[5])
        self.assertEqual(target.inputs,[3,4])

    def test_budget_and_no_extra_input(self):
        out,target,draft,engine=self.run_case(1,1)
        self.assertEqual(out,[4]);self.assertEqual(target.inputs,[3])
        self.assertEqual(engine.stats['draft_tokens'],0)
        out,target,draft,engine=self.run_case(1,2)
        self.assertEqual(out,[4,5]);self.assertEqual(target.inputs,[3,4])

    def test_terminal_pending_does_not_draft(self):
        _,target,draft,engine=self.run_case(1,1)
        engine.pending=248046
        self.assertEqual(engine.round(10),[])

    def test_second_draft_rejected_preserves_first(self):
        class SecondWrong(Draft):
            def __init__(self):super().__init__(1);self.sampled=0
            def token(self,hidden):
                self.sampled+=1
                return int(hidden[0])+(1 if self.sampled==1 else 2)
        target=Target();draft=SecondWrong()
        prompt=np.stack([np.full(2048,t,np.float32) for t in [0,1,2]])
        engine=SpeculativeDecoder(target,draft,[0,1,2],prompt,steps=2)
        engine.first();self.assertEqual(engine.round(10),[4,5])
        self.assertEqual(target.inputs,[3,4]);self.assertEqual(target.position,5)
        self.assertEqual(draft.position,4);self.assertEqual(engine.stats['accepted_tokens'],1)

    def test_accepted_eos_not_consumed_or_followed_by_bonus(self):
        class EOSTarget(Target):
            def lm_token(self,hidden,_):return 248046,None
        class EOSDraft(Draft):
            def token(self,hidden):return 248046
        target=EOSTarget();draft=EOSDraft()
        prompt=np.stack([np.zeros(2048,np.float32)]*3)
        engine=SpeculativeDecoder(target,draft,[0,1,2],prompt,steps=2)
        engine.pending=3
        self.assertEqual(engine.round(10),[248046])
        self.assertEqual(target.inputs,[3]);self.assertEqual(engine.pending,248046)
        self.assertEqual(engine.round(10),[])

    def test_steps_bounds(self):
        with self.assertRaises(ValueError):SpeculativeDecoder(None,None,[],[],steps=0)

if __name__=='__main__':unittest.main()
