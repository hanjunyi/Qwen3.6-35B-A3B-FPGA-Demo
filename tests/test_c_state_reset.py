# Created by hanjunyi
"""C state reset and session/layer limits using a fake native provider."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.c_state import DeviceGDN


class Func:
    def __init__(self,callback=None):self.callback=callback
    def __call__(self,*args):return self.callback(*args) if self.callback else 0
class Library:
    def __init__(self):
        self.resets=[]
        self.q36_c_reset=Func(lambda handle,io,layer:self.resets.append(layer) or 0)
        self.q36_c_conv=Func();self.q36_c_recurrent=Func();self.q36_c_read_state=Func()
class Board:
    def __init__(self):self.native_io=True;self.lib=Library();self.handle=1;self.io_handle=1;self.poisoned=False;self.uploads=[]
    def upload(self,data,address):self.uploads.append((data.shape,address))
    def _record_native(self,fn):
        if self.poisoned:raise RuntimeError('Device unavailable')
        if fn():raise RuntimeError('Native error')


class StateResetTests(unittest.TestCase):
    def test_reset_and_parameter_addresses(self):
        class Provider:pass
        provider=Provider();provider.board=Board()
        g=DeviceGDN(provider,3,np.zeros((8192,4)),np.zeros(32),np.zeros(32),np.ones(128))
        self.assertEqual(provider.board.lib.resets,[3])
        self.assertEqual(len(provider.board.uploads),4)
        g.position=5;g.bank=1;g.ring=2;g.reset()
        self.assertEqual((g.position,g.bank,g.ring),(0,0,0))
        self.assertEqual(provider.board.lib.resets,[3,3])
        g.close()
        with self.assertRaises(RuntimeError):g.reset()

    def test_live_layer_cannot_be_silently_reset_by_second_decoder(self):
        class Provider:pass
        provider=Provider();provider.board=Board()
        args=(np.zeros((8192,4)),np.zeros(32),np.zeros(32),np.ones(128))
        first=DeviceGDN(provider,0,*args)
        try:
            with self.assertRaises(RuntimeError):DeviceGDN(provider,0,*args)
            self.assertEqual(provider.board.lib.resets,[0])
        finally:first.close()
        second=DeviceGDN(provider,0,*args)
        self.assertEqual(provider.board.lib.resets,[0,0]);second.close()

if __name__=='__main__':unittest.main()
