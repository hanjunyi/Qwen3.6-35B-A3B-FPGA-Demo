# Created by hanjunyi
"""Exact short-lived speculative state checkpoints, not expert weight-cache copies."""
from copy import deepcopy
import numpy as np
from runtime.cpu_math import GDN,FullAttention
from runtime.cpp_math import NativeGDN
from runtime.c_state import DeviceGDN


def device_snapshot(mixer):
    mixer._check_session()
    base=0x0f000000+mixer.layer*0x42000
    data=mixer.board.read_ports(base,0x42000,np.uint8).copy()
    return ('device',data,mixer.position,mixer.bank,mixer.ring)


def fa_device_snapshot(mixer):
    # DeviceFullAttention keeps its cumulative KV cache in four generated
    # hbm_cache storages (0x8000 B/port each) selected by the layer slot.
    slot=mixer.layer//4
    base=0x0fc00000+slot*0x20000
    return ('fa_device',mixer.board.read_ports(base,0x20000,np.uint8).copy(),mixer.position)


def snapshot_mixer(mixer):
    if type(mixer).__name__=='DeviceFullAttention':return fa_device_snapshot(mixer)
    if hasattr(mixer,'snapshot_extra'):
        return ('device_with_extra',device_snapshot(mixer),mixer.snapshot_extra())
    if isinstance(mixer,FullAttention):return ('attention',mixer.position)
    if isinstance(mixer,GDN):return ('numpy',mixer.state.copy(),mixer.history.copy(),mixer.position)
    if isinstance(mixer,NativeGDN):return ('cpp',mixer.snapshot())
    if isinstance(mixer,DeviceGDN):return device_snapshot(mixer)
    # C1 owns an explicit nativeCPU recurrent core. No numeric reconstruction.
    if hasattr(mixer,'cpu') and isinstance(mixer.cpu,NativeGDN):
        return ('c1',mixer.cpu.snapshot())
    raise ValueError('MTP checkpoint unsupported GDN implementation: '+type(mixer).__name__)


def restore_mixer(mixer,state):
    kind=state[0]
    if kind=='device_with_extra':
        restore_mixer(mixer,state[1]);mixer.restore_extra(state[2])
    elif kind=='fa_device':
        mixer.board.upload(state[1],0x0fc00000+(mixer.layer//4)*0x20000)
        mixer.position=state[2]
    elif kind=='attention':mixer.position=state[1]
    elif kind=='numpy':
        mixer.state=state[1].copy();mixer.history=state[2].copy();mixer.position=state[3]
    elif kind=='cpp':mixer.restore(state[1])
    elif kind=='device':
        mixer._check_session()
        mixer.board.upload(state[1],0x0f000000+mixer.layer*0x42000)
        mixer.position,mixer.bank,mixer.ring=state[2:]
    elif kind=='c1':mixer.cpu.restore(state[1])
    else:raise ValueError('Unknown speculative checkpoint')


def checkpoint(model):
    return {'position':model.position,'routes':deepcopy(model.last_routes),
            'mixers':{layer:snapshot_mixer(m) for layer,m in model.mixers.items()}}


def restore(model,snapshot):
    for layer,state in snapshot['mixers'].items():restore_mixer(model.mixers[layer],state)
    model.position=snapshot['position'];model.last_routes=deepcopy(snapshot['routes'])
