# Created by hanjunyi
"""K-narrow staged full-C GDN, aligned with engineering5's transport pattern.

Arithmetic remains in the six generated_c numeric graphs and six generated_gdn_kn
recurrent graphs. Only the native control DMA is narrowed on warm steps.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.c_full import FullDeviceGDN
from runtime.cpp_math import PTR

ROOT = Path(__file__).resolve().parents[1]


def verify_kn_manifest():
    manifest_path = ROOT / 'generated_gdn_kn/manifest_gdn_kn.json'
    if not manifest_path.exists():
        raise FileNotFoundError('generated_gdn_kn missing; export Compiler output_gdn_kn first')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'q36-gdn-kn-v1':
        raise ValueError('Unsupported K-narrow manifest')
    if manifest['compatibility']['heads'] != 32 or manifest['compatibility']['head_dim'] != 128:
        raise ValueError('K-narrow graph shape mismatch')
    for graph in manifest['graphs']:
        header = ROOT / 'generated_gdn_kn' / graph['header']
        if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
            raise ValueError('K-narrow header fingerprint mismatch: ' + header.name)
        symbols = [x['symbol'] for x in graph['inputs']]
        if len(symbols) != len(set(symbols)) or set(symbols).intersection(x['symbol'] for x in graph['outputs']):
            raise ValueError('K-narrow graph boundary alias: ' + graph['name'])
    memory = manifest['memory']
    if memory['control'] + memory['control_bytes_per_port'] > 0x0e900000:
        raise ValueError('K-narrow control region crosses MoE scratch')
    if memory['state_base'] + 40 * memory['layer_stride'] > (1 << 28):
        raise ValueError('K-narrow state region exceeds per-port window')
    return manifest


def enable_kn(instance):
    verify_kn_manifest()
    lib = instance.board.lib
    lib.q36_kn_set_phase.argtypes = [C.c_void_p, C.c_int, C.c_int]
    lib.q36_kn_set_phase.restype = C.c_int
    lib.q36_kn_conv_silu_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                       PTR, C.POINTER(C.c_uint64), PTR]
    lib.q36_kn_conv_silu_io.restype = C.c_int
    fn = lib.q36_kn_recurrent
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, PTR, PTR, PTR, PTR, PTR, PTR]
    fn.restype = C.c_int
    instance.recurrent = fn


class KStageFullGDN(FullDeviceGDN):
    def __init__(self, *args, **kwargs):
        # DeviceGDN.__init__ calls reset(), so extra state must exist first.
        self.kn_position = 0
        self.kn_cold_required = True
        self.kn_generation = 0
        super().__init__(*args, **kwargs)
        try:
            enable_kn(self)
        except BaseException:
            self.close()
            raise

    def _set_phase(self, warm, cold_required):
        rc = self.board.lib.q36_kn_set_phase(self.board.io_handle, int(warm), int(cold_required))
        if rc:
            self.board.poisoned = True
            raise RuntimeError(self.board.lib.q36_error().decode())

    def conv_silu(self, raw):
        output = np.empty(8192, dtype=np.float32)
        params = (C.c_uint64 * 5)(*self.taps, self.const['silu'])
        self.board._record_native(lambda: self.board.lib.q36_kn_conv_silu_io(
            self.board.handle, self.board.io_handle, self.layer, self.ring,
            raw.ctypes.data_as(PTR), params, output.ctypes.data_as(PTR)))
        if not np.isfinite(output).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite K-narrow convolution/SiLU output')
        return output

    def _step(self, raw, z, a, b):
        warm = (not self.kn_cold_required) and self.kn_position >= 1
        self._set_phase(warm, self.kn_cold_required)
        output = super()._step(raw, z, a, b)
        self.kn_position += 1
        self.kn_cold_required = False
        self.board.stats['c_kn_steps'] = self.board.stats.get('c_kn_steps', 0) + 1
        return output

    def reset(self):
        super().reset()
        self.kn_position = 0
        self.kn_cold_required = True
        self.kn_generation += 1
        self._set_phase(False, True)

    def snapshot_extra(self):
        return {'generation': self.kn_generation, 'position': self.kn_position,
                'warm': self.kn_position >= 1}

    def restore_extra(self, extra):
        self.kn_generation = int(extra['generation']) + 1
        self.kn_position = int(extra['position'])
        self.kn_cold_required = True
        self._set_phase(False, True)
