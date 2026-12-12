# Created by hanjunyi
"""30b-style resident expert chain: generated header owns all CSR steps.

One native entry uploads the (binary-scaled) input, runs N fused 7-step chains
(gate/up MVM -> SiLU ACT -> elementwise mul -> binary scale EW -> down MVM) with
intermediates in HBM, and reads back only the final per-item result. Binary input
scaling of FPGALinear._scaled is reproduced with exact power-of-two FP16 BN gain
and scale planes, so no host FP32 arithmetic is needed between steps.

Scope: decode calls (count<=9, common_input=True). Prefill expert batches keep
the existing exact batch path. RESEARCH_ONLY diagnostic switch, default off.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime.c_activations import table
from runtime.cpp_math import PTR
from runtime.layout import identity_bn

ROOT = Path(__file__).resolve().parents[1]
FEATURE_REUSE_MANIFEST = ROOT / 'generated_feature_reuse/manifest_feature_reuse.json'
MOE_RES_LUT = 0x0e930000
MOE_RES_PLANES = 0x0e940000
PLANE_BYTES = 352  # gate/up BN 64 + scale 32 + down BN 256 bytes per port/item
SCALE_EXP = 8      # device binary scale 2^8 for the down-projection input


def verify_feature_reuse_manifest():
    """Compiler-derived router feature address; refuses stale/mismatched output."""
    manifest = json.loads(FEATURE_REUSE_MANIFEST.read_text())
    if manifest.get('schema') != 'q36-feature-reuse-v1':
        raise ValueError('Unsupported feature reuse manifest')
    feature = manifest['feature']
    if (manifest['router_graph'] != 'qwen36_linear_2048_256'
            or list(feature['shape']) != [1, 1, 2048]
            or feature['bytes_per_port'] != 128 or feature['offset'] != 0
            or feature['address'] == manifest['output']['address']):
        raise ValueError('Feature reuse manifest geometry mismatch')
    header = (ROOT / 'generated_feature_reuse/q36_feature_reuse.h').read_text()
    if f'#define Q36_ROUTER_FEATURE_ADDR 0x{feature["address"]:09x}ull' not in header:
        raise ValueError('Feature reuse header/manifest address mismatch')
    return int(feature['address'])


def verify_moe_resident_manifest():
    path = ROOT / 'generated_moe_resident/manifest_moe_resident.json'
    if not path.exists():
        raise FileNotFoundError('generated_moe_resident missing; export Compiler output_moe_resident first')
    m = json.loads(path.read_text())
    if m.get('schema') != 'q36-moe-resident-v1' or m.get('steps') != 7:
        raise ValueError('Unsupported resident MoE chain manifest')
    g = m['graph']
    header = ROOT / 'generated_moe_resident' / g['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != g['sha256']:
        raise ValueError('Resident MoE chain header fingerprint mismatch')
    return m


class MoeResident:
    def __init__(self, provider, prefill_enabled=False, reuse=False, fast=False):
        verify_moe_resident_manifest()
        self.prefill_enabled = prefill_enabled
        self.provider = provider
        self.board = provider.board
        lib = self.board.lib
        lib.q36_moe_resident_io.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                            PTR, C.POINTER(C.c_uint64), PTR,
                                            C.c_int, C.c_uint64]
        lib.q36_moe_resident_io.restype = C.c_int
        # The 16-segment secant ACT table makes some prompts diverge; the more
        # accurate optimal/equal-error table keeps greedy output identical to
        # the exact CPU-SiLU batch path. Scoped to this chain's LUT only.
        self.board._dma(0, MOE_RES_LUT, data=table('silu', 'optimal'))
        self.reuse = bool(reuse)
        self.reuse_addr = verify_feature_reuse_manifest() if self.reuse else 0
        self.fast = bool(fast)
        if self.fast:
            fn = self.board.lib.q36_moe_resident_fast_io
            fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                           PTR, C.POINTER(C.c_uint64), PTR, PTR,
                           C.c_int, C.c_uint64]
            fn.restype = C.c_int
        self.calls = 0

    def apply(self, inputs, prefixes, common_input=False):
        count = len(prefixes)
        if count > 128 or (not common_input and not self.prefill_enabled):
            return None  # prefill extension is an opt-in diagnostic; see HOST_HBM_BOUNDARY_AUDIT.md
        x = np.asarray(inputs, dtype=np.float16).astype(np.float32)
        rows = 1 if common_input else count
        x = x.reshape(rows, 2048)
        scaled = [self.provider._scaled(np.ascontiguousarray(row)) for row in x]
        data = np.stack([d for d, f in scaled])
        factors = [f for d, f in scaled]
        flat = np.ascontiguousarray(data.reshape(rows * 2048), dtype=np.float32)
        result = np.empty(count * 2048, dtype=np.float32)
        weights = []
        for prefix in prefixes:
            weights.extend([
                self.provider._weight(prefix + '.gate_proj', 2048, 512),
                self.provider._weight(prefix + '.up_proj', 2048, 512),
                self.provider._weight(prefix + '.down_proj', 512, 2048)])
        addresses = (C.c_uint64 * len(weights))(*weights)
        factors_native = np.ascontiguousarray(factors, dtype=np.float32)
        reuse_flag = 1 if (self.reuse and common_input) else 0
        if self.fast:
            self.board._record_native(lambda: self.board.lib.q36_moe_resident_fast_io(
                self.board.handle, self.board.io_handle, count, 1 if common_input else 0,
                flat.ctypes.data_as(PTR), addresses,
                factors_native.ctypes.data_as(PTR), result.ctypes.data_as(PTR),
                reuse_flag, self.reuse_addr))
        else:
            # Exact host-plane reference used by the A/B switch.
            planes = np.zeros((32, count * PLANE_BYTES), dtype=np.uint8)
            params = []
            scale = float(2 ** SCALE_EXP)
            inv_scale = 1.0 / scale
            half = np.float16(scale).view(np.uint16).item()
            for item, prefix in enumerate(prefixes):
                off = item * PLANE_BYTES
                inv_in = 1.0 / factors[item if not common_input else 0]
                planes[:, off:off + 64] = identity_bn(512, inv_in).view(np.uint8).reshape(32, 64)
                planes[:, off + 64:off + 96] = np.full((32, 16), half, dtype=np.uint16).view(np.uint8)
                planes[:, off + 96:off + 352] = identity_bn(2048, inv_scale).view(np.uint8).reshape(32, 256)
                params.extend([
                    weights[item * 3 + 0], MOE_RES_PLANES + off, MOE_RES_LUT,
                    weights[item * 3 + 1], MOE_RES_PLANES + off,
                    MOE_RES_PLANES + off + 64, weights[item * 3 + 2],
                    MOE_RES_PLANES + off + 96])
            self.board.upload(planes, MOE_RES_PLANES)
            bindings = (C.c_uint64 * len(params))(*params)
            self.board._record_native(lambda: self.board.lib.q36_moe_resident_io(
                self.board.handle, self.board.io_handle, count, 1 if common_input else 0,
                flat.ctypes.data_as(PTR), bindings, result.ctypes.data_as(PTR),
                reuse_flag, self.reuse_addr))
        if not np.isfinite(result).all():
            self.board.poisoned = True
            raise ValueError('Nonfinite resident MoE chain output')
        self.calls += 1
        return result.reshape(count, 2048).astype(np.float16).astype(np.float32)
