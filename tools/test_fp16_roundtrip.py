# Created by hanjunyi
"""Verify HBM FP16 feature readback/upload is bit-exact for finite values.

q36_receive_feature converts FP16 HBM words to FP32 (q36_float), and
q36_upload_feature converts FP32 back to FP16 (q36_half). If this roundtrip is
identity for all finite FP16 patterns, host<->HBM data movement itself cannot
cause numeric drift between two generated MVM graphs. NaN/Inf payloads are
canonicalized (not used in inference; guards reject nonfinite features).
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    lib = C.CDLL(str(ROOT / 'build/fpga_hal.so'))
    bits = np.arange(65536, dtype=np.uint16)
    floats = np.empty(65536, np.float32)
    back = np.empty(65536, np.uint16)
    lib.q36_test_half_unpack.argtypes = [C.POINTER(C.c_uint16), C.POINTER(C.c_float), C.c_size_t]
    lib.q36_test_half_pack.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_uint16), C.c_size_t]
    lib.q36_test_half_unpack(bits.ctypes.data_as(C.POINTER(C.c_uint16)),
                             floats.ctypes.data_as(C.POINTER(C.c_float)), 65536)
    lib.q36_test_half_pack(floats.ctypes.data_as(C.POINTER(C.c_float)),
                           back.ctypes.data_as(C.POINTER(C.c_uint16)), 65536)
    finite = (bits & 0x7c00) != 0x7c00
    mismatched = np.flatnonzero(back != bits)
    report = {'created_by': 'hanjunyi', 'scope': 'FP16 -> FP32 -> FP16 bit roundtrip',
              'total_patterns': 65536, 'mismatched': int(len(mismatched)),
              'finite_patterns': int(np.sum(finite)),
              'finite_mismatched': int(np.sum((back != bits) & finite)),
              'first_mismatched': mismatched[:8].tolist(),
              'status': 'PASS' if not np.any((back != bits) & finite) else 'FAIL'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
