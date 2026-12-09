# Created by hanjunyi
"""Experimental multi-head K-narrow GDN backend.

Prediction/query use one generated multi-head dynamic MVM graph; outer product
remains per-head because its multi-head form emits more STARTs. Numeric graphs
and control layout are inherited from c-k-narrow. No silent fallback.
"""
import ctypes as C
import hashlib
import json
from pathlib import Path
from runtime.cpp_math import PTR
from runtime.gdn_kn import KStageFullGDN

ROOT = Path(__file__).resolve().parents[1]


def verify_km_manifest():
    path = ROOT / 'generated_gdn_km/manifest_gdn_km.json'
    if not path.exists():
        raise FileNotFoundError('generated_gdn_km missing; export Compiler output_gdn_km first')
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != 'q36-gdn-km-v2':
        raise ValueError('Unsupported multi-head GDN manifest')
    if len(manifest['graphs']) != 3:
        raise ValueError('Expected read graph and two F2W probes')
    graph = manifest['graphs'][0]
    if graph['name'] != 'q36_km_read' or manifest['heads'] != 32 or manifest['head_dim'] != 128:
        raise ValueError('Unexpected multi-head GDN graph')
    header = ROOT / 'generated_gdn_km' / graph['header']
    if hashlib.sha256(header.read_bytes()).hexdigest() != graph['sha256']:
        raise ValueError('Multi-head GDN header fingerprint mismatch')
    symbols = [x['symbol'] for x in graph['inputs']]
    if len(symbols) != len(set(symbols)) or set(symbols).intersection(x['symbol'] for x in graph['outputs']):
        raise ValueError('Multi-head GDN graph boundary alias')
    return manifest


class MultiHeadKStageFullGDN(KStageFullGDN):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            verify_km_manifest()
            fn = self.board.lib.q36_km_recurrent
            fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                           PTR, PTR, PTR, PTR, PTR, PTR]
            fn.restype = C.c_int
            self.recurrent = fn
            self.board.stats['gdn_km_selected'] = 1
        except BaseException:
            self.close()
            raise
