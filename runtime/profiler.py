# Created by hanjunyi
"""Opt-in call-tree profiler for measurement runs only.

`tools/profile_pipeline.py` installs these wrappers before running
`tools/generate.py` in-process. No production code path imports this module,
so the shipped CLI behavior is unchanged. Two timers are kept per label:
inclusive (wall time including callees) and self (inclusive minus direct
children), which makes overlapping categories readable as a call tree.
"""
import time
from collections import defaultdict


class Profiler:
    def __init__(self):
        self.nodes = {}
        self.stack = []
        self.captured = {}
        self.enabled = False
        self.tag = None
        self.counter_fn = None

    def wrap(self, owner, name, label, capture=None):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)
            if capture is not None:
                capture(self, args[0] if args else None)
            key = label(*args, **kwargs) if callable(label) else (self.tag(label) if self.tag and label.startswith(('prefill.','decode.','experts.','npu.','gdn.','attention.','lm_head','ln.','router.','cpu.','ssd.')) else label)
            return self.measure(key, lambda: original(*args, **kwargs))

        setattr(owner, name, wrapped)

    def measure(self, label, fn):
        parent = self.stack[-1] if self.stack else None
        node = self.nodes.setdefault(label, {'calls': 0, 'inclusive': 0., 'self': 0.,
                                             'children': defaultdict(int), 'child_time': 0.,
                                             'child_seconds': defaultdict(float),
                                             'delta': defaultdict(float)})
        node['calls'] += 1
        self.stack.append(label)
        before = self.counter_fn() if self.counter_fn else None
        start = time.perf_counter()
        try:
            return fn()
        finally:
            dt = time.perf_counter() - start
            if before is not None:
                after = self.counter_fn()
                for k, v in after.items():
                    node['delta'][k] += v - before.get(k, 0)
            node['inclusive'] += dt
            node['self'] += dt
            self.stack.pop()
            if parent is not None:
                p = self.nodes[parent]
                p['children'][label] += 1
                p['child_time'] += dt
                p['child_seconds'][label] += dt

    def report(self):
        return {k: {'calls': v['calls'], 'inclusive_s': v['inclusive'],
                    'self_s': v['inclusive'] - v['child_time'],
                    'children': dict(v['children']), 'child_seconds': dict(v['child_seconds']),
                    'delta': dict(v['delta'])}
                for k, v in sorted(self.nodes.items(), key=lambda x: -x[1]['inclusive'])}


def _native_stats(board):
    import ctypes as C
    counts = (C.c_uint64 * 2)()
    seconds = (C.c_double * 2)()
    board.lib.q36_io_stats(board.io_handle, counts, seconds)
    return {'calls': int(counts[0]), 'bytes': int(counts[1]),
            'dma_seconds': float(seconds[0]), 'exec_seconds': float(seconds[1])}


def install():
    """Patch runtime entry points, return (profiler, restore_snapshot)."""
    import runtime.model as model
    import runtime.linear as linear
    import runtime.fpga as fpga
    import runtime.expert_cache as expert_cache
    import runtime.expert_store as expert_store
    import runtime.expert_policy as expert_policy
    import runtime.cpp_math as cpp_math
    import runtime.fa as fa
    import runtime.moe_resident as moe_resident
    import runtime.cpu_math as cpu_math
    from runtime.ln import cpu_ln_selected

    p = Profiler()

    def tag(label):
        provider = p.captured.get('provider')
        phase = getattr(getattr(provider, 'cache', None), 'phase', 'unknown')
        return f'{label}@{phase}'

    def classify_projection(*a, **kw):
        name = a[1] if len(a) > 1 else kw.get('name', '?')
        if name == 'lm_head':
            return tag('proj.lm_head')
        if name.endswith('.mlp.gate'):
            return tag('proj.router')
        if name.endswith('.linear_attn.out_proj'):
            return tag('proj.gdn_out')
        if name.endswith('.self_attn.o_proj'):
            return tag('proj.fa_o')
        return tag('proj.other.' + name.split('.')[-1])

    def classify_graph(*a, **kw):
        self = a[0]
        index = a[1]
        for name, (i, _) in getattr(self, 'graphs', {}).items():
            if i == index:
                return tag('npu.graph.' + name)
        return tag(f'npu.graph.index{index}')

    def classify_layer(*a, **kw):
        self, hidden, layer = a[0], a[1], a[2]
        kind = self.assets.config['layer_types'][layer]
        return tag('layer.gdn' if kind == 'linear_attention' else 'layer.full_attn')

    def classify_ln(*a, **kw):
        self = a[0]
        layer = a[3] if len(a) > 3 else kw.get('layer')
        cpu = (self.ln_device is None or
               (layer is not None and cpu_ln_selected(layer, self.ln_cpu_layers)))
        return tag('ln.cpu' if cpu else 'ln.npu')

    def keep(key):
        return lambda prof, obj: prof.captured.setdefault(key, obj)

    p.tag = tag

    def counters():
        import ctypes as C
        board = p.captured.get('board')
        if board is None or not getattr(board, 'io_handle', None):
            return {}
        counts = (C.c_uint64 * 2)()
        seconds = (C.c_double * 2)()
        board.lib.q36_io_stats(board.io_handle, counts, seconds)
        return {'native_calls': float(counts[0]), 'native_bytes': float(counts[1]),
                'native_dma_s': float(seconds[0]), 'native_exec_s': float(seconds[1]),
                'launches': float(board.lib.q36_launches(board.handle)) if board.handle else 0.}

    p.counter_fn = counters
    p.wrap(fpga.FPGA, '__init__', 'session.fpga_open', keep('board'))
    p.wrap(linear.FPGALinear, '__init__', 'session.provider_init', keep('provider'))
    p.wrap(model.Decoder, '__init__', 'session.decoder_init', keep('model'))
    p.wrap(model.Decoder, 'layer', classify_layer)
    p.wrap(model.Decoder, 'prefill', 'prefill.total')
    p.wrap(model.Decoder, 'step_hidden', 'decode.step_hidden')
    p.wrap(model.Decoder, 'lm_token', 'lm_head_argmax')
    p.wrap(model.Decoder, '_ln', classify_ln)
    p.wrap(model, 'top8', 'router.top8')
    p.wrap(model, 'rms_norm', 'cpu.rms_norm')
    p.wrap(model, 'sigmoid', 'cpu.sigmoid')
    p.wrap(model, 'silu', 'cpu.silu')
    p.wrap(linear.FPGALinear, '__call__', classify_projection)
    p.wrap(linear.FPGALinear, 'group', lambda *a, **kw: tag('npu.group.' + (a[1] if len(a) > 1 else '?')))
    p.wrap(linear.FPGALinear, 'expert_batch', 'experts.execute')
    p.wrap(linear.FPGALinear, 'begin_experts', 'experts.cache_policy')
    p.wrap(linear.FPGALinear, 'argmax', 'npu.argmax')
    p.wrap(linear.FPGALinear, 'prefill_expert_groups', 'experts.prefill_groups')
    p.wrap(expert_cache.ExpertCache, 'load', 'experts.cache_load')
    p.wrap(expert_cache.ExpertCache, 'prefill', 'experts.cache_prefill')
    p.wrap(expert_cache.ExpertCache, '_upload', 'experts.upload_dma')
    p.wrap(expert_store.ExpertStore, 'read', 'ssd.read_experts')
    p.wrap(expert_policy.ExpertPolicy, 'begin', 'router.cache_policy_begin')
    p.wrap(cpp_math.NativeGDN, 'step', 'gdn.cpu_cpp')
    p.wrap(fa.DeviceFullAttention, 'step', 'attention.device_step')
    p.wrap(moe_resident.MoeResident, 'apply', 'experts.resident_chain')
    p.wrap(cpu_math, 'silu', 'cpu.silu')
    p.wrap(fpga.FPGA, '_native_graph', classify_graph)
    p.wrap(fpga.FPGA, '_record_native', 'npu.native_io_block')

    original_close = fpga.FPGA.close

    def capture_close(self):
        # generate.py closes the board inside main()'s finally; snapshot native
        # counters before the io_handle/handle are released.
        p.captured['final'] = {'board_stats': dict(self.stats),
                               'io_breakdown': self.io_breakdown(),
                               'csr_stats': self.csr_stats(),
                               'zero_padding': self.zero_padding_stats(),
                               'launches': int(self.lib.q36_launches(self.handle)) if self.handle else 0,
                               'native_io_stats': _native_stats(self)}
        return original_close(self)

    fpga.FPGA.close = capture_close
    p.enabled = True
    return p
