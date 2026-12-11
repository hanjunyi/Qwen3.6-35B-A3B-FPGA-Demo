# Created by hanjunyi
"""One-shot in-process profiler wrapper around tools/generate.py.

Usage (all trailing arguments are passed to generate.py unchanged):
  python3 tools/profile_pipeline.py --profile-output evidence/pipeline_v1.json \
    --no-mtp --backend fpga ... --output runs/profile_v1
The wrapper only adds timers; no production CLI path is changed.
"""
import json
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    argv = sys.argv[1:]
    if '--profile-output' not in argv:
        raise SystemExit('usage: profile_pipeline.py --profile-output PATH [generate.py args...]')
    i = argv.index('--profile-output')
    out = Path(argv[i + 1])
    rest = argv[:i] + argv[i + 2:]
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    from runtime.profiler import install
    profiler = install()
    sys.argv = [str(ROOT / 'tools/generate.py')] + rest
    status = 'OK'
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
    except BaseException as exc:
        status = f'ERROR {type(exc).__name__}: {exc}'
        raise
    finally:
        board = profiler.captured.get('board')
        provider = profiler.captured.get('provider')
        data = {'created_by': 'hanjunyi', 'schema': 'q36-pipeline-profile-v1',
                'status': status, 'argv': sys.argv[1:], 'timestamp': time.time(),
                'call_tree': profiler.report()}
        final = profiler.captured.get('final', {})
        if board is not None:
            data['board_stats'] = final.get('board_stats', dict(getattr(board, 'stats', {})))
            data['io_breakdown'] = final.get('io_breakdown', {})
            data['csr_stats'] = final.get('csr_stats', board.csr_stats())
            data['zero_padding'] = final.get('zero_padding', {})
            data['launches'] = final.get('launches', 0)
            data['native_io_stats'] = final.get('native_io_stats', {})
        if provider is not None:
            data['linear_stats'] = dict(provider.stats)
            data['expert_cache_stats'] = dict(provider.cache.stats)
            data['expert_store_stats'] = dict(provider.cache.store.stats)
            data['expert_read_s'] = provider.cache.store.stats.get('read_s', 0.)
            data['cache_events'] = provider.cache.events
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
        print('PIPELINE PROFILE:', out, flush=True)


if __name__ == '__main__':
    main()
