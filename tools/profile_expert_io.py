# Created by hanjunyi
"""Report the per-category DMA breakdown from one or more run.json files.

Pure host report; no FPGA access. Categories: expert record H2C uploads (timed
in Python), feature uploads / result reads (timed in the native bridge), and
other native transfers. Percentages are against total DMA seconds and wall time.
"""
import argparse
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', required=True, help='Comma-separated run.json paths')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = {'created_by': 'hanjunyi', 'scope': 'expert I/O DMA breakdown', 'runs': []}
    for name in args.runs.split(','):
        path = Path(name.strip())
        r = json.loads(path.read_text())
        b = r.get('io_breakdown', {})
        total = b.get('total_dma_seconds', 0.)
        wall = r.get('wall_s', 0.)
        cats = {}
        for key, value in b.items():
            if not isinstance(value, dict):
                continue
            cats[key] = {'calls': value['calls'], 'bytes': value['bytes'],
                         'seconds': value['seconds'],
                         'pct_dma': 100. * value['seconds'] / total if total else 0.,
                         'pct_wall': 100. * value['seconds'] / wall if wall else 0.}
        entry = {'run': str(path), 'wall_s': wall, 'breakdown_available': bool(b),
                 'decode_tps': r.get('decode_tokens_per_s'), 'prefill_tps': r.get('prefill_tokens_per_s'),
                 'total_dma_seconds': total, 'categories': cats,
                 'expert_misses': r.get('expert_cache_stats', {}).get('expert_misses'),
                 'store_read_s': r.get('expert_store_stats', {}).get('read_s'),
                 'dma_calls': r.get('board_stats', {}).get('dma_calls'),
                 'launches': r.get('gdn_kn', {}).get('launches') or r.get('board_stats', {}).get('native_graph_calls')}
        report['runs'].append(entry)
        print(json.dumps({'run': str(path), 'decode_tps': entry['decode_tps'],
                          'total_dma_seconds': total,
                          'categories': {k: round(v['seconds'], 3) for k, v in cats.items()}},
                         indent=2), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('Report:', output, flush=True)


if __name__ == '__main__':
    main()
