# Created by hanjunyi
"""Build a per-layer expert slot pool plan from recorded cache events.

Uses the mean per-layer miss count of one or more expert_cache.json files,
allocates the same total HBM slot budget proportionally (clamped 8..128 per
layer), and writes a q36-expert-pool-v1 JSON for --expert-cache-pool.
Pure host tool; no FPGA access and no asset/packed/runs listings.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', required=True, help='Comma-separated expert_cache.json paths')
    p.add_argument('--output', required=True)
    p.add_argument('--budget-slots', type=int, default=86, help='Uniform slots per layer (total = 40*x)')
    p.add_argument('--min-slots', type=int, default=8)
    p.add_argument('--max-slots', type=int, default=128)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    layers = 40
    misses = np.zeros(layers, dtype=np.float64)
    for name in args.sources.split(','):
        events = json.loads(Path(name.strip()).read_text())['events']
        per_layer = np.zeros(layers, dtype=np.float64)
        for e in events:
            if not e.get('policy_replay'):
                per_layer[e['layer']] += e['misses']
        misses += per_layer / len(args.sources.split(','))
    total = layers * args.budget_slots
    if not 8 <= args.min_slots <= args.max_slots <= 256 or args.budget_slots < 8:
        raise ValueError('Invalid slot bounds')
    weights = np.maximum(misses, 1e-6)
    raw = weights / weights.sum() * total
    slots = np.clip(np.rint(raw), args.min_slots, args.max_slots).astype(int)
    while slots.sum() != total:
        diff = total - int(slots.sum())
        sign = 1 if diff > 0 else -1
        candidates = np.argsort(weights * sign)
        changed = False
        for layer in candidates:
            new = int(slots[layer]) + sign
            if args.min_slots <= new <= args.max_slots:
                slots[layer] = new
                changed = True
                break
        if not changed:
            raise ValueError('Cannot normalize pool plan within bounds')
    plan = {'created_by': 'hanjunyi', 'schema': 'q36-expert-pool-v1',
            'status': 'RESEARCH_ONLY', 'production_promoted': False,
            'layers': layers, 'budget_slots_per_layer': args.budget_slots,
            'total_slots': int(slots.sum()), 'min_slots': args.min_slots,
            'max_slots': args.max_slots, 'slots': slots.tolist(),
            'mean_layer_misses': misses.tolist(), 'sources': args.sources.split(',')}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({'slots_min': int(slots.min()), 'slots_max': int(slots.max()),
                      'total': int(slots.sum()), 'mean_misses': misses.tolist()[:5]}, indent=2), flush=True)
    print('Plan:', output, flush=True)


if __name__ == '__main__':
    main()
