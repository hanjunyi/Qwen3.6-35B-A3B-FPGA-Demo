# Created by hanjunyi
"""Process-local affinity only; portable to hosts without CPU14."""
import os


def bind_cpu():
    available = os.sched_getaffinity(0)
    requested = os.environ.get('QWEN36_CPU', 'auto')
    if requested == 'inherit':
        return sorted(available)
    cpu = (14 if 14 in available else min(available)) if requested == 'auto' else int(requested)
    if cpu not in available:
        raise ValueError(f'Requested CPU{cpu} is outside process allowed affinity')
    os.sched_setaffinity(0, {cpu})
    return [cpu]
