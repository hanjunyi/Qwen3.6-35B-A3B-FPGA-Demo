# Created by hanjunyi
"""Explicit phase throughput; keep numeric report values at full precision."""

def throughput(tokens,seconds):
    if tokens<0 or seconds<0:raise ValueError('Negative phase measurement')
    return tokens/seconds if tokens and seconds>0 else None


def format_phase(phase,tokens,seconds):
    speed=throughput(tokens,seconds)
    if speed is None:return f'{phase}: N/A (no measured tokens)'
    return f'{phase}: {tokens} tokens, {seconds:.3f} s, {speed:.3f} tokens/s, {seconds/tokens:.3f} s/token'
