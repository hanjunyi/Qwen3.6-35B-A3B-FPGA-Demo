# Created by hanjunyi
"""Deterministic sixteen-segment ACT tables for the existing NPU ACT engine.

The hardware expects sixteen slope/intercept pairs plus fifteen monotonic
region boundaries and one sentinel. Segments use analytic secants; boundaries
were selected by discrete minimax search over the operating range. No external
dependency and no learned parameters: the tables are reproducible from code.
"""
import numpy as np
import os


def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def _softplus(x): return np.logaddexp(0.0, x)
def _exp(x): return np.exp(x)


SIGMOID_BOUNDS = np.array([
    -6.0, -4.25, -3.25, -2.625, -2.125, -1.625, -1.25, -0.75,
     0.75,  1.25,  1.75,  2.375,  3.0,   3.875,  5.625,
], dtype=np.float64)
SOFTPLUS_BOUNDS = np.array([
    -5.125, -3.375, -2.375, -1.75, -1.25, -0.75, -0.375, 0.0,
     0.375,  0.75,   1.25,   1.75,  2.375,  3.375, 5.125,
], dtype=np.float64)
EXP_BOUNDS = np.array([
    -5.94792, -4.16667, -3.17708, -2.58333, -2.1875, -1.79167, -1.59375,
    -1.39583, -1.19792, -1.0, -0.76562, -0.54688, -0.35156, -0.17188, -0.00781,
], dtype=np.float64)


def _chebyshev_segment(f, left, right):
    """Best max-error linear fit on [left,right] (three-point alternation)."""
    mid = (left + right) / 2.0
    matrix = np.array([[left, 1.0, -1.0], [mid, 1.0, 1.0], [right, 1.0, -1.0]])
    target = np.array([f(left), f(mid), f(right)], dtype=np.float64)
    slope, intercept, error = np.linalg.solve(matrix, target)
    return float(slope), float(intercept), abs(float(error))


def _optimal_bounds(f, low, high, count=15, grid=0.03125):
    """Equal-error boundary allocation for the fixed fifteen-boundary format."""
    candidates = np.arange(low + grid, high - grid / 2, grid, dtype=np.float64)

    def finish(error):
        edges = [low]
        position = low
        while len(edges) <= count and position < high - grid / 2:
            nxt = high
            for candidate in candidates:
                if candidate <= position + grid / 2:
                    continue
                if _chebyshev_segment(f, position, candidate)[2] > error:
                    nxt = candidate
                    break
            edges.append(nxt)
            position = nxt
        return edges
    lo, hi = 1e-9, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2.0
        if finish(mid)[-1] >= high - grid / 2:
            hi = mid
        else:
            lo = mid
    edges = finish(hi * 1.000001)
    interior = edges[1:count + 1]
    if len(interior) != count:
        raise ValueError('Could not allocate fifteen activation boundaries')
    return np.asarray(interior, dtype=np.float64)


def table(name, method=None):
    method = method or os.environ.get('QWEN36_ACT_TABLE', 'secant')
    if method not in ('secant', 'chebyshev', 'optimal'):
        raise ValueError('Unknown activation table method: ' + str(method))
    # q36_c_activate and gated_norm multiply x by sigmoid(x) in the graph,
    # so SiLU uses the same primitive sigmoid table, not a separate SiLU LUT.
    if name == 'silu':
        name = 'sigmoid'
    if name == 'sigmoid':
        f, bounds, low, high = _sigmoid, SIGMOID_BOUNDS, (0.0, 0.0), (0.0, 1.0)
    elif name == 'softplus':
        f, bounds, low, high = _softplus, SOFTPLUS_BOUNDS, (0.0, 0.0), (1.0, 0.0)
    elif name == 'exp':
        f, bounds, low, high = _exp, EXP_BOUNDS, (0.0, 0.0), (0.0, 1.0)
    else:
        raise ValueError('Unknown activation table: ' + str(name))
    if method == 'optimal':
        table_low, table_high = (-8.0, 8.0) if name in ('sigmoid', 'softplus') else (-8.0, 0.0)
        bounds = _optimal_bounds(f, table_low, table_high)
    if len(bounds) != 15 or not np.all(np.diff(bounds) > 0):
        raise ValueError('Activation boundaries must be fifteen increasing values')
    gain = np.zeros(16, dtype='<f2')
    bias = np.zeros(16, dtype='<f2')
    gain[0], bias[0] = low
    gain[15], bias[15] = high
    for i in range(1, 15):
        left, right = bounds[i - 1], bounds[i]
        if method == 'secant':
            slope = (f(right) - f(left)) / (right - left)
            intercept = f(left) - slope * left
        else:
            slope, intercept, _ = _chebyshev_segment(f, left, right)
        if not np.isfinite(slope) or not np.isfinite(intercept):
            raise ValueError('Nonfinite activation segment')
        gain[i], bias[i] = slope, intercept
    region = np.r_[bounds, 0.0].astype('<f2')
    out = np.zeros(128, dtype=np.uint8)
    out[:96] = np.r_[gain, bias, region].view(np.uint8)
    return out


def norm_ports(gain):
    values = np.zeros(512, dtype='<f2')
    values[:128] = np.asarray(gain)
    words = values.view('<u2').astype('<u4') << 16
    return np.ascontiguousarray(words.reshape(2, 32, 8).transpose(1, 0, 2).reshape(32, 16))
