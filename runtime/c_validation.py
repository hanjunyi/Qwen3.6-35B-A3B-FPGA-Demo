# Created by hanjunyi
"""Input/layout range guards shared by experimental C backends.

Guards reject out-of-range inputs before transferring them. They do not promise
that all intermediate device MACs are overflow-free; optional state diagnostics
and sequence tests are still necessary for long contexts.
"""
import numpy as np


def require_fp16_range(values, label):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(label + ' contains NaN/Inf')
    if np.any(np.abs(values) > np.finfo(np.float16).max):
        raise ValueError(label + ' exceeds FP16 representable range; C does not silently rescale state')
    return np.ascontiguousarray(values)


def scaled_norm_rows(values, epsilon_channel, target=8.0):
    """Host layout adjustment, not a CPU norm/rsqrt substitute.

    Put the constant epsilon contribution in channel128 of each512-wide row,
    then choose an exact binary power per row. This changes format/range only;
    actual reduction/normalization remains on the device.
    """
    source = require_fp16_range(values, 'C normalization source').reshape(32, 128)
    padded = np.zeros((32, 512), dtype=np.float32)
    padded[:, :128] = source
    padded[:, 128] = epsilon_channel
    maximum = np.max(np.abs(padded[:, :129]), axis=-1, keepdims=True)
    exponent = np.clip(np.floor(np.log2(target / np.maximum(maximum, 1e-30))), -8, 20)
    padded *= np.exp2(exponent)
    return require_fp16_range(padded, 'C normalization padded/scaled input')


def recurrent_inputs(query, key, value, alpha, beta):
    query = require_fp16_range(query, 'C query').reshape(32, 128)
    key = require_fp16_range(key, 'C key').reshape(32, 128)
    value = require_fp16_range(np.asarray(value, dtype=np.float32) * 1024., 'C scaled value').reshape(32, 128)
    alpha = require_fp16_range(alpha, 'C alpha').reshape(32)
    beta = require_fp16_range(beta, 'C beta').reshape(32)
    if np.any(alpha < 0) or np.any(alpha > 1.001) or np.any(beta < 0) or np.any(beta > 1.001):
        raise ValueError('C decay/update gates outside expected [0,1] range')
    # Native recurrent kernel applies these fixed scales when packing.
    require_fp16_range(query * 16., 'C scaled query')
    return query, key, value / 1024., alpha, beta
