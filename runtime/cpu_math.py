# Created by hanjunyi
"""Scheme A CPU math. State is FP32; FPGA boundaries are explicit in runner."""
import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    t = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + t), t / (1 + t)).astype(np.float32)


def silu(x):
    x = np.asarray(x, dtype=np.float32)
    return x * sigmoid(x)


def rms_norm(x, weight, eps=1e-6, zero_centered=True):
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if zero_centered:
        w = 1 + w
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def top8(logits):
    x = np.asarray(logits, dtype=np.float32).reshape(256)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite router logits')
    # FP32 softmax followed by top8 normalization; ID order resolves exact ties.
    scores = np.exp(x - np.max(x))
    scores /= scores.sum()
    ids = np.argsort(-scores, kind='stable')[:8]
    selected = scores[ids]
    return ids, selected / selected.sum()


def partial_rope(x, position, theta=10000000., rotary_dim=64):
    x = np.asarray(x, dtype=np.float32)
    freq = position / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    cos = np.tile(np.cos(freq), 2)
    sin = np.tile(np.sin(freq), 2)
    rot = x[..., :rotary_dim]
    half = rotary_dim // 2
    rotated = np.concatenate((-rot[..., half:], rot[..., :half]), axis=-1)
    out = x.copy()
    out[..., :rotary_dim] = rot * cos + rotated * sin
    return out


class GDN:
    def __init__(self, conv_weight, a_log, dt_bias, norm_weight, eps=1e-6):
        self.conv = np.asarray(conv_weight, dtype=np.float32).reshape(8192, 4)
        self.rate = np.exp(np.asarray(a_log, dtype=np.float32).reshape(32))
        self.dt = np.asarray(dt_bias, dtype=np.float32).reshape(32)
        self.norm = np.asarray(norm_weight, dtype=np.float32).reshape(128)
        self.eps = eps
        self.reset()

    def reset(self):
        self.history = np.zeros((3, 8192), dtype=np.float32)
        self.state = np.zeros((32, 128, 128), dtype=np.float32)
        self.position = 0

    def step(self, raw_qkv, z, a, b):
        raw = np.asarray(raw_qkv, dtype=np.float32).reshape(8192)
        window = np.concatenate((self.history, raw[None, :]), axis=0)
        mixed = silu(np.sum(window * self.conv.T, axis=0))
        self.history[:-1] = self.history[1:]
        self.history[-1] = raw
        q = mixed[:2048].reshape(16, 128)
        k = mixed[2048:4096].reshape(16, 128)
        v = mixed[4096:].reshape(32, 128)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + self.eps)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + self.eps)
        q = np.repeat(q, 2, axis=0) / np.sqrt(np.float32(128))
        k = np.repeat(k, 2, axis=0)
        beta = sigmoid(b).reshape(32, 1)
        g = -self.rate * np.logaddexp(0, np.asarray(a, dtype=np.float32).reshape(32) + self.dt)
        self.state *= np.exp(g)[:, None, None]
        prediction = np.sum(self.state * k[:, :, None], axis=1)
        delta = (v - prediction) * beta
        self.state += k[:, :, None] * delta[:, None, :]
        y = np.sum(self.state * q[:, :, None], axis=1)
        out = rms_norm(y, self.norm, self.eps, zero_centered=False) * silu(np.asarray(z).reshape(32, 128))
        self.position += 1
        if not np.isfinite(out).all() or not np.isfinite(self.state).all():
            raise ValueError('Nonfinite GDN state/output')
        return out.reshape(4096)


class FullAttention:
    def __init__(self, q_norm, k_norm, eps=1e-6, max_tokens=2048):
        self.q_norm = np.asarray(q_norm, dtype=np.float32).reshape(256)
        self.k_norm = np.asarray(k_norm, dtype=np.float32).reshape(256)
        self.eps = eps
        self.max_tokens = max_tokens
        self.reset()

    def reset(self):
        self.keys = np.zeros((self.max_tokens, 2, 256), dtype=np.float32)
        self.values = np.zeros_like(self.keys)
        self.position = 0

    def prepare(self, q_gate, k, v):
        if self.position >= self.max_tokens:
            raise ValueError('Full attention context capacity exceeded')
        qg = np.asarray(q_gate, dtype=np.float32).reshape(16, 512)
        q = rms_norm(qg[:, :256], self.q_norm, self.eps)
        gate = sigmoid(qg[:, 256:])
        k = rms_norm(np.asarray(k).reshape(2, 256), self.k_norm, self.eps)
        q = partial_rope(q, self.position)
        k = partial_rope(k, self.position)
        self.keys[self.position] = k
        self.values[self.position] = np.asarray(v).reshape(2, 256)
        self.position += 1
        return q, gate

    def step(self, q_gate, k, v):
        q, gate = self.prepare(q_gate, k, v)
        keys = np.repeat(self.keys[:self.position], 8, axis=1)
        values = np.repeat(self.values[:self.position], 8, axis=1)
        scores = np.einsum('hd,thd->ht', q, keys) / np.float32(16)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        return (np.einsum('ht,thd->hd', probs, values) * gate).reshape(4096)
