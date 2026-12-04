# Created by hanjunyi
"""Explicit 32-port/256-bit feature and signed INT4 weight layouts."""
import numpy as np

PORTS = 32
PORT_STRIDE = 1 << 28


def pack_feature(values):
    x = np.asarray(values, dtype='<f2')
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Feature must be finite [tokens,channels]')
    tokens, channels = x.shape
    padded = (channels + 511) // 512 * 512
    a = np.zeros((tokens, padded), dtype='<f2')
    a[:, :channels] = x
    # HBM row: [channel block, token, port, sixteen FP16 lanes].
    return np.ascontiguousarray(a.reshape(tokens, -1, PORTS, 16)
                               .transpose(2, 1, 0, 3))


def unpack_feature(ports, channels, tokens=1):
    a = np.asarray(ports, dtype='<f2').reshape(PORTS, -1, tokens, 16)
    return np.ascontiguousarray(a.transpose(2, 1, 0, 3)
                               .reshape(tokens, -1)[:, :channels])


def packed_weight_bytes(chout, chin):
    rows = (chout + 31) // 32
    padded_in = (chin + 127) // 128 * 128
    return rows * (padded_in // 2 + 32 * ((padded_in + 2047) // 2048))


def pack_weight(qweight, scales):
    """Per output row: [16 scales FP16, <=2048 signed INT4 inputs] per group.

    qweight is NOT GPTQ packed int32: it is one signed integer per weight.
    Output row r lives in port r%32, record r//32. Two's-complement low nibble
    is used (no +8 zero-point). FP16-export-underflowed zero scales contribute
    zero even when the exported integer is nonzero; preserve both source arrays.
    """
    q = np.asarray(qweight)
    s = np.asarray(scales, dtype='<f2')
    if q.ndim != 2 or s.shape != (q.shape[0], (q.shape[1] + 127) // 128):
        raise ValueError('Invalid weight or scale dimensions')
    if np.any(q < -7) or np.any(q > 7) or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError('Invalid signed INT4 values or scales')
    if not np.issubdtype(q.dtype, np.integer):
        raise ValueError('Weights must be integers')
    chout, chin = q.shape
    pin = (chin + 127) // 128 * 128
    pout = (chout + 31) // 32 * 32
    qp = np.zeros((pout, pin), dtype=np.uint8)
    qp[:chout, :chin] = np.bitwise_and(q, 15).astype(np.uint8)
    sp = np.zeros((pout, (pin + 127) // 128), dtype='<f2')
    sp[:chout, :s.shape[1]] = s
    records = []
    for start in range(0, pin, 2048):
        length = min(2048, pin - start)
        scale = np.zeros((pout, 16), dtype='<f2')
        ng = length // 128
        scale[:, :ng] = sp[:, start // 128:start // 128 + ng]
        w = qp[:, start:start + length]
        packed = (w[:, 0::2] | (w[:, 1::2] << 4))
        records.extend([scale.view(np.uint8).reshape(pout, 32), packed])
    rows = np.concatenate(records, axis=1)
    result = np.ascontiguousarray(rows.reshape(-1, PORTS, rows.shape[1]).transpose(1, 0, 2))
    assert result[0].nbytes == packed_weight_bytes(chout, chin)
    return result.reshape(PORTS, -1)


def unpack_weight(ports, chout, chin):
    """Independent inverse used for packer verification and CPU reference."""
    pin = (chin + 127) // 128 * 128
    record_bytes = pin // 2 + 32 * ((pin + 2047) // 2048)
    p = np.asarray(ports, dtype=np.uint8).reshape(PORTS, -1, record_bytes)
    rows = np.ascontiguousarray(p.transpose(1, 0, 2)).reshape(-1, record_bytes)[:chout]
    q = np.zeros((chout, pin), dtype=np.int8)
    s = np.zeros((chout, pin // 128), dtype='<f2')
    offset = 0
    for start in range(0, pin, 2048):
        length = min(2048, pin - start)
        scale = np.ascontiguousarray(rows[:, offset:offset + 32]).view('<f2')
        s[:, start // 128:(start + length) // 128] = scale[:, :length // 128]
        offset += 32
        packed = rows[:, offset:offset + length // 2]
        lo, hi = packed & 15, packed >> 4
        q[:, start:start + length:2] = np.where(lo >= 8, lo.astype(np.int16) - 16, lo)
        q[:, start + 1:start + length:2] = np.where(hi >= 8, hi.astype(np.int16) - 16, hi)
        offset += length // 2
    return q[:, :chin], s


def identity_bn(chout, multiplier=1.0):
    """Eight FP32 words per HBM row, low half bias=0, high half FP16 scale."""
    count = ((chout + 255) // 256) * 8
    scale = np.array(multiplier, dtype='<f2').view('<u2').item()
    return np.full((PORTS, count), np.uint32(scale << 16), dtype='<u4')
