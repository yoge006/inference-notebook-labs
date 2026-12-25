"""Weight quantisation for the toy engine: a scale per row, integer matrices, 4-bit packing."""
import numpy as np


def quantise_rows(matrix, bits=8):
    """Each row gets its own scale so that its largest weight lands on the top integer level.
    Returns (integers as int8, scales as float32 [rows, 1])."""
    top = 2 ** (bits - 1) - 1  # 127 for 8 bits, 7 for 4 bits
    scale = np.abs(matrix).max(axis=1, keepdims=True) / top
    scale[scale == 0] = 1.0  # a row of zeros stays zeros
    q = np.clip(np.round(matrix / scale), -top, top).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantise(q, scale):
    return q.astype(np.float32) * scale


def matmul_w8(x, q, scale):
    """Integer weights, float activations: y = (x . q) * scale. x: [n, in]. Returns [n, out]."""
    return (x @ q.T.astype(np.float32)) * scale[:, 0]


def matmul_w8a8(x, q, scale):
    """Integer weights and integer activations. Sums are exact in int32; one multiply per output rescales."""
    x_scale = np.abs(x).max() / 127
    xq = np.clip(np.round(x / x_scale), -127, 127).astype(np.int32)
    total = xq @ q.T.astype(np.int32)  # every product fits: 127 * 127 * in < 2**31 for in < 133,000
    return total.astype(np.float32) * (x_scale * scale[:, 0])


def pack4(q):
    """Two 4-bit values (-8 to 7) to a byte. Returns bytes of length ceil(size / 2)."""
    flat = (q.reshape(-1).astype(np.int16) & 0xF).astype(np.uint8)
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


def unpack4(data, shape):
    packed = np.frombuffer(data, np.uint8)
    flat = np.empty(packed.size * 2, np.int8)
    flat[0::2], flat[1::2] = packed & 0xF, packed >> 4
    flat = np.where(flat > 7, flat - 16, flat).astype(np.int8)  # the top bit is the sign
    return flat[: int(np.prod(shape))].reshape(shape)


def quantise_model(w, bits=8):
    """Replace every projection matrix inside the blocks with its quantised-then-restored copy.
    The embedding table, the norms and the output head stay as they are."""
    out = dict(w)
    for name, a in w.items():
        if name.endswith("_proj.weight"):
            out[name] = dequantise(*quantise_rows(a, bits))
    return out
