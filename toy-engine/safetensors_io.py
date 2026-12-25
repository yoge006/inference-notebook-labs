"""Read and write the safetensors file format with the standard library and NumPy.

The format: 8 bytes holding the header length N (unsigned, little-endian), N bytes
of JSON naming each tensor's dtype, shape and byte range, then the tensors' bytes.
"""
import json
import struct

import numpy as np

from model import Config

DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1", "U8": "u1", "BOOL": "?"}


def save(path, tensors):
    header, chunks, at = {}, [], 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a)
        code = next(code for code, dtype in DTYPES.items() if np.dtype(dtype) == a.dtype.newbyteorder("<"))
        header[name] = {"dtype": code, "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        chunks.append(a.astype(a.dtype.newbyteorder("<")).tobytes())
        at += a.nbytes
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)  # pad so the data starts on an 8-byte boundary
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(chunks))


def load(path):
    """Every tensor in the file as float32 or its own integer type. BF16 is widened to float32."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        raw = data[begin:end]
        if info["dtype"] == "BF16":
            # bfloat16 is the top 16 bits of a float32: put 16 zero bits below it.
            a = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        else:
            a = np.frombuffer(raw, DTYPES[info["dtype"]])
            if a.dtype.kind == "f":
                a = a.astype(np.float32)
        tensors[name] = a.reshape(info["shape"])
    return tensors


def config_from_hf(path):
    """Build a Config from a Llama-family config.json. Refuses what this engine does not implement."""
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    if c.get("model_type") != "llama" or c.get("hidden_act") != "silu" or c.get("rope_scaling") or c.get("attention_bias"):
        raise ValueError("This engine reads plain Llama-family configs: silu, no rope scaling, no attention bias.")
    return Config(
        vocab=c["vocab_size"],
        dim=c["hidden_size"],
        layers=c["num_hidden_layers"],
        heads=c["num_attention_heads"],
        kv_heads=c["num_key_value_heads"],
        mlp_dim=c["intermediate_size"],
        rope_theta=float(c["rope_theta"]),
        eps=float(c["rms_norm_eps"]),
        tied=bool(c.get("tie_word_embeddings", False)),
    )
