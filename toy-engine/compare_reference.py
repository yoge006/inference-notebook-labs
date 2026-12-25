#!/usr/bin/env python3
"""Check the toy engine against the reference implementation, on a real small model.

This needs what the engine itself does not: PyTorch, transformers and a
download of about 270 MB. The course's own tests do not run it.

    python3 -m pip install torch transformers
    python3 compare_reference.py
"""
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import safetensors_io
from generate import generate
from model import forward

REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"  # the commit this lesson was written against
PROMPT = "The capital of France is"
NEW = 20

cfg = safetensors_io.config_from_hf(hf_hub_download(REPO, "config.json", revision=REVISION))
w = safetensors_io.load(hf_hub_download(REPO, "model.safetensors", revision=REVISION))
tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
reference = AutoModelForCausalLM.from_pretrained(REPO, revision=REVISION, dtype=torch.float32).eval()

ids = tokenizer(PROMPT)["input_ids"]
ours = forward(cfg, w, ids)
with torch.no_grad():
    theirs = reference(torch.tensor([ids])).logits[0].numpy()
print(f"{len(ids)} prompt tokens, largest logit gap {np.abs(ours - theirs).max():.1e}")

mine, _ = generate(cfg, w, ids, NEW, temperature=0)
tokens = list(ids)
with torch.no_grad():
    for _ in range(NEW):  # greedy, recomputing the whole prefix: slow and hard to get wrong
        tokens.append(int(reference(torch.tensor([tokens])).logits[0, -1].argmax()))
print("ours:     ", repr(tokenizer.decode(mine)))
print("reference:", repr(tokenizer.decode(tokens[len(ids) :])))
print("token for token:", mine == tokens[len(ids) :])
