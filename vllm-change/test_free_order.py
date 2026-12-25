"""What does the order of freed blocks do to prefix reuse? (vLLM 0.35.0)

Save this file as tests/v1/core/test_free_order.py in a vLLM checkout at the
v0.35.0 tag, then run it from the top of the checkout:

    pytest -s -v tests/v1/core/test_free_order.py

It builds a KV cache manager with 10 usable blocks of 16 tokens and no model, so
it needs no GPU. A first request of 87 tokens runs and is freed. An unrelated
request then takes some blocks. The measurement is how many tokens of the first
prompt a repeat of it can still find in the cache.

On unmodified code the freed chain is queued tail first, and the numbers should
match TAIL_FIRST. After the one-line change in free_order.patch the chain is
queued head first. Run again with EXPECT=head to check the other prediction:

    EXPECT=head pytest -s -v tests/v1/core/test_free_order.py

Written against the helpers in tests/v1/core/test_prefix_caching.py at the tag.
The course authors have not run it: treat a failure as something to explain.
"""
import os

import pytest

from vllm.utils.hashing import sha256

from .test_prefix_caching import make_kv_cache_config, make_kv_cache_manager, make_request

pytestmark = pytest.mark.cpu_test

BLOCK = 16
FIRST_PROMPT = 5 * BLOCK + 7  # 87 tokens: five full blocks and one with 7 tokens

# blocks the unrelated request takes -> tokens of the first prompt still found
TAIL_FIRST = {5: 80, 6: 64, 7: 48, 8: 32, 9: 16}
HEAD_FIRST = {5: 80, 6: 0, 7: 0, 8: 0, 9: 0}
FREE_LIST = {"tail": [6, 7, 8, 9, 10, 5, 4, 3, 2, 1], "head": [6, 7, 8, 9, 10, 1, 2, 3, 4, 5]}

EXPECT = os.environ.get("EXPECT", "tail")
EXPECTED = TAIL_FIRST if EXPECT == "tail" else HEAD_FIRST


def run_and_free_first_request():
    """A fresh manager in which the 87-token request has run and been freed."""
    manager = make_kv_cache_manager(
        make_kv_cache_config(BLOCK, 11),  # block 0 is a placeholder, so 10 are usable
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=BLOCK,
    )
    first = make_request("first", list(range(FIRST_PROMPT)), BLOCK, sha256)
    computed, hit, _ = manager.get_computed_blocks(first)
    assert hit == 0
    blocks = manager.allocate_slots(first, FIRST_PROMPT, len(computed.blocks[0]) * BLOCK, computed)
    assert blocks is not None and len(blocks.blocks[0]) == 6
    manager.free(first)
    return manager


def free_list(manager):
    return [block.block_id for block in manager.block_pool.free_block_queue.get_all_free_blocks()]


def tokens_still_found(taken_blocks):
    """Tokens of the first prompt a repeat finds after an unrelated request took `taken_blocks` blocks."""
    manager = run_and_free_first_request()
    other_tokens = list(range(10_000, 10_000 + taken_blocks * BLOCK))  # shares nothing with the first prompt
    other = make_request("other", other_tokens, BLOCK, sha256)
    computed, hit, _ = manager.get_computed_blocks(other)
    assert hit == 0
    assert manager.allocate_slots(other, len(other_tokens), len(computed.blocks[0]) * BLOCK, computed) is not None
    again = make_request("again", list(range(FIRST_PROMPT)), BLOCK, sha256)
    _, found, _ = manager.get_computed_blocks(again)
    return found


def test_free_list_order():
    order = free_list(run_and_free_first_request())
    print(f"\nfree list after the first request is freed: {order}")
    assert order == FREE_LIST[EXPECT]


def test_tokens_still_found():
    measured = {taken: tokens_still_found(taken) for taken in EXPECTED}
    print("\nblocks taken  tokens still found  predicted")
    for taken, found in measured.items():
        print(f"{taken:12d}  {found:18d}  {EXPECTED[taken]:9d}")
    print(f"total over the five cases: {sum(measured.values())} (predicted {sum(EXPECTED.values())})")
    assert measured == EXPECTED
