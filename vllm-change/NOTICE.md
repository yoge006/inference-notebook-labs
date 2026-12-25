`free_order.patch` quotes and changes lines of vLLM 0.35.0, which is copyright of the vLLM project's contributors and licensed under the [Apache License 2.0](https://github.com/vllm-project/vllm/blob/v0.35.0/LICENSE). The patch is offered under that same licence. It changes the order in which freed cache blocks are queued, to measure what the original order is for. It is an experiment and not a fix.

`test_free_order.py` was written for the lab and is under this repository's MIT licence.
