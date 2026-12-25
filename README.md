# Inference Notebook: lab code

The scripts used in the labs of Inference Notebook, a course in running language models well: predict a number, measure it, explain the gap. The lessons that go with them are on the course site. The scripts stand on their own.

**State of testing.** Everything here has been run on a laptop against the stand-in servers in this repository. **None of it has been run on a rented GPU yet**, so there are no measured results here. The vLLM change has not been run in a vLLM checkout, and the Kubernetes files have not been applied to a cluster.

| Folder | What it does | Needs |
|---|---|---|
| `first-pod` | `measure.py` starts N streams at once and reports time to first token and decode speed | Python 3 |
| `three-engines` | `overhead.py` turns those speeds into time per step, next to the bandwidth ceiling | Python 3 |
| `loadgen` | `loadgen.py` sends requests at fixed times whether or not earlier ones came back, and reports goodput | Python 3 |
| `goodput` | `knee.py` finds the highest rate that still meets the objective, in one or two result files | Python 3 |
| `fp8` | `quality.py` asks two models the same 40 questions and compares the answers | Python 3 |
| `speculative` | `sweep.py` compares decode speed with and without speculative decoding | Python 3 |
| `laptop-cluster` | A fake engine with vLLM's metric names, a load script, and Kubernetes files for autoscaling on the queue | Python 3; Docker, kind and KEDA for the cluster |
| `toy-engine` | A small Llama-shaped engine in NumPy: forward pass, KV cache, quantised weights, batching server | Python 3, NumPy |
| `vllm-change` | A one-line change to vLLM 0.35.0's cache and a test that measures its effect | A vLLM 0.35.0 checkout |

"Python 3" means the standard library only.

## Try it without a GPU

Start a server that streams made-up tokens, then measure it:

```sh
python3 first-pod/fake_server.py --port 8011 --tokens-per-second 50 &
python3 first-pod/measure.py --url http://127.0.0.1:8011 --model fake --streams 4
```

Watch goodput collapse when requests arrive faster than they finish:

```sh
python3 loadgen/fake_server.py --port 8012 --slots 8 --tokens-per-second 50 &
python3 loadgen/loadgen.py --url http://127.0.0.1:8012 --model fake --rates 2,3,4,5 --duration 10
```

Check the toy engine against a slow, separate implementation of the same model:

```sh
python3 -m pip install numpy
cd toy-engine && python3 test_engine.py
```

Stop the servers with `kill %1 %2`.

## Using them on a rented GPU

Point `--url` at your own endpoint and put its key in `LAB_KEY`. The scripts send the key only to that address. You pay for the GPU until you stop it, so stop it when you are done.

## Licence

MIT, see `LICENSE`. The patch in `vllm-change` changes Apache 2.0 code and keeps that licence, see `vllm-change/NOTICE.md`.
