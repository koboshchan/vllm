# Lumine fast image path

Experimental opt-in single-GPU adapter for the Nov17 LFM3-VL action15 checkpoint.
No vLLM core files are changed. Uses the public `image_embeds` interface and the
existing authenticated Lumine session API. Never executes inputs itself.

## Setup

Use a dedicated environment with vLLM 0.34.0, transformers 5.22.1 and compatible
torch/torchvision. The fork's current upstream HEAD is not required to rebuild
CUDA extensions. Clone [Lumine](https://github.com/koboshchan/Lumine) at
[commit 8dbe06954fb8534939dd7d523f9b2e326cfa9ff2](https://github.com/koboshchan/Lumine/commit/8dbe06954fb8534939dd7d523f9b2e326cfa9ff2)
(branch `fast-gpu-image-processor`) for the validated prompt builder,
decoder bounds, action parser and authenticated session adapter.

```sh
export PYTHONPATH=/path/to/Lumine/training/lfm3:/path/to/Lumine
export LUMINE_SERVE_KEY="$(openssl rand -hex 32)"
python examples/lumine_fast/server.py --checkpoint /trusted/local/checkpoint
```

Runs on loopback and a random port unless `--port` is supplied. Use an SSH tunnel,
not a public listener. The checkpoint's custom HF Python code is trusted code.
Neither raw client embeddings nor remote media URLs are accepted by this adapter.

## API

The existing `/v1/session/step` API accepts a new 640x360 RGB PNG data URL plus
acknowledgement of the previous action. Authenticate every request with
`Authorization: Bearer $LUMINE_SERVE_KEY`. Send this JSON schema:

```json
{
  "session_id": "0123456789abcdef0123456789abcdef",
  "request_id": "1123456789abcdef0123456789abcdef",
  "frame": "data:image/png;base64,...",
  "last_executed_action": null,
  "executed_action_id": null
}
```

On later steps, echo the actual executed action and returned action ID, not the
proposed action if execution failed. The server retains acknowledged action
history. The response contains `action`, `action_id`, `session_id`, and
`protocol`. Reset with `POST /v1/session/reset` and `{"session_id": "..."}`.
The adapter preserves strict action validation, bounded request decoding,
serialized admission, duplicate request rejection and session expiry from Lumine.
A failed inference never acknowledges an action.

## Cache and compatibility

Batched uint8 CUDA bicubic antialias replaces HF's CPU pixel path. Smart resize,
normalization, patch order, temporal duplication and image grids follow the exact
checkpoint processor. CUDA and CPU integer interpolation may differ slightly.
There is no thumbnail generation, tiling, pixel attention mask or spatial shape
output in this checkpoint.

The 128 MiB LRU keys decoded RGB SHA256 plus resolution, within one immutable
checkpoint/processor instance. Each new frame and each new thumbnail resolution
is a real encoder miss. Eviction causes recomputation, not identity substitution.
Frame IDs supplied by a caller are never trusted as cache identities. Decoded
frames and prompt identity caches are also bounded. Single trusted principal
only, not a multi-tenant service. Restart for model/config changes.

Features are produced by an independent HF BF16 vision tower/projector, then
copied through CPU for the public vLLM multiprocess API. This duplicates the vision
weights and includes real transfer/assembly overhead. It is deliberately simpler
than patching worker internals. The worker-native encoder remains loaded but is
bypassed for precomputed features. Prefix and native processor caches stay off.

## Validation

```sh
PYTHONPATH=examples/lumine_fast:$PYTHONPATH python -m unittest discover \
  -s examples/lumine_fast -p 'test_*.py'
```

CPU processor parity is exact on all 64 pinned prompts, including expanded prompt
IDs, shapes and metadata. Seven processor/cache/backend boundary unit tests and
four inherited HTTP/session tests pass. Compile and Ruff checks pass. Pre-commit
passes except the unrelated whole-tree dead-code hook, which cannot resolve all
references in this sparse checkout and was explicitly skipped after its failure.

The same L4 completed fresh HF64, native vLLM64, custom64 and chronological
cache64 comparisons. The custom path matched native vLLM on all 64 pinned and
all 64 sequential prompts. Both pinned vLLM paths matched HF on 62/64 prompts
after terminal EOS removal. This measures agreement, not task accuracy.

Median milliseconds include prompt preparation and frontend-visible first token.
HF first-token/decode measurements include synchronization instrumentation;
HF total latency uses the paired uninstrumented generation. Input sample lookup
is included by HF but excluded from the prepared-sample vLLM prompt timer.
These are local inference measurements, not network or application latency.

| Workload | First token ms | Decode tokens/s | Total ms |
| --- | --- | --- | --- |
| HF pinned64 | 806.0 | 26.7 | 1547.4 |
| Native vLLM pinned cold64 | 707.4 | 67.8 | 1020.7 |
| Custom pinned cold64 | 668.7 | 67.7 | 975.5 |
| Native vLLM sequential warm63 | 335.2 | 68.3 | 640.9 |
| Custom sequential warm63 | 248.3 | 68.3 | 556.5 |

The sequential workload is different from the pinned selection and must not be
compared directly to pinned HF. Its first cold step had zero hits and five real
misses, with custom first token 228.2 ms and total 590.5 ms versus native 268.8 ms
and 630.9 ms. The complete replay had 597 hits and 71 misses. Every subsequent
step had at least one real miss; peak feature cache use was 62,088,872 bytes.
Pinned custom features were recomputed on every prompt, without cache reuse.

CUDA pixel differences versus the HF CPU processor had maximum absolute error
0.0862745 and mean absolute error 0.000302236. Metadata, grids, shapes and expanded
prompt IDs matched exactly. GPU pixels are not bit-identical. Custom decode is
not faster than native vLLM; its gain comes from preparation and vision reuse.
The adapter remains experimental and disabled by default.

The successful run consumed 0.68 visible CU, with a conservative wall-time upper
bound of 0.746 CU. All prior loop attempts failed before allocation. Fresh global
inventory confirmed zero sessions, zero assignments, zero usage rate, no local
8080 listener and no remaining controller or watchdog.

The benchmark source and aggregate audit are in `benchmark/`. Source paths use
a disposable Colab `/content` layout. Provide the pinned Lumine checkout at
`/content/Lumine`, this adapter at `/content/fork/lumine_fast`, and copy the
benchmark files to `/content`. With a private read-only HF token in
`/content/hf-token.txt`, run `prepare_eval.py`, `hf_eval.py`, then `bench.py`.
The HF stage creates the current-run `/content/baseline.json`; never reuse a
historical baseline. The preparation stage verifies checkpoint and dataset
hashes. Checkpoint custom Python is trusted executable code. The scripts do not
allocate or tear down a runtime; an external budget watchdog and verified
teardown are required. They do not train, write to HF, or execute game inputs.
