# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned read-only benchmark, then chronological newest-frame replay."""

import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path("/content/lumine-eval")
REPO = Path("/content/Lumine")
OUT = Path("/content/results")
sys.path[:0] = [str(REPO / "training/lfm3"), str(REPO)]
sys.path.insert(0, "/content/fork/lumine_fast")
import torch  # noqa: E402
from backend import FastBackend  # noqa: E402
from datasets import Image, load_dataset  # noqa: E402
from observe import observe  # noqa: E402
from serve import encode_prompt, load_checkpoint_processor  # noqa: E402
from serve_vllm import PromptBuilder  # noqa: E402
from train import HistoryDataset  # noqa: E402

from vllm import SamplingParams  # noqa: E402
from vllm.sampling_params import RequestOutputKind  # noqa: E402


def sync():
    torch.cuda.synchronize()  # noqa: TID251


def stats(x):
    x = sorted(x)
    return {
        "n": len(x),
        "mean": statistics.mean(x),
        "median": statistics.median(x),
        "p95": x[math.ceil(0.95 * len(x)) - 1],
    }


def timed(fn):
    sync()
    t = time.perf_counter()
    x = fn()
    sync()
    return x, time.perf_counter() - t


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    ck = ROOT / "lumine-lfm3-colab-test-1h"
    p, policy = load_checkpoint_processor(ck)
    data = load_dataset(
        "parquet",
        data_files={"validation": str(ROOT / "data/data/validation*.parquet")},
    )["validation"]
    data = data.cast_column("image", Image(decode=False)).cast_column(
        "thumbnail", Image(decode=False)
    )
    ds = HistoryDataset(data, policy, ROOT / "data/expanded.sqlite", "validation")
    allids = list(ds.ids)
    ds.ids = [allids[i] for i in sorted(random.Random(42).sample(range(len(ds)), 256))]
    assert (
        hashlib.sha256(json.dumps(ds.ids).encode()).hexdigest()
        == "10d4f2811c5012cbf8e7acaf545a651d890bc54f4b7fd2b7bead3d77dacc6bb8"
    )
    ds.ids = ds.ids[:64]
    baseline = json.loads(Path("/content/baseline.json").read_text())
    assert ds.ids == [x["id"] for x in baseline]
    backend = FastBackend(ck, timing=True)
    fast = backend.preprocessor
    cache = backend.features
    engine = backend.engine
    builder = PromptBuilder(p, policy, None, fast=True)
    params = SamplingParams(
        temperature=0,
        max_tokens=96,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    eos = json.loads((ck / "generation_config.json").read_text()).get(
        "eos_token_id", 124900
    )
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(p.tokenizer.pad_token_id)

    def trim(x):
        x = list(x)
        while x and x[-1] in eos:
            x.pop()
        return x

    def generate(raw, rendered, embeds=None):
        if embeds is not None:
            raw = {"prompt": raw["prompt"], "multi_modal_data": {"image": embeds}}
        with observe(engine, cumulative=RequestOutputKind.CUMULATIVE) as observation:
            sync()
            started = time.perf_counter()
            out = engine.generate(
                [raw],
                params,
                use_tqdm=False,
                tokenization_kwargs={"add_special_tokens": False},
            )[0]
            sync()
            wall = time.perf_counter() - started
        assert observation["first"] is not None, "No streaming token observed"
        observed_ttft = observation["first"] - started
        assert 0 < observed_ttft <= wall

        assert out.prompt_token_ids == rendered["prompt_token_ids"], (
            "Expanded token drift"
        )
        c = out.outputs[0]
        m = out.metrics
        if m is None:
            raise RuntimeError(
                "Request metrics unavailable: instantiate FastBackend(timing=True)"
            )
        assert c.token_ids and c.finish_reason != "error"
        # Native first_token_latency is same-clock, not first-arrival mixed clocks.
        ttft = getattr(m, "first_token_latency", None)
        if ttft is None:
            ttft = m.first_token_ts - m.scheduled_ts
        generated = getattr(m, "num_generation_tokens", len(c.token_ids))
        decode = (
            (m.last_token_ts - m.first_token_ts) / (generated - 1)
            if generated > 1
            else None
        )
        return {
            "decode_per_token_s": decode,
            "tokens_per_s": 1 / decode if decode else None,
            "output_tokens": len(c.token_ids),
            "output_ids": list(c.token_ids),
            "generation_s": wall,
            "engine_ttft_s": ttft,
            "observed_ttft_s": observed_ttft,
            "engine_generated_tokens": generated,
            "prompt_tokens": len(out.prompt_token_ids),
        }

    rows = []
    with torch.inference_mode(), (OUT / "pinned.jsonl").open("w") as f:
        for i in range(64):
            sample = ds[i]
            (raw, rendered, eff), prep = timed(
                lambda sample=sample: builder.prepare(sample)
            )
            images = raw["multi_modal_data"]["image"]
            reference, hft = timed(
                lambda images=images: p.image_processor(
                    images=images, return_tensors="pt"
                )
            )
            gpu, gput = timed(lambda images=images: fast(images))
            diff = (reference["pixel_values"] - gpu["pixel_values"].cpu()).abs()
            assert set(reference) == set(gpu)
            assert torch.equal(reference["image_grid_thw"], gpu["image_grid_thw"])
            assert reference["pixel_values"].shape == gpu["pixel_values"].shape
            assert (
                rendered["prompt_token_ids"]
                == encode_prompt(p, policy, sample)["input_ids"][0].tolist()
            )
            embeds, featuret = timed(lambda images=images: cache(images, cache=False))
            if i < 3:
                generate(raw, rendered)
                generate(raw, rendered, embeds)
            native = generate(raw, rendered)
            custom = generate(raw, rendered, embeds)
            row = {
                "i": i,
                "id": ds.ids[i],
                "frames": len(images),
                "prompt_s": prep,
                "hf_preprocess_s": hft,
                "gpu_preprocess_s": gput,
                "max_abs": diff.max().item(),
                "mean_abs": diff.mean().item(),
                "different_fraction": diff.ne(0).float().mean().item(),
                "feature_prepare_s": featuret,
                "native": native,
                "custom": custom,
                "native_agreement_hf": trim(native["output_ids"])
                == trim(baseline[i]["output_ids"]),
                "custom_agreement_hf": trim(custom["output_ids"])
                == trim(baseline[i]["output_ids"]),
                "custom_agreement_native": trim(custom["output_ids"])
                == trim(native["output_ids"]),
                "native_e2e_ttft_s": prep + native["observed_ttft_s"],
                "custom_e2e_ttft_s": prep + featuret + custom["observed_ttft_s"],
                "native_e2e_total_s": prep + native["generation_s"],
                "custom_e2e_total_s": prep + featuret + custom["generation_s"],
            }
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                "PINNED",
                i + 1,
                row["hf_preprocess_s"],
                row["gpu_preprocess_s"],
                row["custom_agreement_hf"],
                flush=True,
            )
            del reference, gpu, diff, embeds
    # Real sequential replay from validation's next chronological source frames,
    # initialized with causal history from pinned sample zero, not prefilled cache.
    base = ds[0]
    current = base["current"]
    meta = data.remove_columns(["image", "thumbnail", "action"])
    indices = [
        j
        for j, r in enumerate(meta)
        if r["session"] == current["session"]
        and r["timestamp_s"] > current["timestamp_s"]
    ]
    indices.sort(key=lambda j: float(meta[j]["timestamp_s"]))
    replayframes = [current] + [data[j] for j in indices[:63]]
    assert len(replayframes) == 64, "Need exactly 64 chronological frames"
    history = sorted(base["middle"] + base["recent"], key=lambda r: r["timestamp_s"])
    cache.clear()
    builder.decoded.items.clear()
    replay = []
    with torch.inference_mode(), (OUT / "sequential.jsonl").open("w") as f:
        for step, cur in enumerate(replayframes):
            recent = history[-policy["recent_frames"] :]
            cut = recent[0]["timestamp_s"] if recent else cur["timestamp_s"]
            middle = []
            last = None
            for old in history:
                ts = old["timestamp_s"]
                if cur["timestamp_s"] - 60 <= ts < cut and (
                    last is None or ts - last >= 5
                ):
                    middle.append(old)
                    last = ts
            sample = {
                "current": cur,
                "recent": recent,
                "middle": middle,
                "notes": base.get("notes", []),
            }
            (raw, rendered, eff), prep = timed(
                lambda sample=sample: builder.prepare(sample)
            )
            images = raw["multi_modal_data"]["image"]
            hits, misses = cache.hits, cache.misses
            embeds, ft = timed(lambda images=images: cache(images))
            custom = generate(raw, rendered, embeds)
            # This is an actual no-cache generation for the same chronological prompt.
            native = generate(raw, rendered)
            row = {
                "step": step,
                "timestamp_s": cur["timestamp_s"],
                "session": cur["session"],
                "frames": len(images),
                "hits": cache.hits - hits,
                "misses": cache.misses - misses,
                "cache_bytes": cache.bytes,
                "prompt_s": prep,
                "feature_prepare_s": ft,
                "custom": custom,
                "native": native,
                "custom_e2e_ttft_s": prep + ft + custom["observed_ttft_s"],
                "native_e2e_ttft_s": prep + native["observed_ttft_s"],
                "native_e2e_total_s": prep + native["generation_s"],
                "custom_e2e_total_s": prep + ft + custom["generation_s"],
                "agreement_native": trim(custom["output_ids"])
                == trim(native["output_ids"]),
            }
            replay.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                "REPLAY",
                step + 1,
                row["hits"],
                row["misses"],
                row["custom_e2e_ttft_s"],
                flush=True,
            )
            history.append(cur)

    def summarize(records, keys):
        return {k: stats([r[k] for r in records]) for k in keys}

    report = {
        "n": len(rows),
        "selection_hash": hashlib.sha256(json.dumps(ds.ids).encode()).hexdigest(),
        "checkpoint_hashes": {
            q.name: hashlib.file_digest(q.open("rb"), "sha256").hexdigest()
            for q in ck.iterdir()
            if q.is_file()
        },
        "native_agreement_hf": sum(r["native_agreement_hf"] for r in rows),
        "custom_agreement_hf": sum(r["custom_agreement_hf"] for r in rows),
        "custom_agreement_native": sum(r["custom_agreement_native"] for r in rows),
        "max_abs": max(r["max_abs"] for r in rows),
        "mean_abs": statistics.mean(r["mean_abs"] for r in rows),
        "pinned": summarize(
            rows,
            [
                "prompt_s",
                "hf_preprocess_s",
                "gpu_preprocess_s",
                "feature_prepare_s",
                "native_e2e_ttft_s",
                "custom_e2e_ttft_s",
                "custom_e2e_total_s",
                "native_e2e_total_s",
            ],
        ),
        "sequential_n": len(replay),
        "sequential_agreement_native": sum(r["agreement_native"] for r in replay),
        "sequential_cold": replay[0] if replay else None,
        "sequential_warm": summarize(
            replay[1:],
            [
                "prompt_s",
                "feature_prepare_s",
                "custom_e2e_ttft_s",
                "native_e2e_ttft_s",
                "custom_e2e_total_s",
                "native_e2e_total_s",
            ],
        )
        if len(replay) > 1
        else {},
        "pinned_native_generation": {
            k: stats([r["native"][k] for r in rows])
            for k in [
                "generation_s",
                "engine_ttft_s",
                "decode_per_token_s",
                "tokens_per_s",
            ]
        },
        "pinned_custom_generation": {
            k: stats([r["custom"][k] for r in rows])
            for k in [
                "generation_s",
                "engine_ttft_s",
                "decode_per_token_s",
                "tokens_per_s",
            ]
        },
        "sequential_custom_generation": {
            k: stats([r["custom"][k] for r in replay[1:]])
            for k in [
                "generation_s",
                "engine_ttft_s",
                "decode_per_token_s",
                "tokens_per_s",
            ]
        }
        if len(replay) > 1
        else {},
        "total_cache_hits": cache.hits,
        "total_cache_misses": cache.misses,
        "peak_cache_bytes": max(r["cache_bytes"] for r in replay),
        "fork_commit": "9d32f99917cbadb213b9799f3cf86f652930319a",
        "methodology": (
            "Batched GPU uint8 bicubic antialias, CPU metadata; "
            "independent HF BF16 vision+projector and public vLLM "
            "image_embeds with actual D2H/H2D overhead. Pinned64 cold "
            "features per prompt; real chronological replay64 cold fill "
            "then newest frame and any tier misses. Cache hashes decoded "
            "RGB plus resolution, bounded128MiB. No ideal free-feature "
            "timing. No network/controller. CUDA sync includes "
            "hash/decode/preprocess/vision/transfers. Warm pinned3; "
            "replay cold genuinely empty."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print("DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
