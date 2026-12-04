# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One read-only inference latency benchmark, no training or HF writes."""

import gc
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
sys.path[:0] = [str(REPO / "training/lfm3"), str(REPO)]
import torch  # noqa: E402
import transformers  # noqa: E402
from datasets import Image as DatasetImage  # noqa: E402
from datasets import load_dataset  # noqa: E402
from serve import encode_prompt  # noqa: E402
from train import HistoryDataset  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

OUT = Path("/content/results")
OUT.mkdir(exist_ok=True)
DEADLINE = time.monotonic() + 3300


def sync():
    torch.cuda.synchronize()  # noqa: TID251


def summary(values):
    if not values:
        return None
    a = sorted(values)
    return dict(
        n=len(a),
        mean=statistics.mean(a),
        median=statistics.median(a),
        p95=a[min(len(a) - 1, math.ceil(0.95 * len(a)) - 1)],
        min=a[0],
        max=a[-1],
    )


class Stream:
    def __init__(self):
        self.times = []
        self.prompt = True

    def put(self, value):
        if self.prompt:
            self.prompt = False
            return
        sync()
        self.times.append(time.perf_counter())

    def end(self):
        pass


class Hooks:
    def __init__(self, model):
        self.times = {}
        self.handles = []
        self.starts = {}
        for name, module in [
            ("vision", model.model.vision_tower),
            ("projector", model.model.multi_modal_projector),
            ("forward", model),
        ]:

            def pre(m, args, key=name):
                sync()
                self.starts[key] = time.perf_counter()

            def post(m, args, output, key=name):
                sync()
                self.times.setdefault(key, []).append(
                    time.perf_counter() - self.starts[key]
                )

            self.handles += [
                module.register_forward_pre_hook(pre),
                module.register_forward_hook(post),
            ]

    def remove(self):
        for h in self.handles:
            h.remove()


def generate(model, prompt, instrument):
    hooks = Hooks(model) if instrument else None
    stream = Stream() if instrument else None
    sync()
    start = time.perf_counter()
    try:
        output = model.generate(
            **prompt,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
            **({"streamer": stream} if stream else {}),
        )
        sync()
        end = time.perf_counter()
        ids = output[0, prompt["input_ids"].shape[-1] :].tolist()
        result = dict(generate_s=end - start, output_tokens=len(ids), output_ids=ids)
        if instrument:
            fs = hooks.times.get("forward", [])
            result.update(
                ttft_s=(stream.times[0] - start if stream.times else None),
                vision_s=sum(hooks.times.get("vision", [])),
                projector_s=sum(hooks.times.get("projector", [])),
                prefill_s=fs[0] if fs else None,
                text_prefill_excluding_vision_projector_s=(
                    fs[0]
                    - sum(hooks.times.get("vision", []))
                    - sum(hooks.times.get("projector", []))
                )
                if fs
                else None,
                decode_forward_s=fs[1:],
                token_intervals_s=[
                    b - a for a, b in zip(stream.times, stream.times[1:])
                ],
                decode_per_token_s=statistics.mean(
                    [b - a for a, b in zip(stream.times, stream.times[1:])]
                )
                if len(stream.times) > 1
                else None,
                forward_calls=len(fs),
            )
        del output
        return result
    finally:
        if hooks:
            hooks.remove()


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    path = ROOT / "lumine-lfm3-colab-test-1h"
    policy = json.loads((path / "training-policy.json").read_text())
    data = load_dataset(
        "parquet",
        data_files={"validation": str(ROOT / "data/data/validation*.parquet")},
    )["validation"]
    data = data.cast_column("image", DatasetImage(decode=False)).cast_column(
        "thumbnail", DatasetImage(decode=False)
    )
    dataset = HistoryDataset(data, policy, ROOT / "data/expanded.sqlite", "validation")
    dataset.ids = [
        dataset.ids[i]
        for i in sorted(random.Random(42).sample(range(len(dataset)), 256))
    ]
    full_hash = hashlib.sha256(json.dumps(dataset.ids).encode()).hexdigest()
    assert (
        full_hash == "10d4f2811c5012cbf8e7acaf545a651d890bc54f4b7fd2b7bead3d77dacc6bb8"
    ), full_hash
    dataset.ids = dataset.ids[:64]
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    assert (
        processor.chat_template
        == (REPO / "training/lfm3/chat_template.jinja").read_text()
    )
    from action_tokens import ACTION_TOKENS

    audit = json.loads((path / "action-token-audit.json").read_text())
    assert len(ACTION_TOKENS) == 15
    for token in ACTION_TOKENS:
        assert processor.tokenizer.encode(token, add_special_tokens=False) == [
            audit[token]["id"]
        ]
    model = (
        AutoModelForImageTextToText.from_pretrained(
            path,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    model.config.use_cache = True
    metadata = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=sys.version,
        device=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        checkpoint="hf://buckets/koboshchan/checkpoints/lumine-lfm3-colab-test-1h/final",
        checkpoint_hashes={
            p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            for p in path.iterdir()
            if p.is_file()
        },
        full256_selection_hash=full_hash,
        selection_hash=hashlib.sha256(json.dumps(dataset.ids).encode()).hexdigest(),
        ids=dataset.ids,
        policy=policy,
        methodology=(
            "batch1 BF16 sdpa greedy max96 cache on; exact eval "
            "encode_prompt; 3 warmups per variant. CUDA synchronize "
            "before and after vision/projector/forward and first-token "
            "streamer timestamps. Instrumentation adds per-forward "
            "synchronization; paired uninstrumented generate supplied. "
            "Preprocess includes exact template re-encoding and history "
            "trimming, PIL decode/processor. No network or application "
            "overhead. EOS included in output token count."
        ),
        skipped={
            "KV_prefix_reuse": (
                "Not safe across arbitrary validation frames with changed "
                "tier positions and recurrent cache; not implemented or "
                "claimed."
            ),
            "compile_fp8_int8": (
                "Excluded to keep single inference run bounded and preserve "
                "eval baseline numerical behavior."
            ),
        },
    )
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    records = []
    baseline_outputs = {}
    if (OUT / "samples.jsonl").exists():
        for line in (OUT / "samples.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["variant"] == "baseline":
                baseline_outputs[r["i"]] = r["output_ids"]
    # Profile CPU image-processor calls within unchanged encode_prompt.
    image_times = []
    original = processor.image_processor.preprocess

    def image_preprocess(*args, **kwargs):
        t = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            image_times.append(time.perf_counter() - t)

    processor.image_processor.preprocess = image_preprocess
    result = (
        json.loads((OUT / "results.json").read_text())
        if (OUT / "results.json").exists()
        else dict(metadata=metadata, variants={})
    )
    variants = ["baseline"]
    with torch.inference_mode():
        for variant in variants:
            config = dict(policy)
            if variant == "images320":
                config["frame_width"] = 320
            rows = []
            for warm in range(3):
                sample = dataset[warm]
                if variant == "history4":
                    sample = dict(sample, recent=sample["recent"][-4:])
                prompt = encode_prompt(processor, config, sample).to("cuda")
                generate(model, prompt, False)
                del prompt, sample
            gc.collect()
            torch.cuda.empty_cache()  # noqa: TID251
            torch.cuda.reset_peak_memory_stats()  # noqa: TID251
            for i in range(64):
                if time.monotonic() > DEADLINE:
                    result["deadline_reached"] = True
                    break
                image_times.clear()
                start = time.perf_counter()
                sample = dataset[i]
                sample_s = time.perf_counter() - start
                if variant == "history4":
                    sample = dict(sample, recent=sample["recent"][-4:])
                t = time.perf_counter()
                prompt = encode_prompt(processor, config, sample)
                encode_s = time.perf_counter() - t
                t = time.perf_counter()
                prompt = prompt.to("cuda")
                sync()
                h2d_s = time.perf_counter() - t
                rendered = processor.tokenizer.decode(
                    prompt["input_ids"][0].tolist(), skip_special_tokens=False
                )
                n_images = int(prompt["image_grid_thw"].shape[0])
                image_tokens = int(
                    (prompt["input_ids"] == model.config.image_token_id).sum().item()
                )
                feature_prepare_s = 0.0
                if variant == "cached_vision_upper_bound":
                    t = time.perf_counter()
                    features = model.model.get_image_features(
                        prompt["pixel_values"],
                        prompt["image_grid_thw"],
                        return_dict=True,
                    )
                    sync()
                    feature_prepare_s = time.perf_counter() - t
                    prompt = dict(prompt)
                    del prompt["pixel_values"], prompt["image_grid_thw"]
                    prompt["mm_encoder_outputs"] = {"image": features}
                plain = generate(model, prompt, False)
                prof = generate(model, prompt, True)
                assert plain["output_ids"] == prof["output_ids"], (
                    "Instrumentation changed output"
                )
                if variant == "baseline":
                    baseline_outputs[i] = plain["output_ids"]
                record = dict(
                    variant=variant,
                    i=i,
                    id=dataset.ids[i],
                    sample_load_s=sample_s,
                    prompt_preprocess_s=encode_s,
                    image_processor_s=sum(image_times),
                    image_processor_calls=len(image_times),
                    host_to_device_s=h2d_s,
                    prompt_tokens=int(prompt["input_ids"].shape[-1]),
                    image_tokens=image_tokens,
                    text_and_special_tokens=int(prompt["input_ids"].shape[-1])
                    - image_tokens,
                    images=n_images,
                    recent_effective=rendered.count("[recent "),
                    middle_effective=rendered.count("[middle "),
                    uninstrumented_generate_s=plain["generate_s"],
                    instrumentation_overhead_s=prof["generate_s"] - plain["generate_s"],
                    cached_feature_prepare_excluded_s=feature_prepare_s,
                    exact_output_vs_baseline=plain["output_ids"]
                    == baseline_outputs.get(i),
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,  # noqa: TID251
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,  # noqa: TID251
                    **prof,
                )
                record["e2e_ttft_s"] = sample_s + encode_s + h2d_s + prof["ttft_s"]
                record["e2e_total_s"] = (
                    sample_s + encode_s + h2d_s + plain["generate_s"]
                )
                record["generated_text"] = processor.tokenizer.decode(
                    record["output_ids"], skip_special_tokens=False
                )
                rows.append(record)
                records.append(record)
                with (OUT / "samples.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                keys = [
                    "sample_load_s",
                    "prompt_preprocess_s",
                    "image_processor_s",
                    "host_to_device_s",
                    "vision_s",
                    "projector_s",
                    "prefill_s",
                    "text_prefill_excluding_vision_projector_s",
                    "ttft_s",
                    "decode_per_token_s",
                    "generate_s",
                    "uninstrumented_generate_s",
                    "instrumentation_overhead_s",
                    "e2e_ttft_s",
                    "e2e_total_s",
                    "prompt_tokens",
                    "image_tokens",
                    "text_and_special_tokens",
                    "output_tokens",
                    "images",
                    "recent_effective",
                    "peak_allocated_gib",
                    "peak_reserved_gib",
                    "cached_feature_prepare_excluded_s",
                ]
                result["variants"][variant] = dict(
                    n=len(rows),
                    metrics={
                        k: summary([r[k] for r in rows if r[k] is not None])
                        for k in keys
                    },
                    all_decode_token_intervals_s=summary(
                        [v for r in rows for v in r["token_intervals_s"]]
                    ),
                    exact_output_vs_baseline=sum(
                        r["exact_output_vs_baseline"] for r in rows
                    ),
                )
                (OUT / "results.json").write_text(json.dumps(result, indent=2))
                print(
                    variant,
                    i + 1,
                    "ttft",
                    round(prof["ttft_s"], 4),
                    "generation",
                    round(plain["generate_s"], 4),
                    "images",
                    n_images,
                    "tokens",
                    record["prompt_tokens"],
                    flush=True,
                )
                del prompt, sample, plain, prof
                if variant == "cached_vision_upper_bound":
                    del features
            if result.get("deadline_reached"):
                break
    result["status"] = (
        "completed"
        if all(result["variants"].get(v, {}).get("n") == 64 for v in variants)
        else "partial"
    )
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    assert result["status"] == "completed"
    Path("/content/baseline.json").write_text(
        json.dumps([{"id": r["id"], "output_ids": r["output_ids"]} for r in records])
    )
    print("BENCHMARK_DONE", result["status"], flush=True)


if __name__ == "__main__":
    main()
