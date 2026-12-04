# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in single-GPU Lumine backend through vLLM's public embedding API.

Requires the pinned Lumine prompt/session adapter on PYTHONPATH. Checkpoints
execute trusted remote processor code. No client tensors, URLs, paths, model
overrides, or cache identifiers are accepted by this backend.
"""

import gc
import threading
import time

import torch
from fast_image_processor import FastImageProcessor
from serve import load_checkpoint_processor
from serve_vllm import PromptBuilder
from transformers import AutoModelForImageTextToText
from vision_cache import VisionCache


class FastBackend:
    """One immutable checkpoint and a bounded, serialized feature cache."""

    def __init__(self, checkpoint, *, eager=False, timing=False):
        from vllm import LLM

        self.processor, self.config = load_checkpoint_processor(checkpoint)
        self.lock = threading.Lock()
        # Keep only the vision modules. No duplicate language model on CUDA.
        hf = AutoModelForImageTextToText.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        self.tower = hf.model.vision_tower.to("cuda").eval()
        self.projector = hf.model.multi_modal_projector.to("cuda").eval()
        del hf
        gc.collect()
        self.preprocessor = FastImageProcessor(self.processor.image_processor)
        self.features = VisionCache(self.preprocessor, self.encode)
        self.engine = LLM(
            model=str(checkpoint),
            tokenizer=str(checkpoint),
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_num_seqs=1,
            max_model_len=8192,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.65,
            enforce_eager=eager,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            enable_mm_embeds=True,
            limit_mm_per_prompt={"image": 32, "video": 0},
            mm_processor_kwargs={
                "size": {"longest_edge": 230400, "shortest_edge": 65536}
            },
            generation_config="vllm",
            seed=42,
            enable_mm_processor_stats=timing,
            disable_log_stats=not timing,
        )
        self.builder = PromptBuilder(self.processor, self.config, None, fast=True)
        self.last_output = None

    @torch.inference_mode()
    def encode(self, batch):
        hidden = self.tower(
            batch["pixel_values"].to(torch.bfloat16),
            grid_thw=batch["image_grid_thw"].to("cuda"),
            return_dict=True,
        ).last_hidden_state
        return self.projector(hidden)

    @torch.inference_mode()
    def complete(self, sample, max_tokens):
        from vllm import SamplingParams

        if type(max_tokens) is not int or not 1 <= max_tokens <= 512:
            raise ValueError("max_tokens must be an integer in 1..512")
        with self.lock:
            started = time.perf_counter()
            raw, rendered, _ = self.builder.prepare(sample)
            embeds = self.features(raw["multi_modal_data"]["image"])
            prepared = time.perf_counter()
            prompt = {
                "prompt": raw["prompt"],
                "multi_modal_data": {"image": embeds},
            }
            params = SamplingParams(
                temperature=0,
                max_tokens=min(max_tokens, 96),
                stop=["<|action_end|>"],
                include_stop_str_in_output=True,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
            out = self.engine.generate(
                [prompt],
                params,
                use_tqdm=False,
                tokenization_kwargs={"add_special_tokens": False},
            )[0]
            if out.prompt_token_ids != rendered["prompt_token_ids"]:
                raise RuntimeError("Expanded prompt drift; no action acknowledged")
            self.last_output = out
            self.last_timings = {
                "preprocess_s": prepared - started,
                "generate_s": time.perf_counter() - prepared,
            }
            result = out.outputs[0]
            if (
                result.finish_reason == "error"
                or not result.text
                or "<|action_end|>" not in result.text
            ):
                raise RuntimeError("Incomplete action; no action acknowledged")
            return result.text, len(out.prompt_token_ids), len(result.token_ids)
