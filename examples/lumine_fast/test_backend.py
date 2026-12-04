# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU boundary tests, with no model download or GPU initialization."""

import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend import FastBackend


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.backend = FastBackend.__new__(FastBackend)
        self.backend.lock = threading.Lock()
        self.backend.builder = SimpleNamespace(
            prepare=lambda _: (
                {
                    "prompt": "test",
                    "multi_modal_data": {"image": ["bounded image"]},
                },
                {"prompt_token_ids": [1, 2]},
                {},
            )
        )
        self.backend.features = lambda _: {"server": "embeddings"}
        self.result = SimpleNamespace(
            prompt_token_ids=[1, 2],
            outputs=[
                SimpleNamespace(
                    text="<|action_start|>0<|action_end|>",
                    finish_reason="stop",
                    token_ids=[3, 4],
                )
            ],
        )
        self.backend.engine = SimpleNamespace(generate=lambda *a, **kw: [self.result])
        self.vllm = patch.dict(
            sys.modules,
            {"vllm": SimpleNamespace(SamplingParams=lambda **kw: kw)},
        )
        self.vllm.start()
        self.addCleanup(self.vllm.stop)

    def test_metrics_are_opt_in(self):
        for timing in (False, True):
            llm = Mock()
            with (
                patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=llm)}),
                patch("backend.load_checkpoint_processor", return_value=(Mock(), {})),
                patch("backend.AutoModelForImageTextToText") as model,
                patch("backend.FastImageProcessor"),
                patch("backend.PromptBuilder"),
            ):
                model.from_pretrained.return_value = Mock()
                FastBackend("/trusted/checkpoint", timing=timing)
            self.assertIs(llm.call_args.kwargs["disable_log_stats"], not timing)
            self.assertIs(llm.call_args.kwargs["enable_mm_processor_stats"], timing)

    def test_valid_output(self):
        text, prompt, output = self.backend.complete({}, 192)
        self.assertIn("<|action_end|>", text)
        self.assertEqual((prompt, output), (2, 2))

    def test_token_bound(self):
        for value in [True, 0, -1, 513, 1.5, "96"]:
            with self.assertRaises(ValueError):
                self.backend.complete({}, value)

    def test_drift_then_recovery(self):
        self.result.prompt_token_ids = [1, 9]
        with self.assertRaises(RuntimeError):
            self.backend.complete({}, 96)
        self.result.prompt_token_ids = [1, 2]
        self.assertIn("<|action_end|>", self.backend.complete({}, 96)[0])

    def test_incomplete_then_recovery(self):
        self.result.outputs[0].text = "incomplete"
        with self.assertRaises(RuntimeError):
            self.backend.complete({}, 96)
        self.result.outputs[0].text = "<|action_end|>"
        self.assertEqual(self.backend.complete({}, 96)[0], "<|action_end|>")


if __name__ == "__main__":
    unittest.main()
