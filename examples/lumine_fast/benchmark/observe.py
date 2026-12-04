# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark-only observer, no serving/core behavior changes."""

import time
from contextlib import contextmanager


@contextmanager
def observe(engine, *, cumulative, clock=time.perf_counter):
    """Observe frontend-visible first token, including rendering and IPC."""
    core = engine.llm_engine
    old_add, old_step = core.add_request, core.step
    state = {"first": None, "last": None, "observed_tokens": 0}

    def add(request_id, prompt, params, *args, **kwargs):
        params.output_kind = cumulative
        return old_add(request_id, prompt, params, *args, **kwargs)

    def step(*args, **kwargs):
        outputs = old_step(*args, **kwargs)
        for out in outputs:
            for completion in getattr(out, "outputs", []):
                count = len(completion.token_ids)
                if count > state["observed_tokens"]:
                    now = clock()
                    if state["first"] is None:
                        state["first"] = now
                    state["last"] = now
                    state["observed_tokens"] = count
        return outputs

    core.add_request, core.step = add, step
    try:
        yield state
    finally:
        core.add_request, core.step = old_add, old_step
