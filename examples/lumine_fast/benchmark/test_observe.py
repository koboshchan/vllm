# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest
from types import SimpleNamespace as S

from observe import observe


class ObserverTests(unittest.TestCase):
    def test_first_final_and_restoration(self):
        results = iter(
            [[], [S(outputs=[S(token_ids=[1])])], [S(outputs=[S(token_ids=[1, 2])])]]
        )
        seen = []

        def add(r, p, params):
            seen.append(params.output_kind)

        core = S(add_request=add, step=lambda: next(results))
        engine = S(llm_engine=core)
        oldadd, oldstep = core.add_request, core.step
        ticks = iter([10.0, 12.0])
        with observe(
            engine, cumulative="stream", clock=lambda: next(ticks)
        ) as observed:
            core.add_request("id", {}, S(output_kind="final"))
            for _ in range(3):
                core.step()
            self.assertEqual(observed, dict(first=10.0, last=12.0, observed_tokens=2))
        self.assertEqual(seen, ["stream"])
        self.assertIs(core.add_request, oldadd)
        self.assertIs(core.step, oldstep)

    def test_exception_restores_and_empty_is_not_first(self):
        core = S(
            add_request=lambda *a: None, step=lambda: [S(outputs=[S(token_ids=[])])]
        )
        engine = S(llm_engine=core)
        oldadd, oldstep = core.add_request, core.step
        with (
            self.assertRaises(RuntimeError),
            observe(engine, cumulative="stream") as observed,
        ):
            core.step()
            self.assertIsNone(observed["first"])
            raise RuntimeError("failure")
        self.assertIs(core.add_request, oldadd)
        self.assertIs(core.step, oldstep)


if __name__ == "__main__":
    unittest.main()
