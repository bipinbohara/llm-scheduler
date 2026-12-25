"""Dependency-free CI coverage of the frozen public C11 math/code grammar."""

import json
from pathlib import Path
import unittest

from las_mbpp import math_code_policy as policy


class PublicPolicy(unittest.TestCase):
    def test_public_cases(self):
        cases = Path(__file__).parent / "c11/fixtures/math_code.jsonl"
        rows = [json.loads(line) for line in cases.read_text().splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 147)
        self.assertEqual(policy.VERSION, "c11-math-code-v2.0.0")
        for row in rows:
            with self.subTest(case=row["id"]):
                track, raw = row["track"], row["raw"]
                if track == policy.MATH:
                    self.assertEqual(policy.expression(raw), row["expression"])
                else:
                    kind, artifact = policy.inspect_program(track, raw, row["public"])
                    self.assertEqual(kind, row["form"])
                    self.assertEqual(artifact is not None, row["accept"])
                    if artifact:
                        compile(artifact, "<public>", "exec", dont_inherit=True)

    def test_reconstruction_preserves_source_and_never_executes(self):
        stub = 'def solve(x, /, y):\n    """Sum."""\n'
        public = dict(entry_point="solve", prompt=stub)
        body = "  \r\n```py\r\n  return x + y\r\n```\n"
        kind, code = policy.inspect_program(policy.HUMAN, body, public)
        self.assertEqual((kind, code), ("body", stub + "    return x + y"))
        module = "raise AssertionError('never executed')\ndef solve(x, *args): pass"
        self.assertEqual(policy.inspect_program(policy.HUMAN, module, public), ("module", module))
        self.assertEqual(policy.inspect_program(policy.HUMAN, code, public), ("module", code))

    def test_required_public_metadata(self):
        for public in (dict(dataset="mbpp-plus", evalplus="mbpp"),
                       dict(dataset="humaneval-plus", evalplus="humaneval", function_name="solve"),
                       dict(dataset="humaneval-plus", evalplus="humaneval", function_name="solve",
                            prompt_stub="def another(x):")):
            with self.subTest(task=public), self.assertRaises(ValueError):
                policy.inspect_submission(public, "pass")
