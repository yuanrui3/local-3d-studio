"""CPU probes for optional signed expression baking. Uses no body assets."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from performance.runtime import Character
from studio import sha256_file
from studio_expression import check_indices, extend, rebase, responses, signed_controls, validate_binding
from test_runtime import fixture


class SyntheticDeformer:
    def __init__(self, rest):
        self.rest = rest
        self.seen = []

    def pose(self, data):
        pose = json.loads(data)
        expr = np.array(pose.pop("expr")).ravel()
        if any(np.any(array) for array in pose.values()):
            raise ValueError("Body, jaw and eye pose must remain zero at bake time")
        self.seen.append(expr)
        xyz = self.rest.copy()
        # Deliberately asymmetric. An independently probed negative response matters.
        xyz[1, 0] += .004 * expr[0] if expr[0] >= 0 else .006 * expr[0]
        xyz[2, 1] += .002 * expr[3]
        xyz[3, 0] += .0000002 * expr[0]
        return {"xyz": xyz}


class ExpressionBakeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        fixture(self.root)
        self.actor = Character.open(self.root)
        self.native = SyntheticDeformer(self.actor.arrays["xyz"])

    def test_only_zero_and_signed_probes_and_sparse_nontrivial_deltas(self):
        arrays, counts = responses(self.native, self.actor.arrays["xyz"], [0, 3])
        self.assertEqual(len(self.native.seen), 5)
        np.testing.assert_array_equal(np.asarray(self.native.seen)[:, [0, 3]],
                                      [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        self.assertTrue(all(n == 1 for n in counts.values()))
        np.testing.assert_array_equal(arrays["flame000Positive.ids"], [1])
        np.testing.assert_array_equal(arrays["flame003Negative.ids"], [2])
        np.testing.assert_allclose(arrays["flame000Negative.xyz"], [[-.006, 0, 0]], atol=1e-8)
        self.assertFalse(np.any(arrays["flame000Negative.rgb"]))

    def test_control_mapping_rejects_unknown_or_unbounded_coefficients(self):
        for ids in ([], [True], [0, 1, 2, 3], [1, 1], [-1], [100]):
            with self.subTest(indices=ids), self.assertRaises(ValueError):
                check_indices(ids)
        values = np.zeros(100)
        values[0], values[3] = -.7, .35
        self.assertEqual(signed_controls(values, [0, 3]),
                         {"flame000Negative": .7, "flame003Positive": .35})
        with self.assertRaises(ValueError):
            signed_controls(values, [3])
        for value in (np.nan, -1.1, 1.1):
            values[0] = value
            with self.assertRaises(ValueError):
                signed_controls(values, [0, 3])

    def test_copy_preserves_original_data_and_uses_existing_runtime(self):
        old = sha256_file(self.root / "character.bin")
        target = self.root / "extended"
        extend(self.root, self.actor, target, self.native, [0])
        self.assertEqual(sha256_file(self.root / "character.bin"), old)
        edited = Character.open(target)
        self.assertEqual(edited.meta["flame_basis"]["parent_binary_sha256"], old)
        base, neutral = self.actor.sample(), edited.sample()
        np.testing.assert_array_equal(base["xyz"], neutral["xyz"])
        action = edited.sample(face={"flame000Negative": .5})
        ids = action["point_ids"]
        np.testing.assert_allclose((action["xyz"] - neutral["xyz"])[ids == 1],
                                   [[-.003, 0, 0]], atol=1e-7)
        np.testing.assert_array_equal(action["rgb"], neutral["rgb"])
        with self.assertRaises(FileExistsError):
            extend(self.root, self.actor, target, self.native, [0])
        with self.assertRaises(ValueError):
            extend(target, edited, self.root / "second", self.native, [0])

    def test_mismatched_identity_or_rest_stops_bake(self):
        with patch("studio_expression.verify_source", side_effect=ValueError("Unexpected ID")) as check:
            with self.assertRaisesRegex(ValueError, "Unexpected ID"):
                validate_binding(self.root, self.actor)
            check.assert_called_once_with(self.root, expected_id=self.actor.meta["character_id"])
        with self.assertRaises(ValueError):
            responses(self.native, self.actor.arrays["xyz"] + .001, [0])

    def test_rebase_reuses_only_measurements_and_preserves_new_base(self):
        baked = self.root / "baked"
        extend(self.root, self.actor, baked, self.native, [0])
        updated, target = self.root / "updated", self.root / "target"
        updated.mkdir()
        fixture(updated, count=8)
        with patch("studio_expression.validate_binding") as validate:
            rebase(self.root, updated, baked, target)
            self.assertEqual(validate.call_count, 2)
        self.assertEqual(len(self.native.seen), 3)
        self.assertEqual(Character.open(target).arrays["weights"].shape, (4, 8))
        np.testing.assert_array_equal(Character.open(target).arrays["flame000Positive.xyz"],
                                      Character.open(baked).arrays["flame000Positive.xyz"])
        meta = json.loads((baked / "character.json").read_bytes())
        meta["flame_basis"]["character_id"] = "different"
        (baked / "character.json").write_text(json.dumps(meta), encoding="utf8")
        with patch("studio_expression.validate_binding"), self.assertRaises(ValueError):
            rebase(self.root, updated, baked, self.root / "invalid")

    @unittest.skipUnless(shutil.which("node"), "Node.js needed for the optional parity check")
    def test_signed_channels_in_both_runtimes(self):
        from examples.verify_runtime import scenarios, verify
        baked = self.root / "baked"
        extend(self.root, self.actor, baked, self.native, [0])
        cases, invalid = scenarios(self.actor)
        cases[1]["face"] = {"flame000Negative": .5}
        cases[2]["face"] = {"flame000Positive": .75}
        with patch("examples.verify_runtime.scenarios", return_value=(cases, invalid)):
            report = verify(baked, None, self.root)
        self.assertTrue(report["passed"], report)


if __name__ == "__main__":
    unittest.main()
