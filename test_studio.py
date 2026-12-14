"""Offline command-line checks for model selection and field provenance."""
import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from urllib.error import URLError

import studio


ROOT = Path(__file__).resolve().parent


def identity(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def run_studio(*args):
    # -S keeps optional ML and user-installed packages off the import path.
    return subprocess.run(
        [sys.executable, "-S", str(ROOT / "studio.py"), *map(str, args)],
        capture_output=True, text=True, timeout=20,
    )


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def local_source(root):
    root.mkdir()
    git(root, "init", "--initial-branch=main", "--quiet")
    git(root, "config", "core.autocrlf", "false")
    (root / "model.py").write_bytes(b"# fixture source\n")
    git(root, "add", "model.py")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "--quiet", "-m", "fixture")
    return git(root, "rev-parse", "HEAD")


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.lock = json.loads((ROOT / "studio-model.json").read_bytes())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        field = b"fixture bytes for the exported field"
        (self.run_dir / "field.npz").write_bytes(field)
        self.receipt = {
            "model_id": self.lock["id"],
            "upstream_commit": self.lock["upstream"]["commit"],
            "checkpoint_revision": self.lock["checkpoint"]["revision"],
            "config_sha256": self.lock["checkpoint"]["files"]["config.json"],
            "weights_sha256": self.lock["checkpoint"]["files"]["model.safetensors"],
            "runner_sha256": self.lock["runner"]["sha256"],
            "images": [identity(f"view {i}".encode()) for i in range(4)],
            "anchor_pose": identity(b"anchor pose"),
            "artifact": {"file": "field.npz", **identity(field)},
        }

    def verify(self, receipt):
        (self.run_dir / "manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
        return run_studio("verify", self.run_dir)

    def assert_rejected(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_model_command_matches_the_release_and_runner(self):
        result = run_studio("model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), self.lock)
        runner = self.lock["runner"]
        self.assertEqual(runner["file"], "studio_field.py")
        self.assertEqual(identity((ROOT / runner["file"]).read_bytes())["sha256"], runner["sha256"])
        self.assertEqual(self.lock["views"], 4)

    def test_fit_routes_only_to_the_locked_runner(self):
        runner = self.run_dir / "studio_field.py"
        runner.write_bytes(b"import sys\nprint(*sys.argv[1:])\n")
        lock = copy.deepcopy(self.lock)
        lock["runner"]["sha256"] = identity(runner.read_bytes())["sha256"]
        (self.run_dir / "studio-model.json").write_text(json.dumps(lock), encoding="utf-8")
        route = mock.patch.object(studio.subprocess, "call", return_value=7)
        with mock.patch.object(studio, "ROOT", self.run_dir), route as launch:
            self.assertEqual(studio.main(["fit", "--images", "anchor.png"]), 7)
            launch.assert_called_once_with([sys.executable, str(runner), "--images", "anchor.png"])
            runner.write_bytes(b"print('different runner')\n")
            with self.assertRaises(ValueError):
                studio.main(["fit"])
            self.assertEqual(launch.call_count, 1)

    def test_fit_help_and_incomplete_inputs_without_ml_dependencies(self):
        result = run_studio("fit", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--images", "--anchor-pose", "--weights", "--output"):
            self.assertIn(option, result.stdout)
        result = run_studio("fit", "--images", "one.png")
        self.assert_rejected(result)
        self.assertIn("--images", result.stderr)

    def test_current_check_rejects_a_superseded_local_fit(self):
        updated = copy.deepcopy(self.lock)
        updated["checkpoint"]["revision"] = "f" * 40
        published = mock.patch.object(studio, "current_lock", return_value=("a" * 40, updated))
        with published, mock.patch.object(studio.subprocess, "call") as launch:
            with self.assertRaises(ValueError):
                studio.main(["fit", "--current"])
            launch.assert_not_called()

    def test_model_current_compares_both_the_installed_pins_and_runner(self):
        def report(published):
            out = io.StringIO()
            with mock.patch.object(studio, "current_lock", return_value=("e" * 40, published)), redirect_stdout(out):
                self.assertEqual(studio.main(["model", "--current"]), 0)
            return json.loads(out.getvalue())

        self.assertTrue(report(self.lock)["installed_matches_current"])
        published = copy.deepcopy(self.lock)
        published["checkpoint"]["revision"] = "d" * 40
        changed = report(published)
        self.assertEqual(changed["installed_model_id"], self.lock["id"])
        self.assertFalse(changed["installed_matches_current"])
        with mock.patch.object(studio, "sha256_file", return_value="0" * 64):
            self.assertFalse(report(self.lock)["installed_matches_current"])

    def test_rate_limited_api_uses_git_and_fetches_lock_at_the_resolved_commit(self):
        remote = self.run_dir / "origin"
        commit = local_source(remote)
        # Run the real Git executable against a local copy of the named remote.
        rewrite = {"GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.{remote.as_uri()}.insteadOf",
                   "GIT_CONFIG_VALUE_0": f"https://github.com/{studio.REPOSITORY}.git"}
        fetch = mock.patch.object(studio, "_published_json", side_effect=[URLError("HTTP 403"), self.lock])
        with mock.patch.object(studio.os, "environ", {**os.environ, **rewrite}), fetch as requests:
            self.assertEqual(studio.current_lock(), (commit, self.lock))
        self.assertEqual(requests.call_args_list, [
            mock.call(f"https://api.github.com/repos/{studio.REPOSITORY}/commits/main"),
            mock.call(f"https://raw.githubusercontent.com/{studio.REPOSITORY}/{commit}/studio-model.json"),
        ])

    def test_current_lookup_fails_when_offline(self):
        fetch = mock.patch.object(studio, "_published_json", side_effect=URLError("offline"))
        for git_error in (FileNotFoundError("git"), subprocess.TimeoutExpired(["git"], 30)):
            with self.subTest(git_error=git_error), fetch, mock.patch.object(studio.subprocess, "run", side_effect=git_error):
                with self.assertRaisesRegex(ValueError, "current"):
                    studio.main(["model", "--current"])
        # Even a successfully resolved commit still requires its actual lock file.
        with mock.patch.object(studio, "_published_json", side_effect=[{"sha": "a" * 40}, URLError("offline")]):
            with self.assertRaises(URLError):
                studio.main(["model", "--current"])

    def test_verify_current_checks_published_pins_and_emits_the_resolved_commit(self):
        self.verify(self.receipt)
        out = io.StringIO()
        commit = "b" * 40
        published = mock.patch.object(studio, "current_lock", return_value=(commit, self.lock))
        with published, redirect_stdout(out):
            self.assertEqual(studio.main(["verify", str(self.run_dir), "--current"]), 0)
        report = json.loads(out.getvalue())
        self.assertTrue(report["verified"])
        self.assertEqual(report["published_studio_commit"], commit)
        self.assertEqual(report["artifact_sha256"], self.receipt["artifact"]["sha256"])
        changed = copy.deepcopy(self.lock)
        changed["checkpoint"]["revision"] = "c" * 40
        with mock.patch.object(studio, "current_lock", return_value=(commit, changed)):
            with self.assertRaisesRegex(ValueError, "checkpoint_revision"):
                studio.main(["verify", str(self.run_dir), "--current"])

    def test_source_and_checkpoint_files_are_checked_before_fitting(self):
        source = self.run_dir / "upstream"
        commit = local_source(source)
        tracked = source / "model.py"
        lock = copy.deepcopy(self.lock)
        lock["upstream"]["commit"] = commit
        for name in lock["checkpoint"]["files"]:
            data = name.encode()
            (self.run_dir / name).write_bytes(data)
            lock["checkpoint"]["files"][name] = identity(data)["sha256"]
        result = studio.check_model_files(source, self.run_dir, lock)
        self.assertEqual(result["upstream_commit"], lock["upstream"]["commit"])
        tracked.write_bytes(b"# changed source\n")
        with self.assertRaises(ValueError):
            studio.check_model_files(source, self.run_dir, lock)
        git(source, "restore", "model.py")
        for name in lock["checkpoint"]["files"]:
            with self.subTest(changed=name):
                path = self.run_dir / name
                path.write_bytes(b"different checkpoint content")
                with self.assertRaises(ValueError):
                    studio.check_model_files(source, self.run_dir, lock)
                path.write_bytes(name.encode())
        lock["upstream"]["commit"] = "a" * 40
        with self.assertRaises(ValueError):
            studio.check_model_files(source, self.run_dir, lock)

    def test_field_receipt_and_exact_artifact(self):
        result = self.verify(self.receipt)
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.run_dir / "field.npz"
        path.write_bytes(b"x" * path.stat().st_size)
        self.assert_rejected(self.verify(self.receipt))
        path.unlink()
        self.assert_rejected(self.verify(self.receipt))

    def test_baseline_missing_and_malformed_receipts(self):
        self.assert_rejected(run_studio("verify", self.run_dir))
        self.assert_rejected(self.verify({"backend": "TripoSR", "source_views_used": 1}))
        path = self.run_dir / "manifest.json"
        for malformed in ("{", "[]"):
            with self.subTest(malformed=malformed):
                path.write_text(malformed, encoding="utf-8")
                self.assert_rejected(run_studio("verify", self.run_dir))

    def test_changed_model_identity_rejected(self):
        for key in ("model_id", "upstream_commit", "checkpoint_revision", "config_sha256",
                    "weights_sha256", "runner_sha256"):
            with self.subTest(key=key):
                receipt = dict(self.receipt)
                receipt[key] = "0" * len(receipt[key])
                self.assert_rejected(self.verify(receipt))

    def test_invalid_donor_counts_and_duplicate_input_rejected(self):
        for num in (1, 3, 5):
            with self.subTest(count=num):
                receipt = dict(self.receipt)
                receipt["images"] = [identity(f"view {i}".encode()) for i in range(num)]
                self.assert_rejected(self.verify(receipt))
        receipt = copy.deepcopy(self.receipt)
        receipt["images"][3] = receipt["images"][0]
        self.assert_rejected(self.verify(receipt))


if __name__ == "__main__":
    unittest.main()
