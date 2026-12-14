"""Discover the validated Studio human model, run it, or check a produced field."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
REPOSITORY = "yuanrui3/local-3d-studio"


def load_lock():
    return json.loads((ROOT / "studio-model.json").read_bytes())


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path):
    path = Path(path)
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"Cannot inspect Git checkout {root}: {result.stderr.strip()}")
    return result.stdout.strip()


def _root_commit(root):
    if Path(_git(root, "rev-parse", "--show-toplevel")).resolve() != Path(root).resolve():
        raise ValueError(f"Expected the root of a Git checkout at {root}")
    return _git(root, "rev-parse", "HEAD")


def studio_revision():
    try:
        commit = _root_commit(ROOT)
        if _git(ROOT, "status", "--porcelain", "--untracked-files=all", "--",
                "studio.py", "studio_field.py", "studio-model.json"):
            return None
        return commit
    except (ValueError, OSError):
        return None


def check_model_files(upstream, weights, lock):
    commit = _root_commit(upstream)
    if commit != lock["upstream"]["commit"]:
        raise ValueError(f"Upstream source mismatch. Expected {lock['upstream']['commit']}, found {commit}.")
    if _git(upstream, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Upstream tracked source differs from its pinned commit.")
    files = lock["checkpoint"]["files"]
    actual = {}
    for filename, expected in files.items():
        actual[filename] = sha256_file(Path(weights) / filename)
        if actual[filename] != expected:
            raise ValueError(f"Checkpoint mismatch for {filename}. Use {lock['checkpoint']['repository']} "
                             f"at {lock['checkpoint']['revision']}.")
    return {"upstream_commit": commit, "weights_sha256": actual["model.safetensors"],
            "config_sha256": actual["config.json"]}


def _published_json(url):
    request = Request(url, headers={"User-Agent": "Local-3D-Studio-model-check"})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def current_lock():
    # Resolve main once so the reported revision and the downloaded lock are paired.
    try:
        commit = _published_json(f"https://api.github.com/repos/{REPOSITORY}/commits/main")["sha"]
    except URLError:
        # Public Git transport also works when GitHub's anonymous REST quota is spent.
        try:
            result = subprocess.run(["git", "ls-remote", "--exit-code", f"https://github.com/{REPOSITORY}.git",
                                     "refs/heads/main"], capture_output=True, text=True, check=True, timeout=30,
                                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Could not resolve the current Studio model through GitHub or Git. "
                             "Check connectivity and retry, or omit --current for a pinned offline run.") from exc
        commit, _, ref = result.stdout.strip().partition("\t")
        if ref != "refs/heads/main":
            raise ValueError("Git did not return the official main branch.")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("GitHub did not return a full Studio commit.")
    return commit, _published_json(f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/studio-model.json")


def expected_receipt(lock):
    return {"model_id": lock["id"], "checkpoint_revision": lock["checkpoint"]["revision"],
            "weights_sha256": lock["checkpoint"]["files"]["model.safetensors"],
            "config_sha256": lock["checkpoint"]["files"]["config.json"],
            "upstream_commit": lock["upstream"]["commit"], "runner_sha256": lock["runner"]["sha256"]}


def same_model(installed, published):
    return (expected_receipt(installed) == expected_receipt(published)
            and installed["runner"] == published["runner"] and installed["views"] == published["views"])


def _valid_identity(item):
    return (isinstance(item, dict) and type(item.get("size_bytes")) is int and item["size_bytes"] > 0
            and isinstance(item.get("sha256"), str) and re.fullmatch(r"[a-f0-9]{64}", item["sha256"]))


def verify(directory, lock):
    receipt = json.loads((directory / "manifest.json").read_bytes())
    if not isinstance(receipt, dict) or receipt.get("model_id") != lock["id"]:
        raise ValueError(f"Expected a {lock['id']} field receipt in manifest.json.")
    for key, expected in expected_receipt(lock).items():
        if receipt.get(key) != expected:
            raise ValueError(f"Receipt mismatch for {key}. Expected {expected}.")
    images = receipt.get("images")
    if (not isinstance(images, list) or len(images) != lock["views"] or
            not all(_valid_identity(i) for i in images) or len({i["sha256"] for i in images}) != lock["views"]):
        raise ValueError(f"Expected {lock['views']} distinct ordered input fingerprints.")
    if not _valid_identity(receipt.get("anchor_pose")):
        raise ValueError("Missing or invalid anchor-pose fingerprint.")
    artifact = receipt.get("artifact")
    if not _valid_identity(artifact) or artifact.get("file") != "field.npz":
        raise ValueError("Missing or invalid field.npz fingerprint.")
    actual = file_identity(directory / "field.npz")
    if any(artifact[k] != v for k, v in actual.items()):
        raise ValueError("field.npz bytes differ from the recorded output.")
    return {"verified": True, **expected_receipt(lock), "artifact_sha256": actual["sha256"]}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("model", "Print the machine-readable model lock"),
                              ("fit", "Run the four-view human field builder"),
                              ("verify", "Check the run receipt and field bytes")):
        cmd = cmds.add_parser(action, help=help_text, add_help=action != "fit")
        cmd.add_argument("--current", action="store_true", help="Check against the model lock on official GitHub main")
        if action == "verify":
            cmd.add_argument("directory", type=Path, metavar="RUN_DIR")
    args, tail = parser.parse_known_args(argv)
    if args.action != "fit" and tail:
        parser.error("unrecognized arguments: " + " ".join(tail))
    installed = lock = load_lock()
    published_at = None
    if args.current:
        published_at, published = current_lock()
        if args.action == "fit" and not same_model(installed, published):
            raise ValueError(f"This checkout uses an older or different model. Update Studio to {published_at}.")
        lock = published
    if args.action == "model":
        data = dict(lock)
        if args.current:
            runner = ROOT / "studio_field.py"
            data["installed_model_id"] = installed["id"]
            data["installed_matches_current"] = (same_model(installed, lock) and runner.is_file()
                                                 and sha256_file(runner) == lock["runner"]["sha256"])
    elif args.action == "fit":
        runner = ROOT / "studio_field.py"
        if lock["runner"]["file"] != runner.name or lock["runner"]["sha256"] != sha256_file(runner):
            raise ValueError("This field builder differs from the validated runner in studio-model.json.")
        return subprocess.call([sys.executable, str(runner), *tail])
    else:
        data = verify(args.directory, lock)
    if published_at:
        data["published_studio_commit"] = published_at
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Studio: {exc}", file=sys.stderr)
        sys.exit(1)
