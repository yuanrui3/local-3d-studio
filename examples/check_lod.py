"""Render the same pose and cameras at full and balanced resolution with Node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance.lod import visibility_order
from performance.runtime import Character
from studio import sha256_file


def evaluate(pair):
    source, package = pair
    c = Character.open(package)
    if c.meta["source"]["canonical_receipt_sha256"] != sha256_file(source / "canonical.json"):
        raise ValueError("Choose the canonical source of this actor")
    with np.load(source / "rest.npz", allow_pickle=False) as data:
        rest = dict(data)
    if not np.array_equal(rest["xyz"], c.arrays["xyz"]):
        raise ValueError("Expected a matching, unedited rest field")
    hands = (rest["is_lhand"] | rest["is_rhand"]).reshape(-1).astype(bool)
    face = rest["is_face"].reshape(-1).astype(bool)
    radii = np.sort(rest["scaling"], axis=1)
    old = rest["opacity"].ravel() * np.sqrt(radii[:, 1] * radii[:, 2])
    old[face] *= 3
    original = np.argsort(-old, kind="stable").astype("<u4")
    old[hands] = np.inf
    orders = {"current": original, "hands_only": np.argsort(-old, kind="stable").astype("<u4"),
              "visibility": visibility_order(rest)}
    counts = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, order in orders.items():
            if not np.array_equal(np.sort(order), np.arange(len(hands))):
                raise ValueError("Point identity changed")
            order.tofile(folder / name)
            counts[name] = {lod: {"hands": int(hands[order[:n]].sum()), "face": int(face[order[:n]].sum())}
                            for lod, n in c.meta["levels"].items()}
        np.where(hands, 1, np.where(face, 2, 0)).astype("u1").tofile(folder / "labels")
        config = {"package": str(package), "labels": str(folder / "labels"), "original": str(folder / "current"),
                  "orders": {name: str(folder / name) for name in orders if name != "current"}}
        result = subprocess.run(["node", str(Path(__file__).with_name("render_lod.cjs"))],
                                input=json.dumps(config), text=True, stdout=subprocess.PIPE, check=True)
    return {"character_id": c.meta["character_id"], "influences": c.meta["skin"]["influences"],
            "levels": c.meta["levels"], "counts": counts, "views": json.loads(result.stdout)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--actor", nargs=2, type=Path, metavar=("SOURCE", "PACKAGE"), action="append", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=2) as executor:
        actors = list(executor.map(evaluate, args.actor))
    report = {
        "scope": "Portable CPU renderer, 960 x 681, smile and wave at 1.41 s. Original broad-splat 160k "
                 "reference against three 80k rankings. The third view was reserved until ranking selection. "
                 "These are fidelity-to-full diagnostics, not comparisons against source images.",
        "methods": {"current": "Original opacity x radius score, 3x face weight.",
                    "hands_only": "Original ranking with all native hand IDs first.",
                    "visibility": "Reserve hands, estimate 6-axis visibility, 4x face weight."},
        "metrics": "Absolute color error over gray 240 and absolute alpha error in 8-bit units. "
                   "Actor is reference alpha >= 26. Subsets use isolated projected native hand or face masks "
                   "at the same threshold, with hands taking precedence. Lost opaque pixels go from "
                   "alpha >= 192 in the reference to < 128 in the test. Reordering full LOD can break depth ties.",
        "actors": actors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for actor in actors:
        print(actor["character_id"][:12])
        for row in actor["views"]:
            print(row["camera"]["yaw"], {name: [round(v["rgb_mae_255"], 2) for v in metrics.values()]
                                        for name, metrics in row["methods"].items()})
