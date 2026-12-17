"""Run two independent scenes on a single imported character without model files."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance.runtime import Character, sample_clip
from performance.motion import forward, solve_contacts


def direct(folder):
    actor = Character.open(folder)
    time = 1.3
    face = {"jawOpen": .56, "mouthInterior": .9, "browInnerUp": .7}
    dialogue = actor.sample("explain", time, face=face)

    # An external simulation can supply any pose and targets in the same units.
    pose = sample_clip(actor.clips["kick"], 53 / 30)
    joints, _ = forward(actor.joints, actor.parents, pose)
    pin = {"leftFoot": joints[7]}
    solved, residuals = solve_contacts(actor.joints, actor.parents, pose, pin)
    action = actor.sample(face={"browDownLeft": .6, "browDownRight": .6}, pose=solved)

    # Rewind the acting take after changing scene. Always address points by ID.
    repeated = actor.sample("explain", time, face=face)
    for name in ("point_ids", "xyz", "rgb", "covariance"):
        if not np.array_equal(repeated[name], dialogue[name]):
            raise RuntimeError("Nondeterministic scene replay")
    assert np.array_equal(dialogue["point_ids"], action["point_ids"])
    return {"character_id": actor.meta["character_id"], "points": len(action["xyz"]),
            "left_ankle_residual_m": float(residuals["leftFoot"]),
            "max_motion_m": float(np.linalg.norm(dialogue["xyz"] - action["xyz"], axis=1).max()),
            "dialogue_rewind_identical": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", type=Path)
    print(json.dumps(direct(parser.parse_args().character), indent=2))
