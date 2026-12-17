"""Replay a saved performance through a calibrated pinhole camera on CPU."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance.cpu import render, sample
from performance.runtime import Character
from studio import sha256_file


def replay(bundle, action, camera, output, frames=None, source=None, neutral=False):
    actor = Character.open(bundle)
    fingerprint = sha256_file(bundle / "character.json")
    spec = json.loads(camera.read_bytes())
    if "character" in spec and spec["character"] != fingerprint:
        raise ValueError("Camera registration belongs to another character manifest")
    k, linear, shift = spec["matrices"]
    w, h = spec["width"], spec["height"]
    if any(type(x) is not int or x <= 0 for x in (w, h)):
        raise ValueError("Expected positive integer image dimensions")
    bg = np.asarray(spec.get("background", [255, 255, 255]), dtype=np.float32)
    if bg.shape != (3,) or not np.all((bg >= 0) & (bg <= 255)):
        raise ValueError("Expected RGB background components in [0, 255]")
    clip = actor.clips[action]
    # The last key supplies the interpolation endpoint, not a new exposure.
    n = len(clip["frames"]) - 1
    if n < 1 or not np.isclose(clip["duration"] * clip["fps"], n, atol=1e-6, rtol=0):
        raise ValueError("Expected a uniformly timed clip with an endpoint")
    ids = list(range(1, n+1)) if frames is None else sorted(set(frames))
    if not ids or ids[0] < 1 or ids[-1] > n:
        raise ValueError(f"Expected one-based frame numbers in [1, {n}]")
    wanted = set(ids)
    output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(source)) if source else None
    files = {}
    try:
        for number in range(1, ids[-1]+1):
            if cap is not None and not cap.grab():
                raise ValueError(f"Missing reference frame {number}")
            if number not in wanted:
                continue
            pose = clip["frames"][number-1]
            field = sample(actor, pose, face={} if neutral else None)
            rgb, alpha = render(field, k, linear, shift, w, h)
            pixels = rgb * 255 + bg * (1-alpha[..., None])
            image = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)[:, :, ::-1].copy()
            if cap is not None:
                ok, reference = cap.retrieve()
                if not ok or reference.shape != image.shape:
                    raise ValueError("Reference frame must match the calibrated resolution")
                image = np.hstack([reference, image])
            path = output / f"{number:06d}.png"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Could not save {path.name}")
            files[path.name] = sha256_file(path)
    finally:
        if cap is not None:
            cap.release()
    record = dict(character_id=actor.meta["character_id"], character_sha256=fingerprint,
                  camera_sha256=sha256_file(camera), motion_sha256=actor.meta["sha256"]["motion.json"],
                  reference_sha256=sha256_file(source) if source else None, action=action,
                  fps=clip["fps"], frames=ids, neutral_override=neutral, files=files)
    (output / "replay.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--action", required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Optional synchronized recording, first exposure aligned")
    parser.add_argument("--frames", type=int, nargs="+", help="One-based frame numbers, defaults to all")
    parser.add_argument("--neutral", action="store_true", help="Suppress the recorded facial channels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.bundle, args.action, args.camera, args.output,
                    args.frames, args.source, args.neutral)
    print(f"Wrote {len(report['files'])} frames to {args.output}")
