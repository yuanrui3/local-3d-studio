"""Convert an authorized single-performer recording or a WAV to offline face keys."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np

from .face import capture_frame
from .runtime import Character
from .speech import audio_track


def track_video(actor, args):
    import cv2
    import mediapipe as mp

    sweep = None
    if args.calibration:
        data = json.loads(args.calibration.read_bytes())
        if not args.canonical:
            raise ValueError("Supply the original canonical.json receipt with --canonical")
        receipt = args.canonical.read_bytes()
        if hashlib.sha256(receipt).hexdigest() != actor.meta["source"]["canonical_receipt_sha256"]:
            raise ValueError("This receipt belongs to another package")
        if data["rest_sha256"] != json.loads(receipt)["files"]["rest.npz"]["sha256"]:
            raise ValueError("Supply a jaw sweep measured on this character's rest archive")
        sweep = data["avatar_calibration"]
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.detector)), num_faces=2,
        output_face_blendshapes=True)
    cap = cv2.VideoCapture(str(args.video))
    keys = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 1000 or not 0 <= args.start < args.stop:
            raise ValueError("Check the video, constant frame rate and frame range")
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as net:
            for i in range(args.start, args.stop):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing input at frame {i}")
                if args.roi:
                    x0, y0, x1, y1 = args.roi
                    if not (0 <= x0 < x1 <= frame.shape[1] and 0 <= y0 < y1 <= frame.shape[0]):
                        raise ValueError("Invalid face crop")
                    frame = frame[y0:y1, x0:x1]
                rgb = np.ascontiguousarray(frame[:, :, ::-1])
                result = net.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if len(result.face_landmarks) != 1:
                    raise ValueError(f"Expected one visible face at frame {i}")
                controls = capture_frame(result, (rgb.shape[1], rgb.shape[0]),
                                         actor.meta["controls"], calibration=sweep)
                keys.append({"time": (i - args.start)/fps, "face": controls})
    finally:
        cap.release()
    if len(keys) < 2:
        raise ValueError("At least two frames are required")
    return keys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actor", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--wav", type=Path)
    group.add_argument("--video", type=Path)
    cli.add_argument("--visemes", type=Path)
    cli.add_argument("--detector", type=Path)
    cli.add_argument("--calibration", type=Path)
    cli.add_argument("--canonical", type=Path)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, help="Exclusive video frame index")
    cli.add_argument("--roi", nargs=4, type=int)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    actor = Character.open(args.actor)
    if args.video:
        if not args.detector or args.stop is None or args.visemes:
            cli.error("Video requires --detector and --stop. Use --visemes with a WAV.")
        keys = track_video(actor, args)
    else:
        if args.calibration or args.canonical or args.detector or args.stop is not None or args.roi:
            cli.error("Use camera and detector options with video")
        visemes = json.loads(args.visemes.read_bytes()) if args.visemes else None
        keys = audio_track(args.wav, visemes=visemes)
    for row in keys:
        if set(row["face"]) - set(actor.meta["controls"]):
            raise ValueError("Unsupported face key in imported controls")
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(keys, stream, allow_nan=False, separators=(",", ":"))
    print(f"{len(keys)} private face keys, {keys[-1]['time']:.3f} seconds")


if __name__ == "__main__":
    main()
