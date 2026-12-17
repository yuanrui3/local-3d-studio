"""Track mouth motion on RGB renders, using a driver clip or measured controls.

Run with python -m performance.face_eval --help. Optional dependencies are
Numba, MediaPipe and OpenCV. Only aggregate outcomes and rig calibration leave
the evaluator. An observed lip gap drives the character, so this measures
retargeting and rendering response rather than prediction of a new expression.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit

from .face import aperture, build_face, calibrated_jaw, deform_face
from studio_character import packed_covariance


@njit
def composite(uv, inverse, bound, colors, opacity, size):
    """Ortho camera, front-to-back compositing, white background."""
    trans = np.ones((size, size), np.float32)
    image = np.zeros((size, size, 3), np.float32)
    for i in range(len(uv)):
        x, y = uv[i]
        rx, ry = bound[i]
        for j in range(max(0, int(y - ry)), min(size, int(y + ry) + 1)):
            for k in range(max(0, int(x - rx)), min(size, int(x + rx) + 1)):
                dx = x - np.float32(k + .5)
                dy = y - np.float32(j + .5)
                s = np.float32(.5) * (inverse[i, 0] * dx * dx + inverse[i, 2] * dy * dy)
                s += inverse[i, 1] * dx * dy
                if s < 0. or s > 5.55 or trans[j, k] <= .0001:
                    continue
                alpha = min(np.float32(.999), opacity[i] * np.exp(-s))
                if alpha < 1 / 255:
                    continue
                updated = trans[j, k] * (np.float32(1.) - alpha)
                if updated <= .0001:
                    trans[j, k] = -trans[j, k]
                    continue
                for c in range(3):
                    image[j, k, c] += trans[j, k] * alpha * colors[i, c]
                trans[j, k] = updated
    return image + np.abs(trans).reshape((size, size, 1))


def head_camera(rest):
    size = 416
    scale = size / .30
    center = rest["joints"][23:25].mean(axis=0)
    targets = build_face(rest)
    cov = packed_covariance(rest)[:, [0, 1, 1, 3]].reshape(-1, 2, 2)
    cov *= np.array([[1., -1.], [-1., 1.]]) * scale ** 2
    cov += .3 * np.eye(2)
    inverse = np.linalg.inv(cov).reshape(-1, 4)[:, [0, 1, 3]].astype("f4")
    bounds = 3.4 * np.sqrt(cov[:, [0, 1], [0, 1]])

    def render(weight):
        controls = {"jawOpen": weight, "mouthInterior": min(1., 3 * weight)}
        xyz, rgb = deform_face(rest, targets, controls)
        xyz = (xyz - center) * [1., -1., 1.]
        xy = xyz[:, :2] - [0., .016]
        ids = np.flatnonzero((np.abs(xy) < .16).all(axis=1))
        ids = ids[np.argsort(-xyz[ids, 2])]
        uv = (xy[ids] * scale + size * .5).astype("f4")
        image = composite(uv, inverse[ids], bounds[ids], rgb[ids], rest["opacity"][ids, 0], size)
        return np.rint(np.clip(image, 0, 1) * 255.).astype("u1")

    return render


def evaluate(motions, render, detect):
    """Each driver row contains measured gap and direct tracker jawOpen."""
    def measure(weight):
        detected = detect(render(weight))
        if detected is None:
            raise RuntimeError("Tracking failed on a rendered frame")
        return detected["gap"]

    sweep = [[float(w), measure(w)] for w in np.linspace(0., 1., 26)]
    expected = np.array([row["gap"] for row in motions])
    if len(expected) < 2 or np.ptp(expected) < .001:
        raise ValueError("A measurable range and at least two observations are required")
    predicted = {"calibrated": [], "quarter_drive": [], "raw": [], "neutral": []}
    for row in motions:
        weight = calibrated_jaw(row["gap"], sweep)
        predicted["calibrated"].append(measure(weight))
        predicted["quarter_drive"].append(measure(.25 * weight))
        predicted["raw"].append(measure(float(row["jawOpen"])))
        predicted["neutral"].append(sweep[0][1])
    metrics = {}
    for name, values in predicted.items():
        error = np.array(values) - expected
        metrics[name] = {"recovery": float(np.ptp(values) / np.ptp(expected)),
                         "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2)))}
    return {"frames": len(expected), "source_range": float(np.ptp(expected)),
            "metrics": metrics, "avatar_calibration": sweep}


def main():
    import mediapipe as mp
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rest", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True, help="MediaPipe face_landmarker.task")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--measured", type=Path, help="JSON array with gap and jawOpen per frame")
    group.add_argument("--video", type=Path, help="Single-performer video")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--stop", type=int, help="End frame, exclusive")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Supply a new output path")
    with np.load(args.rest, allow_pickle=False) as data:
        render = head_camera(dict(data))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.detector)),
        num_faces=1, output_face_blendshapes=True)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as net:
        def detect(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = net.detect(image)
            if not result.face_landmarks:
                return None
            xy = [(p.x * image.width, p.y * image.height) for p in result.face_landmarks[0]]
            scores = {s.category_name: s.score for s in result.face_blendshapes[0]}
            return {"gap": aperture(xy), "jawOpen": scores["jawOpen"]}

        if args.measured:
            inputs = json.loads(args.measured.read_bytes())
        else:
            inputs = []
            cap = cv2.VideoCapture(str(args.video))
            try:
                end = args.stop if args.stop is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or not 0 <= args.start < end:
                    raise ValueError("Invalid video or selected frame range")
                cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
                for frame in range(args.start, end):
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError(f"Cannot decode frame {frame}")
                    if args.roi:
                        x0, y0, x1, y1 = args.roi
                        if not 0 <= x0 < x1 <= bgr.shape[1] or not 0 <= y0 < y1 <= bgr.shape[0]:
                            raise ValueError("Crop exceeds the source frame")
                        bgr = bgr[y0:y1, x0:x1]
                    row = detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if row is None:
                        raise RuntimeError(f"Tracking failed on source frame {frame}")
                    inputs.append(row)
            finally:
                cap.release()
        report = evaluate(inputs, render, detect)
    report["mediapipe"] = mp.__version__
    report["landmarker_sha256"] = hashlib.sha256(args.detector.read_bytes()).hexdigest()
    report["rest_sha256"] = hashlib.sha256(args.rest.read_bytes()).hexdigest()
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
