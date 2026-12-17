"""Build independent full-sensor masks for held photographs on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import sha256_file
from studio_capture import MASK_SHA


def held_mask(model, photo, central):
    import torch
    scale = min(1., 1280 / max(photo.size))
    resized = photo.resize(tuple(round(v * scale) for v in photo.size), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div(255)
    with torch.inference_mode():
        prediction = model([pixels])[0]
    candidates = []
    for i, label in enumerate(prediction["labels"]):
        score = prediction["scores"][i].item()
        if label.item() != 1 or score <= .6:
            continue
        x0, y0, x1, y1 = prediction["boxes"][i]
        if central:
            if abs(((x0 + x1) * .5).item() - resized.width * .5) >= resized.width * .16:
                continue
            score = ((x1 - x0) * (y1 - y0)).item()
        candidates.append((score, i))
    if not candidates:
        raise ValueError("No eligible person detection")
    selected = max(candidates, key=lambda x: x[0])[1]
    probability = prediction["masks"][selected, 0].numpy()
    return cv2.resize(probability, photo.size, interpolation=cv2.INTER_LINEAR) >= .5


def main():
    import torch
    import torchvision
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--central", action="store_true", help="Select largest central detection (CWI)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("photos", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.stem.casefold() for p in args.photos}) != len(args.photos):
        parser.error("Each camera photograph needs a distinct filename stem")
    if sha256_file(args.weights) != MASK_SHA:
        parser.error("Expected the pinned Mask R-CNN ResNet50 FPN v2 COCO V1 weights")
    torch.set_num_threads(4)
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    args.out.mkdir(parents=True)
    result = {"weights_sha256": MASK_SHA, "torch": torch.__version__, "torchvision": torchvision.__version__,
              "central": args.central, "held": {}}
    for path in args.photos:
        with Image.open(path) as image:
            mask = held_mask(model, image.convert("RGB"), args.central)
        Image.fromarray(mask.astype(np.uint8)*255).save(args.out / f"{path.stem}-ref.png")
        result["held"][path.stem] = {"photo_sha256": sha256_file(path),
                                     "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}
    (args.out / "masks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
