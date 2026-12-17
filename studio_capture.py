"""Select real RGB observations, estimate camera-space SMPL-X and prepare person crops."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageOps

import studio
from studio_field import BODY_FILES, check_assets

POSE_ASSETS = {
    "multiHMR_896_L.pt": "c1b55933eb35df9b27966e1d8d3a69c4bc5e28eee0f0dd7f0cdc41c3f27202ca",
    "smpl_mean_params.npz": "6fd6dd687800da946d0a0492383f973b92ec20f166a0b829775882868c35fcdd",
}
MASK_SHA = "73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e"


def frames(paths, stride, limit):
    import cv2
    emitted = 0
    for file_index, path in enumerate(paths):
        fingerprint = studio.sha256_file(path)
        if path.suffix.lower() in {".mov", ".mp4", ".mkv", ".webm", ".avi", ".m4v"}:
            capture = cv2.VideoCapture(str(path))
            try:
                if not capture.isOpened():
                    raise ValueError(f"Cannot decode {path.name}")
                i = 0
                while emitted < limit and capture.grab():
                    if i % stride == 0:
                        ok, bgr = capture.retrieve()
                        if not ok:
                            raise ValueError(f"Frame {i} could not be decoded")
                        yield file_index, fingerprint, i, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        emitted += 1
                    i += 1
            finally:
                capture.release()
        else:
            with Image.open(path) as source:
                yield file_index, fingerprint, 0, ImageOps.exif_transpose(source).convert("RGB")
            emitted += 1
        if emitted >= limit:
            return


@contextmanager
def models(args):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

    root = args.upstream.resolve()
    if (studio._root_commit(root) != studio.load_lock()["upstream"]["commit"]
            or studio._git(root, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError("Use the clean, pinned LHM++ source")
    check_assets(args.pose_assets, POSE_ASSETS)
    check_assets(args.human_models, {k:v for k,v in BODY_FILES.items() if k.startswith("smplx/")})
    if studio.sha256_file(args.mask) != MASK_SHA:
        raise ValueError("Use the pinned torchvision Mask R-CNN ResNet50 FPN v2 COCO checkpoint")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    segment = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    segment.load_state_dict(torch.load(args.mask, map_location="cpu", weights_only=True))
    segment.to("cuda").eval()
    # The publisher checkpoint includes argparse metadata. Verify its full hash before loading it.
    saved = torch.load(args.pose_assets / "multiHMR_896_L.pt", map_location="cpu", weights_only=False)
    old_path = sys.path.copy()
    old_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="studio-estimator-") as tmp, torch.inference_mode():
        mapped = Path(tmp)
        (mapped / "smplx").symlink_to(args.human_models.resolve() / "smplx", target_is_directory=True)
        (mapped / "smpl_mean_params.npz").symlink_to(args.pose_assets.resolve() / "smpl_mean_params.npz")
        try:
            os.chdir(root)
            sys.path[:0] = [str(root / "engine/pose_estimation"), str(root)]
            from engine.pose_estimation.model import Model
            config = dict(vars(saved["args"]), img_size=896, pretrained_backbone=False, smplx_dir=str(mapped))
            estimator = Model(**config)
            # Four auxiliary publisher heads are absent in this pinned inference class.
            # Only body defaults and buffers may come from the verified SMPL-X files.
            state = saved["model_state_dict"]
            expected = estimator.state_dict()
            auxiliary = {"mlp_j2d","mlp_fov","mlp_princpt","mlp_offset_up"}
            extra = set(state)-set(expected)
            if any(key.split(".")[0] not in auxiliary for key in extra):
                raise ValueError("Unknown pose checkpoint head")
            for key, value in expected.items():
                if key.startswith("smpl_layer."):
                    if key in state and not torch.equal(value, state[key]):
                        raise ValueError(f"Body buffer differs from checkpoint: {key}")
                else:
                    expected[key] = state[key]
            estimator.load_state_dict(expected, strict=True)
            del saved, state, expected
            estimator.output_mesh = True
            estimator.to("cuda").eval()
            os.chdir(old_cwd)
            yield segment, estimator
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_path


def pose_for_crop(person, estimator, fov):
    import torch
    # Multi-HMR receives an uncropped-aspect image on a black, square letterbox.
    tensor = torch.from_numpy(np.array(person)).permute(2, 0, 1)[None].float().cuda()/255.
    h, w = tensor.shape[-2:]
    scale = 896 / (max(h,w)*1.2)
    resized = torch.nn.functional.interpolate(tensor, size=(round(h*scale), round(w*scale)),
                                              mode="bilinear", align_corners=False)
    square = torch.zeros((1,3,896,896), device="cuda")
    rh, rw = resized.shape[-2:]
    top, left = (896-rh)//2, (896-rw)//2
    square[:, :, top:top+rh, left:left+rw] = resized
    image = (square-square.new_tensor([.485,.456,.406])[None,:,None,None])/square.new_tensor([.229,.224,.225])[None,:,None,None]
    focal = 448/math.tan(math.radians(fov)/2)
    intrinsics = square.new_tensor([[[focal,0,448],[0,focal,448],[0,0,1]]])
    with torch.autocast("cuda", dtype=torch.float16):
        poses = estimator(image, is_training=False, nms_kernel_size=3, det_thresh=.25,
                          K=intrinsics, idx=None, max_dist=None)
    if len(poses) != 1:
        return None
    item = poses[0]
    joints = item["j3d"].float().cpu().numpy()
    span = (joints[16]-joints[17])+(joints[1]-joints[2])
    bearing = math.degrees(math.atan2(float(span[2]),float(span[0])))
    r = item["rotvec"].float().cpu().numpy().reshape(53,3)
    shift = item["transl_pelvis"].float().cpu().numpy().reshape(3)
    smplx = {"body_pose": r[1:22][None,None].tolist(), "root_pose": r[0][None,None].tolist(),
             "jaw_pose": r[52][None,None].tolist(), "lhand_pose": r[22:37][None,None].tolist(),
             "rhand_pose": r[37:52][None,None].tolist(), "trans": shift[None,None].tolist(),
             "expr": np.zeros((1,1,100)).tolist(), "leye_pose": [[[0.,0.,0.]]], "reye_pose": [[[0.,0.,0.]]]}
    return bearing, smplx, float(item["scores"])


def analyze(image, segment, estimator, fov):
    import torch
    image.thumbnail((1280,1280), Image.Resampling.LANCZOS)
    tensor = torch.from_numpy(np.array(image)).permute(2,0,1).float().cuda()/255.
    result = segment([tensor])[0]
    people = torch.where((result["labels"] == 1) & (result["scores"] >= .70))[0].tolist()
    if len(people) != 1:
        return {"rejected": "ambiguous people" if people else "no confident person"}
    index = people[0]
    alpha = Image.fromarray((result["masks"][index,0].cpu().numpy()>=.5).astype("uint8")*255)
    box = alpha.getbbox()
    if box is None:
        return {"rejected": "empty foreground"}
    x0,y0,x1,y1 = box
    width, height = image.size
    crop = image.crop(box)
    if min(x0,y0,width-x1,height-y1) < 2 or crop.height < 180:
        return {"rejected": "clipped or too small"}
    foreground = Image.new("RGB", crop.size, "white")
    foreground.paste(crop, mask=alpha.crop(box))
    result = pose_for_crop(foreground, estimator, fov)
    if result is None:
        return {"rejected": "ambiguous or missing pose"}
    bearing, pose, confidence = result
    # Connected components and apparent fullness are occlusion warnings, not a visibility oracle.
    import cv2
    mask = np.asarray(alpha.crop(box))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    area = float((mask > 0).mean())
    detached = count > 2 and sum(stats[1:,4])-max(stats[1:,4]) > .02*sum(stats[1:,4])
    occlusion = bool(area < .22 or detached)
    canvas = Image.new("RGB",(504,840),"white")
    thumb = ImageOps.contain(foreground,(458,764),Image.Resampling.LANCZOS)
    canvas.paste(thumb,((504-thumb.width)//2,(840-thumb.height)//2))
    sharpness = float(cv2.Laplacian(np.asarray(thumb.convert("L")),cv2.CV_32F).var())
    return {"bearing":bearing, "pose":pose, "confidence":confidence, "mask_fill":area,
            "occlusion_warning":occlusion, "sharpness":sharpness, "prepared":canvas,
            "pixel_sha256":hashlib.sha256(canvas.tobytes()).hexdigest()}


def separation(a,b):
    return abs((a-b+180)%360-180)


def select(candidates, budget=4, min_angle=12.):
    """Anchor near frontal, then greedy angular coverage with quality tie breaks."""
    unique = {}
    for candidate in candidates:
        if "rejected" not in candidate:
            unique.setdefault(candidate["pixel_sha256"], candidate)
    pool = list(unique.values())
    selected = []
    def quality(c):
        return 10*c["confidence"] + min(math.log1p(c["sharpness"]),6) - 30*c["occlusion_warning"]
    while len(selected) < budget and pool:
        def score(c):
            if not selected:
                return quality(c) - abs(c["bearing"])
            return quality(c) + min(separation(c["bearing"],x["bearing"]) for x in selected)
        winner = max(pool,key=score)
        selected.append(winner)
        pool = [c for c in pool if c is not winner and separation(c['bearing'],winner['bearing']) >= min_angle]
    missing = [name for name,angle in (("front",0),("side +90",90),("rear",180),("side -90",-90))
               if all(separation(row["bearing"],angle)>45 for row in selected)]
    return selected, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+",type=Path)
    for key in ("upstream","pose-assets","human-models","mask","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stride",type=int,default=15)
    parser.add_argument("--limit",type=int,default=48)
    parser.add_argument("--fov",type=float,default=60.)
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Additional counterclockwise rotation after metadata orientation")
    parser.add_argument("--min-angle", type=float, default=12., help="Minimum estimated separation in degrees")
    args = parser.parse_args()
    if not 0 <= args.min_angle <= 180 or args.limit < 1 or args.stride < 1 or not 15 < args.fov < 140 or args.output.exists():
        parser.error("Use positive stride and sample limit, plausible FOV and a fresh output directory")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TORCH_COMPILE_DISABLE="1")
    candidates = []
    with models(args) as (segment, estimator):
        for i, digest, frame, image in frames(args.paths,args.stride,args.limit):
            if args.rotate:
                image = image.rotate(args.rotate, expand=True)
            row = analyze(image,segment,estimator,args.fov)
            row.update(source_index=i, source_sha256=digest, frame=frame)
            candidates.append(row)
            print(i,frame,row.get("rejected", row.get("bearing")),flush=True)
    chosen, missing = select(candidates, min_angle=args.min_angle)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)/"capture"
        root.mkdir()
        if chosen:
            (root/"anchor.json").write_text(json.dumps(chosen[0]["pose"],allow_nan=False))
        for i,row in enumerate(chosen):
            filename = f"view-{i}.png"
            row["prepared"].save(root/filename)
            row["selected_file"] = filename
        for row in candidates:
            row.pop("prepared",None)
        record = {"schema":"local-3d-studio/observations-v1", "source":"real input pixels",
                  "estimated":["mask","view direction","SMPL-X pose","camera-space translation"],
                  "assumed_crop_fov_degrees":args.fov,"synthetic_views":0,
                  "rotate_ccw":args.rotate, "min_separation_degrees":args.min_angle,
                  "stride":args.stride, "limit":args.limit, "missing_sectors":missing, "candidates":candidates,
                  "ordered_inputs":[row["selected_file"] for row in chosen]}
        (root/"capture.json").write_text(json.dumps(record,indent=2,allow_nan=False))
        root.rename(args.output)
    if not chosen:
        raise SystemExit("No usable views. See capture.json for rejection reasons and check input orientation.")
    print(len(chosen),"selected. Missing sectors:",missing)


if __name__ == "__main__":
    main()
