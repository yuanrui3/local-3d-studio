"""Build the Studio four-view Gaussian field from prepared RGB views and one posed anchor."""

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from unittest.mock import patch

from studio import check_model_files, file_identity, load_lock, sha256_file, studio_revision


# The model constructor reads pickle files. Check the publisher's exact file
# identities before exposing these directories to upstream code.
BODY_FILES = {
    "smplx/SMPLX_NEUTRAL.npz": "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992",
    "smplx/SMPLX_MALE.npz": "ab318e3f37d2bfaae26abf4e6fab445c2a610e1d63714794d60379cc263bc2a5",
    "smplx/SMPLX_FEMALE.npz": "b2a3686c9d6d218ff6822fba411c607a3c8125a70af340f384ce68bebecabe0e",
    "smplx/SMPL-X__FLAME_vertex_ids.npy": "7e70cdc3659aae699b9732e8dd4af49106310c69b90dc83d9f73e96dbf871e49",
    "smplx/MANO_SMPLX_vertex_ids.pkl": "e5abe70b6574de25470475091e8008314a5b90127eb48c3e63bfa0adf8c04dcf",
    "flame/FLAME_NEUTRAL.pkl": "efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b",
    "flame/flame_static_embedding.pkl": "2881bdad8e61e87aad83a3df2e04655c534694089f68ca7144e7350da9e8ad62",
    "flame/2019/generic_model.pkl": "e7f4f6ac7aa97045b3989893386aa94dc5245ded7105bbbf44116bfdf801a050",
}
PRIOR_FILES = {
    "voxel_grid/human_prior_constrain.npz": "52a9d4c2a107012a12491f07f1b5d0874c024d35cedef49def992c63927f41ea",
    "voxel_grid/cano_1_volume.npz": "c392f6a5c8c9ebde25365f2fb8cb8a66ae90e6330eb761ea7f59450cb6ac7bff",
    "dense_sample_points/1_160000.ply": "b07679d85019cc493ed3b42b7711a4430e1d35754e5e93a64d13f2ec08550ec6",
}
POSE_SHAPES = {
    "root_pose": (1, 1, 3), "body_pose": (1, 1, 21, 3),
    "lhand_pose": (1, 1, 15, 3), "rhand_pose": (1, 1, 15, 3),
    "jaw_pose": (1, 1, 3), "leye_pose": (1, 1, 3), "reye_pose": (1, 1, 3),
    "trans": (1, 1, 3), "expr": (1, 1, 100),
}
FIELD_SHAPES = {
    "xyz": (160000, 3), "opacity": (160000, 1), "rotation": (160000, 4),
    "scaling": (160000, 3), "shs": (160000, 1, 3),
}


def check_assets(root, pins):
    for name, digest in pins.items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"Asset differs from the validated version: {name}")


def read_input(path):
    data = path.read_bytes()
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def load_inputs(paths, pose_path):
    import numpy as np
    from PIL import Image

    images, identities = [], []
    for path in paths:
        data, identity = read_input(path)
        with Image.open(io.BytesIO(data)) as image:
            if image.size != (504, 840) or image.mode != "RGB" or image.format != "PNG":
                raise ValueError(f"Expected a 504-by-840 RGB PNG: {path.name}")
            images.append(np.array(image))
        identities.append(identity)
    if len({image.tobytes() for image in images}) != 4:
        raise ValueError("Supply four distinct prepared views of the same pose.")
    pose_data, pose_identity = read_input(pose_path)
    raw = json.loads(pose_data)
    if not isinstance(raw, dict) or set(raw) - {"betas"} != set(POSE_SHAPES):
        raise ValueError(f"Expected anchor pose keys {list(POSE_SHAPES)} and optional betas.")
    shapes = dict(POSE_SHAPES)
    if "betas" in raw:
        shapes["betas"] = (1, 10)
    pose = {}
    for name, shape in shapes.items():
        value = np.asarray(raw[name])
        if value.dtype.kind not in "fiu" or value.shape != shape:
            raise ValueError(f"Expected a numeric {name} array with shape {shape}.")
        value = value.astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite anchor pose values in {name}.")
        pose[name] = value
    return np.stack(images), identities, pose, pose_identity


@contextmanager
def asset_layout(human_models, priors):
    # The pinned constructor uses paths relative to its working directory.
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="studio-four-view-") as scratch:
        links = Path(scratch) / "pretrained_models"
        links.mkdir()
        (links / "human_model_files").symlink_to(human_models, target_is_directory=True)
        for directory in ("voxel_grid", "dense_sample_points"):
            (links / directory).symlink_to(priors / directory, target_is_directory=True)
        os.chdir(scratch)
        try:
            yield
        finally:
            os.chdir(original)


def canonical_inputs(torch):
    # Canonical query pose and 210x350 synthetic pinhole used in the field study.
    neutral = {k: torch.zeros(shape, device="cuda") for k, shape in POSE_SHAPES.items()}
    neutral["betas"] = torch.zeros(1, 10, device="cuda")
    for joint, angle in ((0, 15), (1, -15), (15, -30), (16, 30)):
        neutral["body_pose"][0, 0, joint, 2] = math.radians(angle)
    neutral["root_pose"][0, 0, 0] = math.pi
    neutral["trans"][0, 0, 2] = 2.5
    camera = torch.eye(4, device="cuda").reshape(1, 1, 4, 4)
    intrinsics = camera.clone()
    intrinsics[0, 0, 0, 0] = intrinsics[0, 0, 1, 1] = 350
    intrinsics[0, 0, 0, 2], intrinsics[0, 0, 1, 2] = 105, 175
    return neutral, camera, intrinsics, torch.ones(1, 1, 3, device="cuda")


def infer(args, images, pose):
    import numpy as np
    os.environ.update(TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    if torch.__version__ != "2.3.0+cu121" or not torch.cuda.is_available():
        raise RuntimeError("This model requires the validated Linux torch 2.3.0+cu121 CUDA runtime.")
    torch._dynamo.config.disable = True
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    import gsplat.csrc  # Require the precompiled renderer used by the pinned model.
    from accelerate import Accelerator
    from safetensors.torch import load_file

    config = json.loads((args.weights / "config.json").read_bytes())
    sys.path.insert(0, str(args.upstream))
    with asset_layout(args.human_models, args.priors), torch.inference_mode():
        from core.models import ModelHumanA4OLRM
        from core.models.encoders.dinov2.hub import backbones
        Accelerator()
        # The verified checkpoint contains the entire image encoder.
        build_backbone = backbones._make_dinov2_model

        def build_without_download(**kwargs):
            kwargs["pretrained"] = False
            return build_backbone(**kwargs)

        with patch.object(backbones, "_make_dinov2_model", build_without_download):
            config.update(human_model_path=str(args.human_models), use_face_id=False)
            model = ModelHumanA4OLRM(**config)
        state = load_file(str(args.weights / "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        tensor_count = len(state)
        del state
        model.to("cuda").eval()

        torch.cuda.synchronize()
        torch.manual_seed(0)
        started = time.monotonic()
        ref = torch.as_tensor(images, dtype=torch.float32, device="cuda").permute(0, 3, 1, 2)[None] / 255
        neutral, camera, intrinsics, bg = canonical_inputs(torch)
        gs, queries, transform, _, _, _, _, shape = model.infer_single_view(
            ref, None, None, render_c2ws=camera, render_intrs=intrinsics, render_bg_colors=bg,
            smplx_params=neutral, return_pred_shape=True,
            ref_imgs_bool=torch.ones(1, 4, dtype=torch.bool, device="cuda"))
        anchor = {name: torch.as_tensor(pose[name], device="cuda")[0] for name in POSE_SHAPES}
        anchor.update(betas=shape, transform_mat_neutral_pose=transform[0])
        posed, _ = model.renderer.animate_gs_model(gs[0], queries["neutral_coords"][0], anchor,
                   debug=False, mesh_meta=model.renderer.smplx_model.obtain_query_info(1))
        torch.cuda.synchronize()
        runtime = {
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "python": platform.python_version(), "inference_seconds": time.monotonic() - started,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "strictly_loaded_tensors": tensor_count,
        }
        arrays = {}
        for name, dimensions in FIELD_SHAPES.items():
            array = getattr(posed[0], name).detach().contiguous().cpu().numpy()
            if array.shape != dimensions or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Unexpected values or dimensions in native {name}.")
            arrays[name] = array
    return arrays, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs=4, type=Path, required=True, metavar="RGB_PNG",
                        help="Four distinct prepared 504x840 RGB PNGs, anchor first")
    parser.add_argument("--anchor-pose", type=Path, required=True, help="Anchor SMPL-X parameters as JSON")
    parser.add_argument("--upstream", type=Path, required=True, help="Clean pinned LHM-plusplus Git checkout")
    parser.add_argument("--weights", type=Path, required=True, help="Directory with config.json and model.safetensors")
    parser.add_argument("--human-models", type=Path, required=True, help="Licensed smplx/ and flame/ parent")
    parser.add_argument("--priors", type=Path, required=True, help="Licensed voxel_grid/ and dense_sample_points/ parent")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    for key in ("anchor_pose", "upstream", "weights", "human_models", "priors", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    lock = load_lock()
    images, image_ids, pose, pose_id = load_inputs(args.images, args.anchor_pose)
    model_files = check_model_files(args.upstream, args.weights, lock)
    check_assets(args.human_models, BODY_FILES)
    check_assets(args.priors, PRIOR_FILES)
    arrays, runtime = infer(args, images, pose)
    import numpy as np
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        field = staging / "field.npz"
        np.savez(field, **arrays)
        receipt = {
            "model_id": lock["id"], "studio_revision": studio_revision(), **model_files,
            "checkpoint_revision": lock["checkpoint"]["revision"], "runner_sha256": sha256_file(__file__),
            "images": image_ids, "anchor_pose": pose_id, "artifact": {"file": field.name, **file_identity(field)},
            "arrays": {k: {"shape": list(a.shape), "dtype": str(a.dtype),
                          "sha256": hashlib.sha256(a.tobytes()).hexdigest()} for k, a in arrays.items()},
            "field_seed": 0, "runtime": runtime,
        }
        (staging / "manifest.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        staging.rename(args.output)
    print(json.dumps({"field": str(args.output / "field.npz"), "sha256": receipt["artifact"]["sha256"]}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(f"Studio field: {exc}")
