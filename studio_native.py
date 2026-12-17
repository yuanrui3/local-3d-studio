"""Verify a Studio canonical export or animate it with the original LHM++ deformer."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

import studio
import studio_field as field
from studio_canonical import (
    ATTRIBUTES, SCHEMA, SPARSE_SCHEMA, array, mirror_control, pose_arrays, sparse_lock, validate_native, write_json,
)


def read_pose(data):
    """Use the Studio input convention. A new motion cannot override the fitted shape."""
    return {k: v[0] for k, v in pose_arrays(data).items()}


def verify_source(directory, images=None, anchor_pose=None, expected_id=None):
    """Check both the original field receipt and the identity-specific animation state."""
    directory = Path(directory)
    lock = studio.load_lock()
    record = json.loads((directory / "canonical.json").read_bytes())
    synthetic = record.get("synthetic_view_count", 0)
    if type(synthetic) is not int or synthetic not in (0, 1) or (synthetic and record["schema"] != SPARSE_SCHEMA):
        raise ValueError("Unsupported synthetic input profile")
    if record["schema"] == SPARSE_SCHEMA:
        lock = sparse_lock(lock, record["measured_view_count"], bool(synthetic))
    if record["schema"] not in (SCHEMA, SPARSE_SCHEMA) or record["model_id"] != lock["id"]:
        raise ValueError("Unsupported canonical package")
    if record.get("measured_view_count", 4) + synthetic != lock["views"]:
        raise ValueError("Input counts differ from the selected capture profile")
    studio.verify(directory, lock)
    if expected_id is not None and record["character_id"] != expected_id:
        raise ValueError("Unexpected canonical character ID")
    if record["body_assets"] != field.BODY_FILES or record["priors"] != field.PRIOR_FILES:
        raise ValueError("Body or deformation prior profile changed")
    for name in ("canonical.npz", "field.npz", "rest.npz", "manifest.json", "anchor.json"):
        if studio.file_identity(directory / name) != record["files"][name]:
            raise ValueError(f"Changed canonical package member: {name}")
    if record["files"]["canonical.npz"]["sha256"] != record["character_id"]:
        raise ValueError("Canonical identity mismatch")
    receipt = json.loads((directory / "manifest.json").read_bytes())
    measured = receipt["images"][:lock["views"] - synthetic]
    if images is not None and [studio.file_identity(p) for p in images] != measured:
        raise ValueError("Original ordered source images differ from the fit")
    if synthetic:
        mirror = receipt["images"][-1]
        if (mirror.get("source_sha256") != measured[0]["sha256"]
                or mirror.get("operation") != "horizontal_flip" or mirror.get("encoding") != "rgb8-hwc-840x504"
                or mirror.get("size_bytes") != 840 * 504 * 3):
            raise ValueError("Invalid synthetic mirror provenance")
        if images is not None:
            from PIL import Image
            with Image.open(images[0]) as img:
                _, expected = mirror_control(np.asarray(img), measured[0])
            if expected != mirror:
                raise ValueError("Synthetic mirror pixels differ from the receipt")
    if anchor_pose is not None and studio.file_identity(anchor_pose) != receipt["anchor_pose"]:
        raise ValueError("Original anchor pose differs from the fit")
    if receipt["anchor_pose"] != record["files"]["anchor.json"]:
        raise ValueError("Packaged anchor pose differs from the fit")
    read_pose((directory / "anchor.json").read_bytes())
    with np.load(directory / "canonical.npz", allow_pickle=False) as archive:
        native = dict(archive)
    validate_native(native)
    n = native["neutral_coords"].shape[0]
    if record["point_count"] != n:
        raise ValueError("Unexpected number of points")
    with np.load(directory / "rest.npz", allow_pickle=False) as rest:
        weights = rest["weights"]
        if weights.shape != (n, 55) or np.any(weights < 0) or not np.allclose(weights.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid skinning weights")
        if not np.array_equal(rest["point_ids"], np.arange(n)):
            raise ValueError("Invalid point correspondence")
        parents = rest["parents"]
        if (parents.shape != (55,) or parents[0] != -1 or np.any(parents[1:] < 0)
                or np.any(parents[1:] >= np.arange(1, 55))):
            raise ValueError("Invalid rig hierarchy")
        if rest["joints"].shape != (55, 3) or not np.isfinite(rest["joints"]).all():
            raise ValueError("Invalid rig joints")
        with np.load(directory / "field.npz", allow_pickle=False) as anchor:
            for key, shape in field.FIELD_SHAPES.items():
                value = anchor[key]
                if not all(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all()
                           for a in (value, rest[key])):
                    raise ValueError(f"Invalid posed or rest data for {key}")
                fingerprint = {"shape": list(shape), "dtype": "float32",
                               "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
                if receipt["arrays"][key] != fingerprint:
                    raise ValueError(f"Invalid recorded array identity for {key}")
                if key in ("scaling", "opacity", "shs"):
                    if not np.array_equal(native[key], value) or not np.array_equal(native[key], rest[key]):
                        raise ValueError(f"Native point appearance changed at {key}")
    return record, native


def apply_appearance(native, character_id, data):
    """Apply a sparse RGB layer only to the specific realization it was approved on."""
    with np.load(io.BytesIO(data), allow_pickle=False) as layer:
        if layer["character_id"].item() != character_id:
            raise ValueError("Appearance edits belong to a different canonical character")
        if "delta_xyz" in layer and np.any(layer["delta_xyz"]):
            raise ValueError("Portable rest-space offsets cannot be applied to native query coordinates")
        ids, rgb = layer["point_ids"], layer["rgb"]
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
                or np.any(ids >= len(native["shs"])) or np.any(ids < 0)):
            raise ValueError("Expected distinct in-range integer point IDs")
        if (rgb.shape != (len(ids), 3) or rgb.dtype.kind != "f" or not np.isfinite(rgb).all()
                or np.any(rgb < 0) or np.any(rgb > 1)):
            raise ValueError("Expected finite RGB in [0, 1] per edited point")
        native["shs"][ids, 0] = rgb


def make_deformer(upstream, human_models, priors):
    """Construct only the body skinning module, with no feature decoder or checkpoint."""
    if studio._root_commit(upstream) != studio.load_lock()["upstream"]["commit"]:
        raise ValueError("Unexpected LHM++ source revision")
    if studio._git(upstream, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Upstream tracked source differs from the pinned revision")
    field.check_assets(human_models, field.BODY_FILES)
    field.check_assets(priors, field.PRIOR_FILES)
    os.environ.update(TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    if torch.__version__ != "2.3.0+cu121" or not torch.cuda.is_available():
        raise RuntimeError("Use the same Torch 2.3.0+cu121 GPU environment as the fit")
    torch.set_num_threads(4)
    torch._dynamo.config.disable = True
    sys.path.insert(0, str(upstream))
    with field.asset_layout(human_models, priors):
        from core.models.rendering.gsplat_renderer import GSPlatFeatRenderer
        from core.models.rendering.skinnings.smplx_diffused_voxel_skinning import SMPLXDiffusedVoxelSkinning

        class NativeDeformer(GSPlatFeatRenderer):
            def __init__(self):
                # Only animate_gs_model and its geometric helpers are used.
                torch.nn.Module.__init__(self)
                self.gs_net = SimpleNamespace(use_rgb=True)
                self.smplx_model = SMPLXDiffusedVoxelSkinning(
                    human_model_path=str(human_models), gender="neutral", subdivide_num=1,
                    expr_param_dim=100, shape_param_dim=10, cano_pose_type=1,
                    dense_sample_points=160000,
                )

        return NativeDeformer().to("cuda").eval()


class NativeCharacter:
    """Upload a frozen identity once, then supply independent SMPL-X poses."""

    def __init__(self, renderer, native):
        import torch
        validate_native(native)
        self.renderer = renderer
        self.meta = renderer.smplx_model.obtain_query_info(1)
        tensors = {key: torch.as_tensor(value, device="cuda") for key, value in native.items()}
        self.attrs = SimpleNamespace(use_rgb=True, **{name: tensors[name] for name in ATTRIBUTES})
        self.queries = tensors["neutral_coords"]
        self.identity = {key: tensors[key] for key in ("betas", "transform_mat_neutral_pose")}

    def pose(self, pose_bytes):
        import torch
        controls = read_pose(pose_bytes)
        with torch.inference_mode():
            params = {key: torch.as_tensor(value, device="cuda") for key, value in controls.items()}
            posed, _ = self.renderer.animate_gs_model(
                self.attrs, self.queries, {**params, **self.identity}, mesh_meta=self.meta)
            result = {name: array(getattr(posed[0], name)) for name in field.FIELD_SHAPES}
            if not all(np.isfinite(a).all() for a in result.values()):
                raise ValueError("Motion generated non-finite values")
            return result


def animate(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    record, native = verify_source(args.source, expected_id=args.character_id)
    receipt = {"schema": "local-3d-studio/posed-sequence-v1", "character_id": record["character_id"],
               "checkpoint_loaded": False, "layers": [], "frames": [],
               "runner_sha256": studio.sha256_file(__file__)}
    for path in args.layer:
        data = path.read_bytes()
        apply_appearance(native, record["character_id"], data)
        receipt["layers"].append(hashlib.sha256(data).hexdigest())
    renderer = make_deformer(args.upstream.resolve(), args.human_models.resolve(), args.priors.resolve())
    character = NativeCharacter(renderer, native)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        destination = Path(tmp) / "sequence"
        destination.mkdir()
        for i, path in enumerate(args.poses):
            data = path.read_bytes()
            start = time.perf_counter()
            result = character.pose(data)
            seconds = time.perf_counter() - start
            field_path = destination / f"{i:06d}.npz"
            np.savez(field_path, **result)
            receipt["frames"].append({"file": field_path.name, "sha256": studio.sha256_file(field_path),
                                      "pose_sha256": hashlib.sha256(data).hexdigest(), "pose_seconds": seconds})
        import torch
        receipt["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        write_json(destination / "sequence.json", receipt)
        if args.output.exists():
            raise FileExistsError(args.output)
        destination.rename(args.output)
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("verify", help="Verify canonical state, array identities and optional source files")
    check.add_argument("--images", type=Path, nargs="+")
    check.add_argument("--anchor-pose", type=Path)
    run = commands.add_parser("animate", help="Deform one identity without the reconstruction checkpoint")
    for cmd in (check, run):
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--character-id", help="Expected identity SHA-256 from your production record")
    for name in ("upstream", "human-models", "priors", "output"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--poses", type=Path, nargs="+", required=True)
    run.add_argument("--layer", type=Path, action="append", default=[], help="ID-bound sparse RGB NPZ, repeatable")
    args = parser.parse_args()
    if args.action == "animate":
        animate(args)
    else:
        record, _ = verify_source(args.source, args.images, args.anchor_pose, args.character_id)
        print(json.dumps({"verified": True, "character_id": record["character_id"],
                          "ordered_images_checked": args.images is not None,
                          "original_pose_checked": args.anchor_pose is not None}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        sys.exit(f"Studio native: {exc}")
