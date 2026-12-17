"""Save a field and its reusable native deformation state in one validated fit."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

import studio
import studio_field as field


SCHEMA = "local-3d-studio/canonical-v1"
SPARSE_SCHEMA = "local-3d-studio/experimental-sparse-v1"
ATTRIBUTES = ("offset_xyz", "rotation", "scaling", "opacity", "shs")
NATIVE_SHAPES = {
    **{name: shape for name, shape in field.FIELD_SHAPES.items() if name != "xyz"},
    "neutral_coords": (160000, 3),
    "offset_xyz": (160000, 3),
    "transform_mat_neutral_pose": (55, 4, 4),
    "betas": (1, 10),
}


def array(tensor):
    return tensor.detach().contiguous().cpu().numpy()


def sparse_lock(lock, count, mirror=False):
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError("Experimental capture requires one to four distinct prepared images")
    if mirror and count != 1:
        raise ValueError("The mirror control requires exactly one measured image")
    suffix = "-mirror-control" if mirror else ""
    return {**lock, "views": count + int(mirror),
            "id": f"lhmpp-pixelshuffle-experimental-{count}view{suffix}-v1"}


def mirror_control(image, original):
    """Fingerprint the synthesized raster directly, independently of PNG encoding."""
    mirrored = np.ascontiguousarray(image[:, ::-1])
    if np.array_equal(image, mirrored):
        raise ValueError("The mirror would duplicate the measured pixels")
    return mirrored, {"size_bytes": mirrored.nbytes,
                      "sha256": hashlib.sha256(mirrored.tobytes()).hexdigest(),
                      "encoding": "rgb8-hwc-840x504", "operation": "horizontal_flip",
                      "source_sha256": original["sha256"]}


def pose_arrays(data):
    """Validate the standard batched pose. The network supplies its own identity betas."""
    raw = json.loads(data)
    if not isinstance(raw, dict) or set(raw) - {"betas"} != set(field.POSE_SHAPES):
        raise ValueError("Expected one full Studio SMPL-X pose, with optional source betas")
    result = {}
    for key, shape in field.POSE_SHAPES.items():
        value = np.asarray(raw[key])
        if value.shape != shape or value.dtype.kind not in "fiu":
            raise ValueError(f"Expected numeric {key} with shape {shape}")
        value = value.astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} in pose")
        result[key] = value
    return result


def sparse_inputs(paths, anchor_pose):
    from PIL import Image

    images, identities = [], []
    for path in paths:
        data, identity = field.read_input(path)
        with Image.open(io.BytesIO(data)) as image:
            if image.size != (504, 840) or image.mode != "RGB" or image.format != "PNG":
                raise ValueError(f"Expected a 504-by-840 RGB PNG: {path.name}")
            images.append(np.array(image))
        identities.append(identity)
    if len({image.tobytes() for image in images}) != len(images):
        raise ValueError("Each measured appearance input must have distinct pixels")
    pose_data, pose_id = field.read_input(anchor_pose)
    return np.stack(images), identities, pose_arrays(pose_data), pose_id


def validate_native(state):
    if set(state) != set(NATIVE_SHAPES):
        raise ValueError("Unexpected or missing canonical arrays")
    for key, shape in NATIVE_SHAPES.items():
        value = state[key]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid native {key} array")
    if np.min(state["scaling"]) <= 0 or np.any(np.linalg.norm(state["rotation"], axis=1) == 0):
        raise ValueError("Invalid canonical scale or rotation")
    if np.min(state["opacity"]) < 0 or np.max(state["opacity"]) > 1:
        raise ValueError("Invalid canonical opacity")


def capture_rest(renderer, animate, attrs, queries, anchor):
    """Call the same skinning code at zero pose, with identity betas retained."""
    import torch

    body = renderer.smplx_model
    pose = {name: torch.zeros_like(anchor[name]) for name in field.POSE_SHAPES}
    pose.update(betas=anchor["betas"], transform_mat_neutral_pose=anchor["transform_mat_neutral_pose"])
    meta = body.obtain_query_info(1)
    posed, _ = animate(renderer, attrs, queries, pose, mesh_meta=meta)
    rest = {key: array(getattr(posed[0], key)) for key in field.FIELD_SHAPES}

    # Match SMPLXDiffusedVoxelSkinning.get_transform_mat_vertex: the volume
    # is queried at learned centers, with a mesh override on hands and face.
    weights = body.query_voxel_skinning_weights((queries + attrs.offset_xyz)[None])[0]
    fixed = body.is_rhand | body.is_lhand | body.is_face
    weights[fixed] = body.skinning_weight[fixed]
    zero = body.smplx_layer(
        global_orient=pose["root_pose"], body_pose=pose["body_pose"].flatten(1),
        left_hand_pose=pose["lhand_pose"].flatten(1), right_hand_pose=pose["rhand_pose"].flatten(1),
        jaw_pose=pose["jaw_pose"], leye_pose=pose["leye_pose"], reye_pose=pose["reye_pose"],
        expression=pose["expr"], betas=pose["betas"],
    )
    rest.update(
        joints=array(zero.joints[0, :55]), parents=array(body.smplx_layer.parents).astype(np.int32),
        rest_mesh_vertices=array(zero.vertices[0]), weights=array(weights),
        mesh_faces=np.asarray(body.smplx_layer.faces, dtype=np.int32),
        mesh_weights=array(body.smplx_layer.lbs_weights),
        point_ids=np.arange(len(weights), dtype=np.uint32),
        query_indx=array(meta["query_indx"]).reshape(-1).astype(np.int32),
    )
    for name in ("is_face", "is_cavity", "is_lhand", "is_rhand", "is_upper_body", "is_lower_body"):
        rest[name] = array(meta[name]).reshape(-1)
    return rest


def capture_inference(args, images, pose):
    # Extend the pinned v0.2.1 entry point without changing its source or
    # repeating its stochastic inference. This runs in a dedicated CLI process.
    layout = field.asset_layout
    saved = {}

    @contextmanager
    def recording_layout(human_models, priors):
        with layout(human_models, priors):
            import torch
            from core.models.rendering.gsplat_renderer import GSPlatFeatRenderer
            animate = GSPlatFeatRenderer.animate_gs_model

            def remember(renderer, gs_attr, query_points, smplx_data, *args, **kwargs):
                saved["last"] = (renderer, gs_attr, query_points, smplx_data)
                return animate(renderer, gs_attr, query_points, smplx_data, *args, **kwargs)

            with patch.object(GSPlatFeatRenderer, "animate_gs_model", remember):
                if args.unconstrained:
                    # The released runner creates a four-entry validity mask.
                    # Supply one entry per real view, without duplicating pixels.
                    from core.models import ModelHumanA4OLRM
                    infer = ModelHumanA4OLRM.infer_single_view

                    def fit_sparse(model, refs, *args, **kwargs):
                        kwargs["ref_imgs_bool"] = torch.ones(refs.shape[:2], dtype=torch.bool, device=refs.device)
                        return infer(model, refs, *args, **kwargs)

                    with patch.object(ModelHumanA4OLRM, "infer_single_view", fit_sparse):
                        yield
                else:
                    yield
            # The last call from the pinned runner is the anchor articulation.
            renderer, attrs, queries, anchor = saved.pop("last")
            native = {name: array(getattr(attrs, name)) for name in ATTRIBUTES}
            native.update(neutral_coords=array(queries), betas=array(anchor["betas"]),
                          transform_mat_neutral_pose=array(anchor["transform_mat_neutral_pose"]))
            validate_native(native)
            with torch.inference_mode():
                saved["rest"] = capture_rest(renderer, animate, attrs, queries, anchor)
            saved["native"] = native

    with patch.object(field, "asset_layout", recording_layout):
        arrays, runtime = field.infer(args, images, pose)
    return arrays, runtime, saved["native"], saved["rest"]


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(args):
    for name in ("upstream", "weights", "human_models", "priors", "output", "anchor_pose"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    lock = studio.load_lock()
    if args.current:
        revision, published = studio.current_lock()
        if not studio.same_model(lock, published):
            raise ValueError(f"Install the published builder at revision {revision}")
    if studio.sha256_file(field.__file__) != lock["runner"]["sha256"]:
        raise ValueError("Canonical capture requires the validated field runner")
    if args.unconstrained:
        lock = sparse_lock(lock, len(args.images), args.synthetic_mirror)
        images, image_ids, pose, pose_id = sparse_inputs(args.images, args.anchor_pose)
        if args.synthetic_mirror:
            synthetic, synthetic_id = mirror_control(images[0], image_ids[0])
            images = np.stack((images[0], synthetic))
            image_ids.append(synthetic_id)
    else:
        if args.synthetic_mirror:
            raise ValueError("The mirror control requires --unconstrained")
        if len(args.images) != 4:
            raise ValueError("Expected four views. For one to three use experimental --unconstrained.")
        images, image_ids, pose, pose_id = field.load_inputs(args.images, args.anchor_pose)
    pose_bytes = args.anchor_pose.read_bytes()
    if hashlib.sha256(pose_bytes).hexdigest() != pose_id["sha256"]:
        raise ValueError("Anchor pose changed while preparing the run")
    model_files = studio.check_model_files(args.upstream, args.weights, lock)
    field.check_assets(args.human_models, field.BODY_FILES)
    field.check_assets(args.priors, field.PRIOR_FILES)
    arrays, runtime, native, rest = capture_inference(args, images, pose)
    with np.load(args.human_models / "smplx/SMPLX_NEUTRAL.npz", allow_pickle=False) as template:
        triangles = rest["mesh_faces"][template["lmk_faces_idx"]]
        corners = rest["rest_mesh_vertices"][triangles]
        rest["face_landmarks"] = (corners * template["lmk_bary_coords"][:, :, None]).sum(1).astype(np.float32)
    if (rest["weights"].shape != (160000, 55) or np.any(rest["weights"] < 0)
            or not np.allclose(rest["weights"].sum(1), 1, atol=1e-5)
            or not all(np.isfinite(value).all() for value in rest.values())):
        raise ValueError("Invalid rest field or skinning weights")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        staging = Path(folder) / "character"
        staging.mkdir()
        np.savez(staging / "field.npz", **arrays)
        np.savez(staging / "canonical.npz", **native)
        np.savez(staging / "rest.npz", **rest)
        (staging / "anchor.json").write_bytes(pose_bytes)
        receipt = {
            **studio.expected_receipt(lock), **model_files, "studio_revision": studio.studio_revision(),
            "images": image_ids, "anchor_pose": pose_id,
            "artifact": {"file": "field.npz", **studio.file_identity(staging / "field.npz")},
            "arrays": {name: {"shape": list(a.shape), "dtype": str(a.dtype),
                              "sha256": hashlib.sha256(a.tobytes()).hexdigest()} for name, a in arrays.items()},
            "field_seed": 0, "runtime": runtime,
        }
        write_json(staging / "manifest.json", receipt)
        studio.verify(staging, lock)
        files = {name: studio.file_identity(staging / name) for name in
                 ("canonical.npz", "rest.npz", "field.npz", "anchor.json", "manifest.json")}
        package = {
            "schema": SPARSE_SCHEMA if args.unconstrained else SCHEMA,
            "character_id": files["canonical.npz"]["sha256"], "files": files,
            "measured_view_count": len(args.images), "synthetic_view_count": int(args.synthetic_mirror),
            "point_count": len(rest["point_ids"]), "point_key": ["character_id", "point_ids"],
            "exporter_sha256": studio.sha256_file(__file__), "model_id": lock["id"],
            "rest_space": {"length": "metre", "axes": "SMPL-X right-handed, Y up, +Z anterior",
                           "rotation": "wxyz", "root": "zero translation, zero rotation"},
            "appearance": "captured-light RGB in shs[:,0,:]",
            "body_assets": field.BODY_FILES, "priors": field.PRIOR_FILES,
        }
        write_json(staging / "canonical.json", package)
        if args.output.exists():
            raise FileExistsError(args.output)
        staging.rename(args.output)
    print(json.dumps({"character_id": package["character_id"], "path": str(args.output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, type=Path, metavar="RGB_PNG")
    parser.add_argument("--unconstrained", action="store_true",
                        help="Experimental one-to-four-view profile, distinct from the four-view benchmark")
    parser.add_argument("--synthetic-mirror", action="store_true",
                        help="Add a labeled horizontal reflection to one experimental source as a control")
    parser.add_argument("--current", action="store_true", help="Require the current published field builder")
    for name in ("anchor-pose", "upstream", "weights", "human-models", "priors", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    export(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        sys.exit(f"Studio canonical: {exc}")
