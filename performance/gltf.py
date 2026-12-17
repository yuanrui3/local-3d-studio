"""Export a local, skinned glTF 2.0 triangle proxy and independent body clips."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .motion import JOINT_NAMES, make_clips, _skeleton, _values


def _mesh_color(rest, vertices):
    """Estimate captured-light vertex colors from nearby opaque splats in rest space."""
    from scipy.spatial import cKDTree

    opacity = np.asarray(rest["opacity"]).reshape(-1)
    active = opacity > .1
    if np.count_nonzero(active) < 8:
        raise ValueError("Insufficient visible points for color transfer")
    distance, index = cKDTree(rest["xyz"][active]).query(vertices, k=8)
    weights = opacity[active][index] / (distance**2 + .002**2)
    weights /= weights.sum(axis=1, keepdims=True)
    color = (np.asarray(rest["shs"])[active, 0][index] * weights[..., None]).sum(axis=1)
    color = np.clip(color, 0, 1)
    # The Studio RGB field is display-referred. glTF vertex colors are linear.
    return np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055)**2.4)


def _quaternions(rotvec):
    angle = np.linalg.norm(rotvec, axis=1, keepdims=True)
    xyzw = np.column_stack([.5*np.sinc(angle/(2*np.pi))*rotvec, np.cos(angle/2)])
    # Keep neighboring keys in the same quaternion hemisphere.
    signs = np.where((xyzw[1:] * xyzw[:-1]).sum(axis=1) < 0, -1, 1)
    xyzw[1:] *= np.cumprod(signs)[:, None]
    return xyzw


def write_glb(rest, clips, destination, *, source_sha256, attribution):
    """Write a self-contained binary glTF. Supply capture-specific rights and credit."""
    joints, parents = _skeleton(rest["joints"], rest["parents"])
    vertices = np.asarray(rest["rest_mesh_vertices"], dtype=np.float32)
    _values(vertices, (len(vertices), 3))
    faces = np.asarray(rest["mesh_faces"])
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected indexed triangles on the rest mesh")
    weights = _values(rest["mesh_weights"], (len(vertices), len(joints)))
    if np.min(weights) < 0 or np.min(weights.sum(axis=1)) <= 0:
        raise ValueError("Each vertex needs valid nonnegative skinning weights")
    indices = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(weights, indices, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    indices[weights == 0] = 0
    if not attribution.strip() or len(source_sha256) != 64:
        raise ValueError("Provide the rest archive SHA-256 and explicit capture attribution")
    doc = {
        "asset": {"version": "2.0", "generator": "Local 3D Studio", "copyright": attribution,
                  "extras": {"sourceRestSha256": source_sha256,
                             "representation": "SMPL-X skinned proxy with captured-light vertex colors"}},
        "scene": 0, "scenes": [{"nodes": [0, 55]}],
        "nodes": [], "animations": [], "accessors": [], "bufferViews": [],
        "extensionsUsed": ["KHR_materials_unlit"],
        "materials": [{"name": "Captured light", "extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}}],
    }
    binary = bytearray()

    def add(values, kind, dtype="<f4", target=None, bounds=False):
        packed = np.asarray(values, dtype=dtype)
        if not np.isfinite(packed).all():
            raise ValueError("Invalid glTF attribute")
        binary.extend(bytes(-len(binary) % 4))
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": packed.nbytes}
        if target:
            view["target"] = target
        binary.extend(packed.tobytes())
        component = {"<f4": 5126, "<u2": 5123, "<u4": 5125}[dtype]
        accessor = {"bufferView": len(doc["bufferViews"]), "type": kind, "count": len(packed),
                    "componentType": component}
        if bounds:
            flat = packed.reshape(len(packed), -1)
            accessor.update(min=flat.min(axis=0).tolist(), max=flat.max(axis=0).tolist())
        doc["bufferViews"].append(view)
        doc["accessors"].append(accessor)
        return len(doc["accessors"]) - 1

    for j, name in enumerate(JOINT_NAMES):
        offset = joints[j] - joints[parents[j]] if j else joints[0]
        node = {"name": name, "translation": offset.tolist()}
        children = np.flatnonzero(parents[1:] == j) + 1
        if len(children):
            node["children"] = children.tolist()
        doc["nodes"].append(node)
    doc["nodes"].append({"name": "Body proxy", "mesh": 0, "skin": 0})
    inverse = np.tile(np.eye(4), (55, 1, 1))
    inverse[:, :3, 3] = -joints
    doc["skins"] = [{"joints": list(range(55)), "skeleton": 0,
                     "inverseBindMatrices": add(inverse.transpose(0, 2, 1), "MAT4")}]
    attributes = {"POSITION": add(vertices, "VEC3", target=34962, bounds=True),
                  "COLOR_0": add(_mesh_color(rest, vertices), "VEC3", target=34962),
                  "JOINTS_0": add(indices, "VEC4", "<u2", target=34962),
                  "WEIGHTS_0": add(weights, "VEC4", target=34962)}
    triangles = add(faces.ravel(), "SCALAR", "<u4", target=34963)
    doc["meshes"] = [{"primitives": [{"attributes": attributes, "indices": triangles, "material": 0}]}]
    for name, clip in clips.items():
        frames = clip["frames"]
        fps = float(clip["fps"])
        if not np.isfinite(fps) or fps <= 0 or len(frames) < 2:
            raise ValueError("Each animation needs a positive frame rate and at least two frames")
        times = add(np.arange(len(frames))/fps, "SCALAR", bounds=True)
        samples = _values([f["rotation"] for f in frames], (len(frames), 55, 3))
        translation = _values([f["translation"] for f in frames], (len(frames), 3))
        animation = {"name": name, "channels": [], "samplers": []}
        channels = [(0, "translation", add(translation + joints[0], "VEC3"))]
        for joint in np.flatnonzero(np.any(samples, axis=(0, 2))):
            keys = add(_quaternions(samples[:, joint]), "VEC4")
            channels.append((int(joint), "rotation", keys))
        for index, (joint, path, output) in enumerate(channels):
            animation["samplers"].append({"input": times, "output": output, "interpolation": "LINEAR"})
            animation["channels"].append({"sampler": index, "target": {"node": joint, "path": path}})
        doc["animations"].append(animation)
    if not clips:
        del doc["animations"]
    doc["buffers"] = [{"byteLength": len(binary)}]
    data = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    binary.extend(bytes(-len(binary) % 4))
    with Path(destination).open("xb") as output:
        output.write(struct.pack("<4sII", b"glTF", 2, 28 + len(data) + len(binary)))
        output.write(struct.pack("<I4s", len(data), b"JSON"))
        output.write(data)
        output.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        output.write(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--attribution", required=True, help="Capture credits and applicable reuse terms")
    parser.add_argument("--clips", type=Path, help="Optional replacement clip dictionary in Studio JSON format")
    args = parser.parse_args()
    with np.load(args.rest, allow_pickle=False) as archive:
        animations = (json.loads(args.clips.read_bytes()) if args.clips
                      else make_clips(archive["joints"], archive["parents"]))
        write_glb(archive, animations, args.destination,
                  source_sha256=hashlib.sha256(args.rest.read_bytes()).hexdigest(), attribution=args.attribution)
