# Directing body motion

Studio uses a 55-joint [SMPL-X](https://github.com/vchoutas/smplx) rest skeleton in metres. In the neutral rest space, +Y is up, +Z points forward and +X points toward the subject's left. Every frame supplies one local axis-angle vector in radians per joint and an additive root translation in metres relative to the rest pelvis. The simulation owns world movement, dynamics, collision detection and time. Studio deforms the character from the resulting pose.

## Control a performance

Run from the Studio repository. NumPy suffices for the body motion library. The four generated clips are `idle`, `wave`, `explain` and `kick`. Each begins and ends in the same relaxed stance and has a final duplicate pose key for looping. The clip clock is seconds. The pass supplies a 0.11 m ball radius, a 3D center at each frame, opacity for the reset, the right ankle's local toe marker and an impact frame. Its prerecorded trajectory demonstrates synchronization. For a simulated match, send the host's ball pose and contact constraints.

```python
import numpy as np
from performance.motion import blend, forward, make_clips, retarget, solve_contacts
from performance.runtime import Character, sample_clip

actor = Character.open("character")
pose = sample_clip(actor.clips["idle"], 0.5)
next_pose = sample_clip(actor.clips["explain"], 0.8)
world, orientation = forward(actor.joints, actor.parents, pose)
grip = np.array([-.065, 0, 0])
target = world[21] + orientation[21] @ grip + [.01, .025, .08]
constraints = {
    "leftFoot": {"position": world[7], "orientation": [0., 0., 0.]},
    "rightFoot": {"position": world[8], "orientation": [0., 0., 0.]},
    "rightHand": {"position": target, "offset": grip},
}
transition = blend(pose, next_pose, .25)
solved, gaps_m = solve_contacts(actor.joints, actor.parents, transition,
                               constraints, stabilize=True)
sample = actor.sample(pose=solved)
print(gaps_m)
```

`blend` takes the shortest rotational arc at each joint. Crossfade over time, with a smoothly varying fraction, then solve active contacts. Capture each planted socket's world position and orientation **once at touchdown**. Reuse them until release. Resetting targets from each predicted frame would preserve any accumulated drift. A hand target uses the wrist socket. Specify `offset` for an object-space attachment expressed relative to that wrist in rest coordinates. `orientation` is a world rotation vector. Optional `pole` is the desired world direction of knee or elbow bending. The two-bone solver projects unreachable goals to the reachable interval, preserves segment lengths and reports errors after applying limits. This follows the familiar target, hint and endpoint model in [Unity's two-bone IK](https://docs.unity3d.com/Packages/com.unity.animation.rigging@1.2/manual/constraints/TwoBoneIKConstraint.html).

The default limits bound the magnitude of each major local joint rotation. More detailed anatomical limits, ground reaction forces, self-collisions and object dynamics belong in the host. The optional balance correction estimates a projected center of mass from segment weights, moves the pelvis toward a 72 mm support capsule, and re-solves the limbs. During a swing set `plant=False` on the moving foot target. A nonzero residual tells the host to move the pelvis, adjust the target or release contact. The [motion source](../performance/motion.py) defines the joint names, coordinate order and conservative angle limits.

For tracked motion, transform observations into Studio axes and supply named XYZ positions to `retarget(joints, parents, measured, previous=last_frame)`. This aligns bone directions while preserving the receiving character's lengths. A single observed child leaves twist underdetermined. A previous pose carries that twist forward. Use the pelvis joint for `pelvis` and align hip midpoints separately when the detector reports only left and right hips. A physics host that already owns its rig can also supply 55 rest-to-world skinning transforms of shape 55 × 3 × 4 directly to `Character.sample(matrices=...)`.

## Blender and game-engine proxy

The GLB uses standard [glTF 2.0 skinning and animation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html). Supply the local rest archive, a fresh destination and the asset-specific attribution required by your capture and body model license. Export also needs SciPy for nearest-neighbor color transfer.

```sh
python -m performance.gltf character-source/rest.npz character.glb --attribution "Capture credit, adaptation and applicable license terms"
```

For alternate actions, pass `--clips motion.json`. The file is a dictionary keyed by action name. Each value contains `fps`, `duration` and `frames`. Each frame has `rotation` and `translation` in the conventions above. Import the GLB through the glTF 2.0 importer in Blender or a game engine, keep all bone nodes, and select one of the named body animations. The file uses one skinned triangle mesh, normalized top-four bone weights, 55 inverse bind matrices, time in seconds and XYZW rotation quaternions. Vertex colors interpolate eight nearby rest splats and use the unlit material extension to preserve captured shading. The GLB stores the source archive fingerprint and attribution in asset metadata. The detailed Gaussian surface, independent facial targets, props and contact solver remain in Studio. Treat the GLB as a body interchange proxy. Distribution of capture derivatives and SMPL-X assets requires the relevant permissions. The [Khronos validator](https://github.com/KhronosGroup/glTF-Validator) checks file conformance. Inspect shading, rig orientation and actions in each target importer.

## Reproduce the motion diagnostics

```sh
python -m unittest test_motion
python -m performance.motion character-source/rest.npz
python -m examples.check_aist_motion character-source/rest.npz keypoints2d.npy setting4.json --motion measured.json
```

The first benchmark measures planted ankle error and horizontal drift of the lowest tenth of high-opacity foot splats, selected in rest space with opacity above .6 and summed ankle and toe weight above .8. It follows those IDs through rest-space skinning. The controls add a 20 mm peak lateral root slip or translate the ball forward by 50 mm. The toe-marker contact is constructed. The nearest splat-center distance is a separate signed gap to the ball shell. A negative distance indicates penetration of that center. Neither measure integrates splat volume. The grip test requests an 84.4 mm displacement and measures the post-IK marker error while both ankles are pinned. The balance measure is a kinematic support diagnostic.

The second benchmark uses OpenCV and [AIST++ v1.0 camera metadata and 60 Hz keypoints](https://google.github.io/aistplusplus_dataset/download.html). Use the official annotation reader to extract the `keypoints2d` array as a numeric NumPy file of shape 9 × frames × 17 × 3 in ascending camera order. Each row contains x, y and confidence. Pass the corresponding official camera setting JSON. The optional output contains a replacement motion clip for local use under the dataset terms. It does not loop seamlessly.

For each take the script selects 120 consecutive frames starting at 10% of the recording, triangulates limb detections with confidence at least .30 from cameras c01–c08 and estimates a single size ratio from donor leg lengths. It holds c09 out of fitting and scores Euclidean reprojection error on its 12 shoulder-to-ankle detections when in frame and confidence is at least .50. A missed prediction and every error above 150 pixels cost 150 pixels. The fixed first pose and temporally reversed pose keep the same donor-derived pelvis motion. These are detector comparisons on previously studied recordings. The target person was reconstructed from a different dataset. Errors include body proportions, observed joint conventions and detector noise.

| AIST++ take and frames | Held joints | Triangulated | Retargeted | First pose | Reversed |
|---|---:|---:|---:|---:|---:|
| gJS_sBM_cAll_d01_mJS2_ch04, 57–176 | 1,439 | 5.86 | 14.87 | 22.65 | 15.75 |
| gJS_sBM_cAll_d02_mJS0_ch07, 72–191 | 1,361 | 4.28 | 18.64 | 23.93 | 30.44 |

All four error columns are mean pixels. The first take exposed an origin error between the COCO hip midpoint and the SMPL-X pelvis. The second was evaluated after correcting that origin. Both measurements used the SUMediPose S11 target rig. The gap between raw triangulation and retargeted motion measures the additional projection error after enforcing that person's proportions and transferring the observed movement.
