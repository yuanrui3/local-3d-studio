# Digital human pipeline audit

The starting point is Studio [v0.2.1](https://github.com/yuanrui3/local-3d-studio/tree/c23dec889e06964902679a498ef61efb83103e65). The research track retains its original inference script, model lock, single-photo baseline and held-camera tests. The production track adds a reusable character after the same reconstruction step.

## What already works

| Component | Evidence | Integration decision |
|---|---|---|
| Field inference | The original public export in 0769b33 writes the five arrays of an already posed field. The tagged model checks the checkpoint and four ordered files. | Capture the intermediate learned state from that inference, before articulation. Reuse the existing checks. |
| Deformation | The pinned [LHM++ renderer](https://github.com/aigc3d/LHM-plusplus/blob/906b5d9fb967ab42efb92f6fa55bf22cac86b653/core/models/rendering/gsplat_renderer.py) calls a voxel skinning model. The lab has a frozen-state renderer, pose batches and canonical anchor diagnostics. | Keep native replay for fidelity. Bake a zero-pose field and skeleton for lightweight playback. Measure the difference between them. |
| Simulation integration | The host engine controls time, contacts and joint motion. | Preserve the source fingerprint across conversion and verify the deployed asset against the conversion record. |
| Repeated reconstruction | The [replay tests](production-results.md) measure point drift across separate reconstructions and facial motion after rendering. | Address a point by character fingerprint and ID. Measure visible mouth opening and eye motion as well as timing. |

## Reuse decisions

- The [SMPL-X implementation](https://github.com/vchoutas/smplx) supplies the pose hierarchy. [FLAME](https://flame.is.tue.mpg.de/) supplies the face model already used in production of the field. [Google GNM Head](https://github.com/google/GNM/tree/main/gnm/shape) provides a distinct basis, skinning and topology. Adopting it would require fitting identity and transferring deformations through measured correspondence. Direct coefficient substitution is invalid.
- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) can estimate tracking landmarks and expression coefficients. Use a named subset of ARKit-style controls and explicitly document the supported channels. [Audio2Face-3D](https://github.com/NVIDIA/Audio2Face-3D-SDK) is a candidate for a separate GPU speech producer. An inexpensive audio envelope alone has no phoneme labels.
- [Multi-HMR](https://github.com/naver/multi-hmr) provides the anchor pose. Existing segmentation and keypoint models can screen candidate views. Temporal proximity, viewpoint, and pose each affect whether a frame is useful.
- [glTF skins and animations](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc) can carry skeletons and sampled transforms. [KHR_gaussian_splatting](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting) defines Gaussian attributes. Check support in the intended engine before assuming a skinned splat or a facial control will survive import. A generic point primitive can diagnose rig motion independently of renderer support.

## Evidence limits

The research rigs test camera agreement. Both public demonstrations share a four-donor pelvis estimate when comparing one and four sets of joint residuals. The production demonstration tests re-posing, expression, contact and asset reuse. Preserve their separate scoring records. Source-photo licenses, model terms and permissions for commercial use must be evaluated for each asset.
