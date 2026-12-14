# Render the four-view fit in a real camera

The [four-view model](four-view-model.md) returns a posed field in the anchor camera's coordinates. To render it in a different physical camera, you also need the rig calibration and body joints at the same instant. The command below registers the field from the fitting cameras and writes a white-background RGB image and an 8-bit alpha mask for each held camera. Its inputs contain no held photographs.

```sh
python studio_cameras.py --capture cameras.json --sources four --field output/field.npz --out physical-views
```

Use a new output directory for each run. Open the camera's `-rgb.png` and `-alpha.png` files at the original sensor resolution. The accompanying `placement.json` records the donor split, transforms, fit residuals, valid lens area, and SHA-256 identities of the input packet, field, and renders. Match the field hash against the inference receipt before attributing results to a model version. Camera IDs in the packet must describe the same capture and anchor that produced the field.

CPU placement needs NumPy and SciPy. Rendering additionally needs OpenCV, Pillow, CUDA-enabled PyTorch and the gsplat installation used by the field runner. Omitting `--field` writes the placement receipt using CPU alone. Calibrated camera rendering runs from the frozen field without loading the checkpoint again.

## Prepare the capture

Start with the calibration and a synchronized pose for every donor. Keep additional cameras for evaluation and supply only their calibration. Give one person a consistent left and right side across the cameras, particularly in rear views.

1. Export the posed SMPL-X joint centers from the anchor pose estimator in its camera coordinate system. Save the full joint array as `joints.json` with shape `[J, 3]`. Joint 0 must include its camera-space depth. A root-relative skeleton needs the anchor camera translation restored. The showcase used Multi-HMR for these joints and the same articulation for the field.
2. Write `rig.json` with the camera split, physical calibration, and COCO-17 joint detections from each donor. The table below defines the fields. The showcase used DWPose on undistorted donor views.
3. Convert the joints into the shared body-joint order, then run the renderer.

```sh
python examples/prepare_camera_packet.py --rig rig.json --joints joints.json --out cameras.json
python studio_cameras.py --capture cameras.json --sources four --field output/field.npz --out physical-views
```

| Field in `rig.json` | Value |
| --- | --- |
| `donors` | One or four distinct camera IDs. Put the anchor first, using the same order as the input views. |
| `held` | A list of distinct evaluation cameras, disjoint from the donors. |
| `cameras[id].R`, `.t` | A 3 × 3 rotation and three-element translation with `X_camera = R @ X_world + t`. OpenCV axes point right, down and forward. All translations share rig units. |
| `cameras[held_id].K`, `.sensor_wh`, `.D` | A zero-skew 3 × 3 intrinsic matrix, original `[width, height]`, and Brown–Conrady coefficients `[k1,k2,p1,p2,k3]`. Use five zeros for rectified images. Calibration, resolution and orientation must describe the same pixels. |
| `detections[donor_id].K` | Pinhole intrinsics at the resolution of the 2D keypoints. |
| `detections[donor_id].keypoints` | Seventeen COCO rows of `[x, y, confidence]` in undistorted pixels. Use finite placeholders and zero confidence for missing joints. |
| `capture_center` | Optional world XYZ near the pelvis. The four-donor solver can triangulate it from visible hips. Single-camera placement requires an explicit depth prior. |

Coordinates use integer pixel centers. The showcase donor joint solver worked on a reduced detection grid. To resize by a factor `s`, scale the focal lengths by `s` and transform pixel positions and principal points with `p′ = (p + 0.5)s − 0.5`. The robust fit thresholds are in detection-grid pixels, so the grid size affects how strongly the solver discounts uncertain observations.

The adapter selects the left/right shoulder, elbow, wrist, hip, knee and ankle in that order. If you already have the twelve correspondences, you can directly write a `local-3d-studio/cameras-v1` packet with `donors`, `held` and `cameras` as above, `anchor_body_joints` (12 × 3), `anchor_root_depth`, and `observations[id]` containing `K`, `xy` (12 × 2) and `confidence` (12). `capture_center` has the same meaning in both formats. The [executable example and tests](../test_studio_cameras.py) construct a complete synthetic rig and verify its known placement.

## Compare placement choices

At fixed articulation and field, the solver fits one positive scale and three translation components against donor 2D joints. The anchor orientation stays fixed. To isolate the effect of calibration coverage, run the same field and rig with `--sources one` and `--sources four` in separate output directories. Give both the same explicit `capture_center` and disclose how you obtained it. A center triangulated from four donors supplies multiview information to both conditions. For a strictly monocular condition, use an independently measured scene center or another documented single-view depth prior.

## Replay checks

The standalone renderer reproduced every RGB and alpha pixel of the original frozen SUMediPose and CWIPC-SXR fields on all four published held cameras. A fresh four-view SUMediPose fit produced the following agreement with the earlier render using the same cameras. A separate [measurement record](four-view-demo/measurements.md) compares against the photographs.

| Held camera | Fresh vs. archived silhouette IoU | Mean absolute RGB difference over the silhouette union, 0–255 |
| --- | ---: | ---: |
| C2, front | 0.99849 | 0.47 |
| C3, side | 0.99887 | 0.62 |

Silhouettes use alpha ≥ 128/255. CUDA libraries, hardware and native inference can affect numerical repeatability.
