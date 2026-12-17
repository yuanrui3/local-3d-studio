# Capture one identity and animate it repeatedly

Use this path when you need to change pose after approving a reconstruction. A standalone `field.npz` has already been deformed. It lacks the learned query positions, offsets and body-shape estimate needed to recover the original identity exactly. For an older field, keep it as a reference and approve one new canonical export before authoring point edits.

## Make and verify the character

Follow [the four-view installation and input guide](four-view-model.md) for the pinned LHM++ checkout, PixelShuffle weights, body files and priors. Prepare four distinct synchronized 504 × 840 RGB PNG cutouts on white. Supply one [anchor SMPL-X pose](four-view-model.md#supply-the-anchor-pose) from the first camera. Save the following Bash arrays in the same shell for subsequent commands. All output directories must be new.

```bash
rig=(--upstream ../LHM-plusplus --human-models ../studio-assets/human_model_files
     --priors ../studio-assets/priors)
fit=("${rig[@]}" --weights ../studio-assets/weights --anchor-pose inputs/anchor.json)
photos=(inputs/anchor.png inputs/side.png inputs/rear.png inputs/oblique.png)

python studio_canonical.py "${fit[@]}" --images "${photos[@]}" --output runs/four
python studio_native.py verify runs/four --anchor-pose inputs/anchor.json --images "${photos[@]}"
python studio.py verify runs/four
```

Add `--current` to the export to check the published field builder online. The default uses the checked-out lock for reproducible offline work. The exporter runs the validated field builder in its own process. It intercepts the native animation call for the anchor and evaluates the same learned attributes once more at zero pose. The image encoder and decoder run once. The original four-view command, benchmark code and model lock remain unchanged.

**Save the returned character ID outside the character directory.** Pass `--character-id SHA256` to the native verifier and animator on subsequent imports. Checksums catch accidental changes. They do not sign the files or establish a person's identity or permission to use their likeness. Only load assets from trusted sources. Keep the full export private under the applicable [weight, SMPL-X, FLAME and prior terms](four-view-model.md#install-the-model-runtime). In particular `rest.npz` contains body-model geometry and skinning data. The project code license grants no rights to redistribute those files or use the models commercially.

### What survives capture

| File | Contract |
|---|---|
| `canonical.npz` | Native float32 `neutral_coords` and `offset_xyz` at 160,000 queries, `rotation`, `scaling`, `opacity`, `shs`, the image-predicted `betas` of shape 1 × 10 and `transform_mat_neutral_pose` of shape 55 × 4 × 4. The SHA-256 of this archive is the character ID. |
| `anchor.json`, `field.npz`, `manifest.json` | Exact submitted pose bytes, the five posed Gaussian arrays and their run receipt. The receipt also identifies each ordered photo, checkpoint, revision and builder. |
| `rest.npz` | Five arrays deformed to zero rotation, translation and expression. Includes `point_ids`, native dense `weights` of shape 160000 × 55, `joints`, `parents`, mesh vertices, faces and weights, query indices, part masks and static facial landmarks. |
| `canonical.json` | Schema, character ID, file sizes and fingerprints, model ID, exporter and asset hashes, conventions and input counts. |

Use `numpy.load(path, allow_pickle=False)`. The persistent key is the pair `(character_id, point_id)`. Each ID addresses the same Gaussian across poses within that export. Independent reconstructions may produce different shapes and correspondences, even with the same random seed. Never silently transfer edits between them.

The zero-pose field uses right-handed metres, Y up, +Z anterior and +X toward the subject's left. Quaternions are scalar-first. `shs[:,0,:]` contains RGB under capture lighting. The native query coordinates live in a different internal canonical pose. Native playback preserves the upstream skinning algorithm, including its skinning volume and mesh overrides for face and hands. Portable playback starts from the zero-pose bake and retains 16 joint influences per point by default, with 4, 8 and 12 also available. It approximates the native deformation. See [body motion](motion.md), [face controls](face.md) and [optional FLAME responses](expression.md).

## Replay and measure

Use the original Linux or WSL2 environment with CUDA and the pinned upstream source and body assets. Replay takes no image inputs or reconstruction checkpoint. Provide an ordered list of poses with the same batch/frame dimensions as the anchor. Rotations are local axis-angle vectors in radians. Motion can change gaze, jaw, the 100 FLAME expression coefficients, joint rotations and root transform. Any supplied shape coefficients are ignored to preserve the fitted body.

```bash
python examples/check_native_replay.py prepare runs/controls
python studio_native.py animate runs/four "${rig[@]}" --output runs/sequence \
  --poses runs/four/anchor.json runs/controls/rest.json runs/controls/wave.json \
          runs/controls/kick.json runs/controls/rest.json runs/four/anchor.json
python examples/check_native_replay.py score runs/four runs/sequence runs/controls
```

The sequence contains six numbered posed fields and a `sequence.json` record. To compare against a fresh fit, run the following additional commands. Repeat `--repeat-fit` for archived compatible runs. The scorer rejects different source hashes or poses.

```bash
python studio.py fit "${fit[@]}" --images "${photos[@]}" --output runs/repeat
python examples/check_native_replay.py score runs/four runs/sequence runs/controls \
  --repeat-fit runs/repeat
```

On SUMediPose S11, both the original pose and the zero pose returned exactly to all five saved arrays after a wave with jaw, expression and eye motion and a separate kick. The actions displaced point centers by up to 298 and 907 mm respectively. Colors, opacity and scale stayed identical. Three independently reconstructed fields with the same source and pose had 13,103, 13,506 and 13,588 **index-matched posed centers** more than 1 mm from the new export. This measures the risk of copying indices between fits. It gives no physical surface accuracy or anatomical correspondence guarantee.

On one RTX A5000 the median over the five warm poses was 34.2 ms with peak PyTorch allocation of 1.99 GB. This includes deformation and copying arrays to the CPU. It excludes model initialization, serialization and rasterization. Treat it as a short smoke test.

### Approved edits

To apply an approved color correction on every pose, add `--layer edits.npz` to `animate`. Later layers win on overlap. Each archive must have a scalar string `character_id`, unique integer `point_ids` and `rgb` of shape M × 3 containing absolute floating-point values in [0, 1]. Native replay rejects nonzero `delta_xyz` in portable rest space. Keep those changes in the [portable face and identity workflow](face.md). The package source remains untouched.

```python
from pathlib import Path
from studio_native import NativeCharacter, apply_appearance, make_deformer, verify_source

record, state = verify_source(Path("runs/four"))
apply_appearance(state, record["character_id"], Path("edits.npz").read_bytes())
renderer = make_deformer(*(Path(p).resolve() for p in (
    "../LHM-plusplus", "../studio-assets/human_model_files", "../studio-assets/priors")))
actor = NativeCharacter(renderer, state)
wave = actor.pose(Path("runs/controls/wave.json").read_bytes())
kick = actor.pose(Path("runs/controls/kick.json").read_bytes())
```

To create a separate offline package, supply a credit file describing the actual source and rights. The [SUMediPose](../examples/sumedipose-credit.json) and [CWIPC-SXR](../examples/cwi-credit.json) examples identify the licensed captures used in these checks.

```bash
python studio_character.py pack runs/four --credit inputs/credit.json \
  --images "${photos[@]}" --output runs/actor
python studio_character.py verify runs/actor
python studio_character.py stage runs/actor --output runs/stage.html
```

## Experimental inputs and a synthetic control

Use `--unconstrained` for one to four measured inputs from ordinary capture. This mode checks for duplicate pixels, uses the actual number of reference images in the upstream validity mask and issues its own model ID even with four inputs. An anchor pose is still required. The operator must supply genuine measurements and ensure subject and outfit consistency. The file checker cannot determine whether an image was generated. Large occlusions and pose changes can leave parts of the body inferred from priors.

```bash
python studio_canonical.py "${fit[@]}" --unconstrained --images inputs/anchor.png --output runs/one
python studio_canonical.py "${fit[@]}" --unconstrained --synthetic-mirror \
  --images inputs/anchor.png --output runs/mirror
python studio_native.py verify runs/one --images inputs/anchor.png --anchor-pose inputs/anchor.json
python studio_native.py verify runs/mirror --images inputs/anchor.png --anchor-pose inputs/anchor.json
```

The separate mirror control appends a horizontal reflection of the only measured RGB raster. Its receipt records the measured PNG hash, the reflection operation and the SHA-256 of the resulting row-major 840 × 504 × 3 byte array. The native verifier regenerates this array when given the original file. The standard four-view verifier rejects experimental records. A reflection supplies no new observation of an occluded surface. It can also reverse asymmetries.

## Reproduce the held-camera comparison

The two examples use [SUMediPose S11/A1/D1 at aligned index 120 and CWIPC-SXR flight attendant at 494.6 ms](four-view-demo/README.md#capture-and-model-credits). Both have source-photo terms of CC BY-NC-SA 4.0. Obtain the captures and body-model assets separately. Use C1, C4, C5, C6 in order and hold out C2, C3 on SUMediPose. Use sub_1 through sub_4 and hold out master, sub_5 on CWI. Prepare `cameras.json` from [donor detections and calibration](calibrated-cameras.md), including an explicit donor-derived `capture_center`. Only the held calibration enters projection. Keep held RGB and masks outside reconstruction and placement.

The following example assumes a CWI directory with the measured photographs, preprocessed donor images and pose used above. For SUMediPose, substitute the corresponding filenames, omit `--central` and use the SUMediPose attribution. Obtain the pinned [Torchvision Mask R-CNN v2 COCO V1 weights](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth). The evaluation masks were produced on CPU with Torch 2.5.1 and torchvision 0.20.1 in a separate environment. The [selection and resize protocol](four-view-demo/measurements.md#how-the-masks-were-made) matches the original showcase.

```bash
python examples/held_masks.py --weights ../studio-assets/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth \
  --central --out masks master.png sub_5.png
```

Write `assets.json` with one donor entry per fitting camera and one held entry per test camera. Resolve paths relative to this JSON. Each donor cutout is a full rectified RGBA sensor view with a person alpha mask, before the white crop. Supply the camera matrix in that raster's pixel coordinates. For resized views use the pixel-center conversion from the camera guide. This Python example builds the manifest from a dictionary of those matrices.

```python
import json
from pathlib import Path

K = json.loads(Path("rectified-intrinsics.json").read_text())
donors = {c: {"cutout": f"inputs/{c}-cutout.png", "K": K[c]}
          for c in ("sub_1", "sub_2", "sub_3", "sub_4")}
held = {c: {"photo": f"{c}.png", "mask": f"masks/{c}-ref.png"}
        for c in ("master", "sub_5")}
Path("assets.json").write_text(json.dumps({"donors": donors, "held": held}, indent=2))
```

Render from the GPU inference environment. Use the same four-camera placement and first-camera pose for every field, including the one-input experiment. This tests appearance and predicted shape under shared placement. The single-photo result still benefits from the calibrated multi-camera setup.

```bash
for name in repeat four one mirror
do
  python studio_cameras.py --capture cameras.json --sources four \
    --field "runs/$name/field.npz" --out "runs/$name-views"
done
score=(--capture cameras.json --assets assets.json --mask-source "Mask R-CNN v2 COCO V1" \
       --credit "Photos by Reimat et al., CWI / CC BY-NC-SA 4.0 / Crops and renders by Local 3D Studio")
python examples/evaluate_character_views.py "${score[@]}" --title "CWI held cameras" \
  --archive runs/repeat-views --current runs/four-views --out runs/replay-check
python examples/evaluate_character_views.py "${score[@]}" --title "CWI fixed four-camera placement" \
  --mirror-study runs/one runs/one-views runs/mirror runs/mirror-views runs/four runs/four-views \
  --out runs/mirror-check
```

Each command writes `comparison.jpg` and `scores.json`. Use `--font path/to/font.ttf` for larger labels. The first comparison can take the original archived renders in place of `runs/repeat-views`. The mirror check verifies that the first image, anchor, camera transforms and placement donor IDs match, then checks the field and render hashes.

The 2D baseline selects the measured donor whose camera center has the smallest angular separation around the shared pelvis. It recenters and resizes that cutout according to the two calibrated focal lengths and pelvis depths, then maps into the held sensor's distortion. It has no access to a held image crop. All methods share the same display crop per camera. Scores use the original resolution.

| Held camera | Nearest 2D RGB MAE | Archived RGB MAE | New RGB MAE | New luma bias | Nearest / new IoU |
|---|---:|---:|---:|---:|---:|
| SUMediPose C2 | 30.05 | 16.06 | 16.05 | +1.63 | .5701 / .7827 |
| SUMediPose C3 | 32.05 | 18.47 | 18.46 | +4.36 | .5889 / .7592 |
| CWI master | 21.22 | 14.12 | 14.11 | −7.61 | .7491 / .8105 |
| CWI sub_5 | 15.83 | 14.98 | 15.01 | −5.09 | .7759 / .7403 |

RGB MAE is the mean absolute channel difference on the intersection of the photo mask and all compared silhouettes, in 8-bit sRGB. The masks use saved alpha ≥ 128. A second error in the JSON scores the full union with white outside each mask. On CWI sub_5 the nearer donor wins on union error, 56.75 versus 66.36, and on silhouette. The new export closely tracks the prior fit but retains its visible pose and lighting errors. Signed luma bias averages the render minus the photo with coefficients 0.2126, 0.7152 and 0.0722. The report also includes centered luma MAE and the displacement of the foreground centroid. Brightness residuals can reflect material, pose and visibility errors. They cannot isolate physical lighting or measure face fidelity.

| CWI camera | 1 real RGB MAE | 1 real + mirror RGB MAE | 4 real RGB MAE | IoU in the same order |
|---|---:|---:|---:|---:|
| master | 14.64 | 14.82 | 14.21 | .8159 / .8198 / .8105 |
| sub_5 | 14.69 | 14.39 | 15.32 | .7527 / .7528 / .7403 |

Each table uses its own common foreground. Compare columns within a row. The reflection gave mixed results on one instant and two cameras. These checks support keeping synthetic inputs separate. They do not establish the effectiveness of learned view completion or a general benefit from more images.
