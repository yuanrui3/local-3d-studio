# Directing a face and refining an existing character

Build the face on the character's saved rest field. The portable rig supplies 53 sparse targets. They include subject-left and subject-right blink, squint, gaze, brows, cheek motion, lip corners and lip tension, plus jaw motion, pucker, funnel, cheek puff, mouth-interior shading and overall tension. Each target moves named samples in metres and can adjust their RGB. The renderer adds these offsets before body skinning. Sampling an empty control map restores the approved rest appearance.

## Perform a line

```python
from performance.runtime import Character
from performance.speech import audio_track, sample_track

actor = Character.open("actor")
line = audio_track("line.wav")  # uncompressed 16-bit PCM, at least 8 kHz
face = sample_track(line, 0.75)
face.update(browInnerUp=.38, eyeLookOutLeft=.45, eyeLookInRight=.45,
            mouthSmileLeft=.32, mouthSmileRight=.55)
frame = actor.sample("idle", .75, face=face)
```

The offline preview estimates opening and rounding from level and spectral energy every 1/30 second. It does not recognize phonemes. Pass a list of timed overrides as `visemes=[{"time": 0.3, "face": {"jawOpen": 0, "mouthPressLeft": 1, "mouthPressRight": 1}}, ...]` to impose known closures. Include neutral keys around the phrase. Use the same format to import recorded face curves. Controls interpolate between keys and hold the endpoint values outside that interval.

Use `measured_controls(scores, actor.meta["controls"], neutral=offsets, gain=gains)` from `performance.face` with an ARKit dictionary or a single MediaPipe blendshape result. Supply actor-specific neutral offsets and gains for expressive motion. Values outside the unit interval are clipped. Unsupported channels such as tongue extension are ignored. Keep cameras unmirrored or swap left and right on import. The eyeball controls rotate the visible iris samples to first order. The eyelids compress around the resting eye band. The mouth uses a mandibular hinge and a separately shaded cavity. These are surface controls. Detailed oral anatomy, teeth and tongue require additional assets.

For frontal speech, `capture_frame(result, (width, height), actor.meta["controls"], calibration=sweep)` takes a MediaPipe face-landmarker result. It measures the lip opening perpendicular to the outer eye line and inverts the character's measured jaw-response curve. The curve is a list of pairs of jaw weight and measured opening, including weights zero and one. This calibration applies to a jaw-only sweep. Strong smiles, facial occlusions or camera changes can alter the visible response.

## Measure amplitude on the rendered image

Install NumPy, Numba, OpenCV and MediaPipe in the evaluation environment. Supply a Face Landmarker task file and a single authorized performer. Generate a response sweep on the destination character, transfer each source aperture, rasterize the resulting splats, and run the detector again on those renders. The end frame is exclusive.

```sh
python -m performance.face_eval --rest source/rest.npz --detector face_landmarker.task \
  --video performance.mp4 --start 0 --stop 30 --roi 100 20 700 620 --out report.json
```

Alternatively use `--measured controls.json` in place of the video options. Supply an array of records such as `{"gap": 0.08, "jawOpen": 0.22}`. Each gap is the projected distance between landmarks 13 and 14 divided by the distance between outer eye corners 33 and 263. Use `aperture(xy)` on image pixel coordinates. The evaluator reports gap MAE, RMSE and recovered peak-to-peak range relative to the driving range. It compares calibrated, raw tracker, quarter-strength and neutral responses. A single missed detection stops the check. The detector sees 416×416 frontal renders at a fixed magnification.

The experiment checks the response to a measured signal. The same tracker measures both sides, so correlated errors are possible. Inspect the RGB crops and judge gaze, mouth corners, teeth and expression separately. The measured clips are independent of the character's jaw sweep. They are driving inputs, and their scores cannot establish performance prediction on unseen dialogue.

## Separate high-resolution head and body observations

Keep a single realized character and fit the camera, body articulation and expression separately for each new frame. Supply the corresponding posed Gaussian centers in original point order, corrected RGB and a person matte that excludes foreground occluders. Preserve the high-resolution head crop and update its pinhole matrix after cropping or resampling. The API accepts the head and body at independent resolutions and camera poses.

```python
import json
from pathlib import Path
import numpy as np
from performance.identity import project_photo, refine, apply_layer

source = Path("source")
rest = dict(np.load(source / "rest.npz", allow_pickle=False))
character_id = json.loads((source / "canonical.json").read_bytes())["character_id"]
approved = rest
for region, inputs in (("head", head_views), ("body", body_views)):
    observations = [
        project_photo(rest, v["posed_xyz"], v["rgb"], v["K"], v["world_to_camera"],
                      mask=v["matte"], depth=v.get("depth"), region=region, view_id=v["id"])
        for v in inputs
    ]
    layer = refine(rest, observations, character_id=character_id, min_views=2)
    np.savez(region + "-candidate.npz", **layer)
    approved = apply_layer(approved, layer)
```

Each input dictionary contains an H×W×3 uint8 image, a Boolean matte at the same resolution, a 3×3 intrinsic matrix, a 4×4 OpenCV world-to-camera transform, an N×3 posed field in metres and a unique view ID. If using a runtime LOD, return to the complete point set and undo render sorting with `xyz[frame["point_ids"]] = frame["xyz"]`. Optional registered depth is camera-axis Z in metres. The center-depth test is approximate for broad splats. A trusted surface-depth map and explicit masks are preferable at self-occlusions.

Colors are corrected using robust view-wide channel gains, then each supported site selects a captured sample near the median, with a bounded correction. This preserves unobserved areas and retains captured lighting. The gains cannot uniquely recover intrinsic complexion under arbitrary illumination. To keep approved distinguishing details fixed, supply an N-element Boolean `protect` mask to `refine`. Use a separate garment mask via `selected` and a custom region name. A wardrobe layer can recolor existing geometry. A different garment silhouette requires its own geometry and skin binding.

Optional `neutral_xyz` on an observation must contain canonical correspondence positions in the same order as its visible `point_ids`. Only use independent measurements after inverse skinning and expression removal. At least two consistent observations are required. The default displacement limit is 4 mm. This layer supports local proportion corrections on the portable rig. A global identity refit or a joint relocation requires a new rig. RGB-only layers can also be applied during native replay. Compare layered and base fields on unused photographs before approval. The field digest rejects a fresh inference with a different point realization, even at the same point count.

## Existing approaches

* [SMPL-X and FLAME](https://github.com/vchoutas/smplx) supply the native jaw, eyeball and expression model. The character retains its fitted body shape. The portable facial targets use its eye pivots and the 51 static fitted landmarks when available.
* [Google GNM Head](https://github.com/google/GNM) offers a separate head identity and expression basis. Replacing a fitted head requires a correspondence map, a neck seam and calibration of the new expression basis. This release uses the existing SMPL-X space. No numerical GNM comparison was run.
* [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) supplies camera measurements and category scores. [ARKit](https://developer.apple.com/documentation/arkit/arfaceanchor/blendshapelocation) provides a compatible naming convention for the shared channels.
* [Audio2Face-3D SDK](https://github.com/NVIDIA/Audio2Face-3D-SDK) is a separate trained speech-animation option. Convert its exported blendshape tracks to named controls when available. The local WAV preview keeps playback independent of a neural inference runtime.

## Make a track for the offline stage

Use an authorized constant-frame-rate video with a single face visible inside the crop. Supply the same [MediaPipe task file](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) as the amplitude evaluation. Frame numbers are zero-based, and the stop frame is exclusive. A missing or ambiguous face stops the export. Keep control files private with their source rights.

```sh
python -m performance.drive runs/actor --video speaker.mp4 --start 0 --stop 60 \
  --roi 100 20 700 620 --detector face_landmarker.task --out runs/line.json
python -m performance.drive runs/actor --wav speech.wav --out runs/audio-preview.json
```

Use `--calibration report.json --canonical runs/four/canonical.json` with the video command to select a jaw response from the same character. The report must contain `avatar_calibration` and the matching rest digest. Use `--visemes aligned.json` with the WAV command to add authored lip keys. In the viewer, load the resulting JSON with the matching WAV for synchronized playback. The audio clock controls the track. Use a cut of the audio that starts at the first selected video frame. JSON alone loops on its last timestamp. See [native FLAME transfer](expression.md) for a separate, private, coefficient-based path.

## Build a registered color layer

The authoring command below reads a JSON file of observations. For the original synchronized camera packet, reuse the verified placement and RGBA donor cutouts from [the held-camera procedure](canonical.md#reproduce-the-held-camera-comparison). The command reads only donors. A separate, unchanged copy of the full-resolution photograph should supply any high-resolution head crop.

```bash
python studio_refine.py runs/four --views assets.json --placement runs/four-views/placement.json \
  --region head --credit "Source, rights and modifications" --output runs/head.npz
python studio_character.py pack runs/four --credit my-credit.json --layer runs/head.npz --output runs/head-review
```

For additional images, omit `--placement`. Supply the original `character_id` and an `observations` array with at least two independent measurements. Each row holds a distinct `id`, a `cutout` path to an undistorted RGBA PNG, the corresponding 3 × 3 pinhole matrix `K` in pixels and the 4 × 4 transform `w2c` into OpenCV camera coordinates. Paths resolve relative to the JSON. The alpha matte must remove occluders. Optionally add `depth` as a NumPy camera-Z map in metres, and `held` as a list of disallowed IDs at the top level.

By default the photo refers to the original anchor pose. For each different pose or expression, create the matching native replay first, then provide the row's `sequence` directory and zero-based `frame` number. The tool checks character ID and frame hash. It cannot determine registration correctness from metadata alone. Use the original anchor space for camera extrinsics or refit them to the new posed centers.

Repeat with `--region body` for independent body color. For an existing garment use `--region garment --selected garment.npy` with a Boolean vector indexed by original point ID. `--protect protected.npy` blocks writes to eyes, distinctive markings or any other marked points. Keep layer sources and masks with the authoring record. Apply multiple approved layers with repeated `--layer` arguments. Later RGB edits win on overlap, and portable rest-space shifts add. Reverting is a fresh pack of the same saved identity without that layer. Observe the held camera before approving a change. Gain correction can leave shadows or introduce mottling. The CLI estimates appearance only. The Python API accepts independent, expression-neutral 3D correspondences for bounded shape edits.

The measured layer experiment uses two-view support, at most 0.08 per channel of each point's existing color, a whole-person depth test and per-view channel gains. The optional `--max-change` and `--support` parameters change those limits. See [the layer evaluation script](../examples/evaluate_color_layers.py) for separate geometry, color and high-frequency checks.
