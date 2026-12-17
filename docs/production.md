# Import a character into a production

**Status** · Integration preview based on v0.2.1. The original four-view model, its lock and the public research commands remain intact. The [audit](production-audit.md) describes what changed and which components were reused. The [results](production-results.md) separate fidelity, transfer, speed and failure cases.

## Start with a saved character

A runtime character is a folder containing `character.json`, `character.bin` and `motion.json`. Use Python 3.10 or later with NumPy, or Node 22+ with no third-party runtime packages. No reconstruction model, GPU, SMPL-X installation or photograph is needed to play that folder. The repository contains code and synthetic tests. To run the examples below, [package an authorized character](#capture-and-package-a-new-character) as `runs/actor` or substitute the path to an existing bundle.

```sh
python examples/direct_performance.py runs/actor
node examples/direct_performance.cjs runs/actor
```

Both examples import once, sample a dialogue take and a football action, then scrub back to the first performance. Python checks all point centers, colors and covariance matrices for exact replay. The JavaScript example checks a point and feeds an external skin transform into the same character.

**To inspect visually**, open a delivered HTML file in a current desktop browser with WebGL2. Each file is self-contained. Pause, choose an action and drag the time slider. Choose Face for a close-up and drag the stage to orbit. The expression presets, individual dials, body clock and viewpoint are independent. Use **Load performance** with a [local facial control file](face.md) or a local voice WAV. Load both in one selection to play a measured or authored track against its audio. Press Done and then Play. A loaded track overrides its keyed controls. Other dials still work. Remove the track to restore full manual control. Single-actor stages can show a second instance. A stage built with `--partner` embeds two different characters.

### Python

```python
from performance.runtime import Character
actor = Character.open("runs/actor")
frame = actor.sample("explain", 1.30, face={"jawOpen": .42, "mouthInterior": .8,
                     "eyeLookInLeft": .3, "eyeLookOutRight": .3}, lod="balanced")
print(actor.meta["character_id"], frame["xyz"].shape, frame["point_ids"][:5])
```

The arrays are world-space centers, RGB, opacity and full 3 × 3 covariance matrices, together with joint positions and original IDs. The output order follows the level of detail. Use `point_ids` for joins. Keep the same character ID across takes. A new inference is a distinct realization even if the subject and filenames match.

### Browser

Include the classic scripts `performance/web/runtime.js`, `renderer.js` and optionally `track.js` on your page. Supply a canvas with pixel dimensions. Run the following in a module or async function on a secure origin such as localhost. For offline use, the stage command below embeds the binary and does not need a web server.

```js
const actor = await StudioCharacter.fromURL("./runs/actor");
const stage = new StudioRenderer(document.querySelector("canvas"));
const frame = actor.sample("wave", 1.2, {jawOpen:.2}, {lod:"balanced"});
stage.render([frame], {yaw:.4, pitch:.06, scale:290, target:[0,-.25,0]});
const marker = StudioCharacter.point(frame, 42);
```

JavaScript keeps expression-adjusted centers and colors in rest order and skins during projection. Use `StudioCharacter.point` to query one world position. Pass a list of frames to the same renderer for depth-sorted actors. Set `frame.offset` for display-only translation. For cross-actor physics use root motion or world transforms. The camera is orthographic, scale is pixels per metre and angles are radians. The compositor uses 65,536 camera-depth bins spanning roughly ±8 m around the target. Frame large scenes around the action. The ball in the viewer uses a separate illustrative overlay.

## Capture and package a new character

First confirm the subject's consent, the use terms of every photograph, the weight and body-model terms and permission to deliver the derived asset. Keep approved character archives in private storage. The project's MIT license covers its own code. It grants no commercial rights to the example captures, LHM++ weights, SMPL-X, FLAME, other models or performers.

1. Follow the [canonical guide](canonical.md) to fit four prepared synchronized views and verify the result, or use the experimental photo route below. Retain the original camera packet, input digests and `canonical.json`.
2. Supply a UTF-8 credit file containing `name`, `attribution`, `terms` and ideally `modifications`. See [SUMediPose](../examples/sumedipose-credit.json) and [CWI](../examples/cwi-credit.json) for the two examples. Replace these values for different captures.
3. Package and verify in the full Studio source checkout. This step needs NumPy and Pillow. Use the same ordered files as the fit and an unused output folder.

```bash
python studio_character.py pack runs/four --images "${photos[@]}" \
  --credit my-credit.json --output runs/actor
python studio_character.py verify runs/actor --expected-id "$APPROVED_CHARACTER_ID"
python studio_character.py stage runs/actor --output runs/rehearsal.studio.html
python studio_character.py stage runs/actor --partner runs/second --output runs/duet.studio.html
```

Save the ID returned at capture as `APPROVED_CHARACTER_ID`. The verifier also prints the binary and motion hashes. Pin the SHA-256 of the entire approved `character.json` separately when releasing a production build. Its ID identifies canonical identity, while the exact binary hash identifies a specific appearance and rig variant. A hash inside an untrusted manifest cannot authenticate itself. The runtime checks the two payload hashes. For a new scene, reuse the approved folder. Keep `rest.npz`, `canonical.npz` and original images in the authoring workspace.

### Ordinary photos and monocular video

Use the Linux CUDA environment from [the four-view guide](four-view-model.md). Add the pinned [Multi-HMR 896-L checkpoint](https://huggingface.co/naver/multiHMR_896_L/resolve/b315f5490ea0e174a0c79d4b80a227af9740b971/multiHMR_896_L.pt) and [mean pose](https://huggingface.co/3DAIGC/LHMPP-Prior/resolve/b683c8f68bede4f318b0bb539730b8e6711d30a0/human_model_files/smpl_mean_params.npz) to one directory, and obtain the [Mask R-CNN v2 checkpoint](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth) separately. The script validates all three hashes before loading and uses the pose network in the pinned upstream tree. Review their terms first.

```bash
python studio_capture.py turn.mp4 --stride 15 --limit 48 \
  --upstream ../LHM-plusplus --human-models ../studio-assets/human_model_files \
  --pose-assets ../studio-assets/pose --mask ../studio-assets/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth \
  --output runs/selected
python studio_canonical.py --unconstrained --images runs/selected/view-*.png \
  --anchor-pose runs/selected/anchor.json --upstream ../LHM-plusplus \
  --weights ../studio-assets/weights --human-models ../studio-assets/human_model_files \
  --priors ../studio-assets/priors --output runs/ordinary
python studio_character.py pack runs/ordinary --capture runs/selected \
  --credit my-credit.json --output runs/actor-from-video
```

Replace the video with a list of images as needed. Keep one person, one appearance and a short interval. Inspect the prepared crops and `capture.json` before fitting. Use `--rotate 90` for a sideways recording with the head at image right. Automatic orientation metadata is applied first. The selector rejects ambiguous people, clipped detections and uncertain poses. It ranks foreground sharpness, estimated body direction and confidence, with a penalty for fragmented or sparse masks. It rejects duplicate crops and by default excludes directions within 12° of a selected frame. This estimate can confuse a pose change with a new camera. The first selected frame supplies the pose. The 60° square-crop field of view is assumed. Gray areas include self-occlusion, garments blending into backgrounds, and motion between frames. The operator must still check identity consistency.

The report identifies original files by hash and frame number. Pixels retained inside the cutout come from input images. Mask, direction, joint pose, shape and unseen surfaces are estimates. White is the prepared background. Missing sectors remain marked. One to four measured views use a separate experimental model ID even at four. A separately labeled [mirror control](canonical.md) is available for evaluation. Production selection never invents a donor.

## Edit without reconstructing

* **Body motion** · Supply a local pose, retarget measured landmarks, or pass skin matrices from a physics engine. Replace named clips using the command below. The unchanged character binary is reused. An added clip becomes a new button on the stage. See [motion and contacts](motion.md).
* **Face** · Use the 53 named controls in the manifest, the [recorded-track and audio guide](face.md), or native SMPL-X expression coefficients. A private optional bridge can bake selected FLAME channels. The offline WAV preview uses level, and the Python driver also uses spectral cues. Supply aligned visemes or measured controls for articulation. Speech recognition and trained speech animation are outside this implementation.
* **Head and wardrobe** · Use [registered photographs](face.md#separate-high-resolution-head-and-body-observations) to generate replacement layers. Apply one or more `--layer` files when packing. This lets a production exchange colors and supported rest-point edits on the same topology. A new garment with different topology, independent cloth simulation and unobserved skin beneath clothing require a separate asset.
* **Lighting** · Exposure changes rendered RGB globally. Stored color includes capture lighting. Per-view gain correction reduces some color mismatch but cannot recover complete lighting, specularity or material reflectance.

```sh
python studio_character.py motion runs/actor --clips scene.json \
  --credit "Movement recording and approved reuse terms" --output runs/scene-two
```

A clip JSON maps an action name to `fps`, `duration` and an array of frames. Use a valid identifier as the name, uniformly spaced samples, and duration equal to (frame count − 1) / fps. Supply `rotation` as 55 × 3 axis-angle vectors in radians and `translation` as a three-vector in metres. Unwrap rotation vectors before interpolation. Repeat the first key at the end for a seamless loop. The stage cross-fades between actions over 320 ms. A host can drive nonlooping takes explicitly with `pose`.

Add a `face` dictionary to each frame for synchronized expression playback. The [replay guide](replay.md) covers clip timing, manual overrides, camera registration and source comparisons. The NumPy and JavaScript runtimes work independently of the optional CPU rasterizer.

### Engine contract

| Property | Runtime v1 convention |
|---|---|
| Axes | Right-handed metres, Y up, +Z anterior and +X toward the performer's left. Zero-rotation rest joints are stored in the manifest. |
| Transforms | Parent-relative rotation vectors, additive root displacement. For external matrices use world bone transform times inverse bind. Python takes 55 × 3 × 4, JavaScript a flat 660-value array in row-major order. Do not pass local pose and matrices together. |
| Layout | Aligned little-endian typed buffers, byte offsets and shapes in `arrays`. Unit RGB, opacity, symmetric covariance entries xx, xy, xz, yy, yz, zz. Controls add rest-space displacements and color changes before skinning. |
| Detail | 40k, 80k or 160k original IDs per actor. Nested subsets. Top 16 joint influences per point by default, selectable with `--influences 4`, `8`, `12` or `16`. Native replay retains all 55 weights. |
| Time | Explicit seconds with modular clip time. Sample at simulation timestamps. The viewer's wall clock is for inspection. |
| Physics | Studio provides kinematics, skinning, a balance approximation and contact residuals. The host owns forces, collision resolution, ball dynamics, field coordinates, character interaction and the authoritative clock. |
| Interchange | The [skinned GLB](motion.md#blender-and-game-engine-proxy) carries skeleton, colored proxy geometry and body takes. Keep the Studio package for Gaussian appearance and facial performance. |

Before integrating into an external engine, import a known actor into a test scene, compare an ankle, wrist and head against the Python example at fixed timestamps, and validate the world-axis conversion. A complete acceptance run still requires the target application's renderer, contact engine, production rights and a separately reviewed identity.
