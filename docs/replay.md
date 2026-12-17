# Replay a recorded performance

Use this workflow to inspect the same animated character through multiple cameras. You need an authorized [Studio character bundle](production.md#capture-and-package-a-new-character) and a motion clip in its coordinate system. If you only have a posed `field.npz`, [capture a new canonical version](canonical.md) before animation. Keep the old fit and its fingerprint.

## Start with the offline stage

From the repository root, choose one of the built-in clips to check installation.

```sh
python studio_character.py verify runs/actor
python studio_character.py stage runs/actor --action wave --output runs/wave.studio.html
```

Open the HTML file in a desktop browser. Pause, drag the time slider and orbit the character. Select **Face** and **160k · Full** for a close-up. The HTML embeds the complete character, including any recorded motion. Keep it private.

## Drive body and face together

Use your motion solver's local joint rotations and root displacements. Supply an optional dictionary of facial control strengths at each exposure. This example expects one set of controls per body frame. Register the pose to the character and resample the inputs to a common clock before exporting.

```python
import json
from pathlib import Path

def write_take(rotation, translation, controls, fps, destination):
    # NumPy arrays in Studio joint order, local rotation vectors in radians and metres.
    n = len(rotation)
    if (not n or rotation.shape != (n, 55, 3) or translation.shape != (n, 3)
            or len(controls) != n or not 0 < fps <= 1000):
        raise ValueError("Check the take lengths, rig dimensions and frame rate")
    frames = [dict(rotation=r.tolist(), translation=t.tolist(), face=f)
              for r, t, f in zip(rotation, translation, controls)]
    clip = dict(fps=fps, duration=n/fps, frames=frames + [frames[-1]])
    Path(destination).write_text(json.dumps({"take": clip}, allow_nan=False), encoding="utf8")
```

The extra endpoint holds the last exposure. For a seamless loop use the first pose at the endpoint instead. In either case the example draws exactly `n` images. The character's manifest lists the available controls. Values must be finite numbers from 0 to 1. Missing keys interpolate to zero. Unwrap rotation vectors before interpolation.

```sh
python studio_character.py motion runs/actor --clips runs/take.json \
  --credit "Replace with the recording source and actual reuse terms" --output runs/scene
python studio_character.py stage runs/scene --action take --output runs/take.studio.html
```

The command checks each key, keeps `character.bin` byte-identical and records the clip hash and credit. In the stage, **Follow clip face** gives recorded keys priority over matching dials. Switch it off for manual control. A separate file loaded with **Load performance** takes priority over the clip. In Python or JavaScript, omit the face argument to follow the clip. Pass an explicit dictionary to replace the entire recorded expression. An empty dictionary gives a neutral override.

```python
from performance.runtime import Character

actor = Character.open("runs/scene")
recorded = actor.sample("take", 0.5)
neutral = actor.sample("take", 0.5, face={})
```

## Draw a calibrated view on CPU

Use a fresh Python 3.10 or 3.11 environment and `python -m pip install -r requirements-replay.txt`. The first render compiles the Numba kernels. The optional [CPU renderer](../performance/cpu.py) accelerates 16-influence skinning and accepts full-detail NumPy samples for other influence counts. It projects the 3D covariance into the camera, adds 0.3 pixel² to each diagonal and composites premultiplied RGB front to back. It uses the captured colors directly.

Save this illustrative front camera as `runs/front.json`. It looks along the character's negative Z axis. For a measured comparison replace the dimensions and matrices with the registered camera. The projection is `camera_xyz = B @ rig_xyz + b`, followed by `K @ camera_xyz` and division by camera depth. Camera Z is positive in front, X points right and Y points down. Pixel (0, 0) is the center of the top-left pixel. The three entries of `matrices` are K, B and b, in that order. Include any fixed rig-to-world transform in B and b. Use undistorted reference frames at the same resolution.

```json
{
  "width": 800,
  "height": 1280,
  "matrices": [
    [[1200, 0, 399.5], [0, 1200, 639.5], [0, 0, 1]],
    [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    [0, -0.4, 2.6]
  ],
  "background": [98, 94, 102]
}
```

Use the included wave first. Then inspect a synchronized recording with your own camera and take.

```sh
python examples/replay_take.py runs/actor --action wave --camera runs/front.json \
  --frames 1 24 48 --output runs/wave-frames
python examples/replay_take.py runs/scene --action take --camera runs/registered.json \
  --source runs/reference.mp4 --output runs/pairs
```

The optional `character` field in the camera JSON pins the SHA-256 of the exact `character.json` file. The script reads the reference by ordinal, with the first decoded frame aligned to key zero. It assumes one source exposure per key, regardless of container timestamps. It performs no temporal alignment or post-fit crop. Frame numbers start at 1. Omit `--frames` to render all exposures. Add `--neutral` to isolate facial controls while retaining head motion. The output folder must be new. It contains PNGs and a `replay.json` record with source, motion, camera, character and image hashes.

## What this checks

The [synthetic tests](../test_cpu_replay.py) check projection against an analytical reference, full-resolution skinning against NumPy and the endpoint convention. Run `python -m unittest test_runtime test_cpu_replay` with Node 22+ installed for the JavaScript comparison.

In a local [DanceNet3D](https://huggingface.co/datasets/nyuvideolab/danceNet3D/blob/main/README.md) replay check, the renderer reproduced 21 archived images exactly on the test machine. The check sampled seven frames in three cameras. This tests implementation agreement. It does not measure resemblance to the performer. For reconstruction evaluation keep comparison cameras out of fitting, compare visible eyelid and lip motion separately, and disclose any manual contact constraints.

The repository supplies playback and comparison tools. Bring your own authorized character, camera registration, footage and tracked motion. The private capture, its fitted parameters and its experimental CPU reconstruction setup are excluded. The [validated four-view inference path](four-view-model.md) still uses the documented GPU environment.
