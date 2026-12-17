# Optional FLAME coefficients in portable playback

When a performance already has native FLAME coefficients, this tool lets the portable runtime reproduce selected directions on one approved character. It leaves the original package unchanged. Each direction is measured on the character's zero pose using the native deformer and licensed body files. There is no reconstruction checkpoint, input photograph, performance frame or facial tracker in the bake.

**Keep the result private.** It contains body-model-derived responses and remains subject to the source appearance, SMPL-X, FLAME and model terms. The files are ordinary readable buffers with checksums. They provide no encryption or access control.

## Bake a separate package

Complete the [canonical export, six-pose native replay and portable pack](canonical.md) first. From the same Bash shell, run the following in the pinned GPU environment.

```bash
python studio_expression.py bake runs/four runs/actor "${rig[@]}" \
  --indices 0 --output runs/actor-expression
python studio_character.py verify runs/actor-expression
```

Choose one to three distinct zero-based indices from 0 to 99. The tool verifies the canonical character ID, source receipt, rig, rest positions and full set of point IDs. Reconstructing a visually similar character does not make these data transferable. RGB-only edits with the same rest positions are compatible. A geometry edit needs its own validation and is rejected here.

The tool probes one all-zero pose, followed by +1 and −1 for each selected index. For each sign it subtracts the zero-pose positions and retains displacements of at least 1 μm. The two responses are stored separately as sparse `.ids`, `.xyz` and zero `.rgb` arrays in the normal character buffer. All pre-existing controls, geometry, appearance and motion stay available. The package metadata records the parent file hashes, bake method, cutoff and number of affected points. The example added 2,240,000 bytes of binary data for one signed coefficient on 40,000 points.

## Drive the controls

A coefficient of +0.75 maps to `flame000Positive` at 0.75. For −0.4 use only `flame000Negative` at 0.4. Each sign is interpolated linearly from zero and applied before skinning. Never drive both signs of the same index simultaneously. The helper rejects unsupported active coefficients and values outside [−1, 1].

```python
import numpy as np
from performance.runtime import Character
from studio_expression import signed_controls

actor = Character.open("runs/actor-expression")
coefficients = np.zeros(100)
coefficients[0] = .75
controls = signed_controls(coefficients, actor.meta["flame_basis"]["indices"])
frame = actor.sample("idle", .5, face=controls)
```

The JavaScript runtime uses the same control names.

```javascript
const frame = actor.sample("idle", 0.5, {flame000Positive: 0.75})
```

The baked controls also work with an externally supplied pose. Drive the jaw and eyeballs as joints for a native replay. Avoid duplicating that movement through extra semantic controls. The coefficient numbers belong to the pinned native basis and have no automatic mapping to named actions such as a smile or blink.

## Compare against native replay

The CPU scorer reads a stored, fingerprinted native pose and its matching field. It uses the same portable package, joints and skinning for both conditions. Frame numbers start at zero. The following command selects the synthetic wave from the six-pose sequence, with `expr[0] = 0.75`, jaw and eye rotations and arm motion.

```bash
python studio_expression.py score runs/four runs/actor-expression \
  --replay runs/sequence --pose runs/controls/wave.json --frame 2 \
  --output runs/expression-check.json
python -m unittest test_studio_expression
```

The measured [SUMediPose S11 capture](../examples/sumedipose-credit.json) used 16 skinning influences. Errors are Euclidean distances between corresponding centers in millimetres, matched by point ID at full detail. There is no registration, visibility test or opacity filtering.

| Population | Mean, pose only | Mean, with expression | 95th percentile, pose only | 95th percentile, with expression |
|---|---:|---:|---:|---:|
| All 160,000 | 0.08577 | 0.00926 | 0.21742 | 0.03995 |
| Face, 40,000 | 0.30606 | 0.000017 | 1.37920 | 0.000060 |
| Outside face, 120,000 | 0.01235 | 0.01235 | 0.04554 | 0.04554 |

The count above 1 mm fell from 2,875 to zero. These figures describe agreement with the native deformer for **one coefficient and one synthetic performance**. They do not measure agreement with a real performer's expression, lighting, color or identity. The approximation only adds center offsets. It has no expression-dependent covariance updates, new teeth, recovered textures or interaction terms between coefficients.

## Reuse a measurement after repacking

A changed LOD order, skinning budget, animation track or color-only edit does not require another GPU bake. Build another base package from the exact same canonical export first. Copy the measured controls into a separate output with the CPU command below. Both the old bake and new base must match the same identity, receipt, rest positions and skeleton.

```bash
python studio_expression.py rebase runs/four runs/actor-updated \
  --from-bake runs/actor-expression --output runs/actor-expression-updated
python studio_expression.py score runs/four runs/actor-expression-updated \
  --replay runs/sequence --pose runs/controls/wave.json --frame 2 \
  --output runs/expression-updated-check.json
```

The new receipt records both the measured basis and new parent hashes. Recheck performance after changing skinning or geometry assumptions.
