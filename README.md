# Local 3D Studio

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24448765.svg)](https://doi.org/10.5281/zenodo.24448765)

Local 3D reconstruction from clothed photos. The current four-view human model is **LHM++ PixelShuffle**. It takes four prepared views of one pose plus the anchor's SMPL-X parameters and exports a posed Gaussian field. Single-photo TripoSR is available as a separate mesh baseline.

[Run the four-view model](docs/four-view-model.md) · [View the demo](#real-person-demo) · [Run the single-photo baseline](docs/photo-reconstruction.md) · [Contribute](CONTRIBUTING.md)

## Reuse a character across scenes

The **animatable export** saves the canonical field once. Direct the body and face independently and reuse the same character in Python or JavaScript. The offline stage supports voice and face tracks, camera orbit, contact previews and a second actor.

[Import a character](docs/production.md) · [Capture a new identity](docs/canonical.md) · [Replay a recorded performance](docs/replay.md) · [Measurements and limits](docs/production-results.md) · [Pipeline audit](docs/production-audit.md)

Already have a character bundle? Run `python studio_character.py stage runs/actor --output runs/actor.studio.html` and open the result locally. The [CPU replay example](examples/replay_take.py) renders a saved take through a calibrated camera alongside a synchronized recording. You can test playback without any human assets using `python -m unittest test_runtime` with NumPy and Node installed.

The original model and benchmark entry points below are unchanged. Keep character files private. The MIT code license does not extend to learned weights, captured likenesses or body assets.

## Use the current model

From the checkout, `python studio.py model --current` shows the published checkpoint and whether your installed field builder matches it (`installed_matches_current`). This check needs Python and a connection to GitHub. The fit runs locally on a configured NVIDIA GPU. Use the paths to your prepared inputs and downloaded models in the example below.

```sh
python studio.py model --current
python studio.py fit --current --upstream /path/to/LHM-plusplus --weights /path/to/LHMPP-700M-PixelShuffle \
  --human-models /path/to/human_model_files --priors /path/to/pretrained_models \
  --images anchor.png side.png rear.png other.png --anchor-pose anchor.json --output outputs/four-view
python studio.py verify outputs/four-view --current
```

The [four-view guide](docs/four-view-model.md) gives the input formats and setup. Keep the resulting `manifest.json` beside `field.npz`. Verification checks the recorded model and runner against the published lock and hashes the actual field. Omit `--current` to use the lock in a pinned checkout offline.

**Using Studio from another project.** Put `python /path/to/studio.py verify RUN_DIR --current` in the avatar import step and stop the import if it exits with an error. Add that same instruction to the consuming project's `AGENTS.md` so its agents see it. If a game converts the field to a mesh or other runtime asset, record the verified field hash and the exported file hash during conversion, then check the hash of the file the game actually loads. This catches an old mesh still shipping after a new reconstruction.

## Real-person demo

**Four full-body photos, two held cameras.** Compare the SUMediPose reconstruction with synchronized front and side photographs from cameras 80.8° apart. In the CWI flight-attendant capture, the fit preserves the cap and gold lapels. The side photograph shows where it places one hand too low. Turn on the fit outline to inspect either reconstruction against its photographs.

[![SUMediPose held front and side photographs alongside their four-view reconstructions](docs/four-view-demo/sumedipose/comparison.jpg)](https://yuanrui3.github.io/local-3d-studio/docs/four-view-demo/)

[Open the demo and rotate both reconstructions](https://yuanrui3.github.io/local-3d-studio/docs/four-view-demo/) · [CWI clothing comparison](https://yuanrui3.github.io/local-3d-studio/docs/four-view-demo/#cwisxr) · [Capture and model credits](docs/four-view-demo/README.md)

These turntables show 72 views of each fixed pose from the four-view LHM++ pipeline using SMPL-X and FLAME. With an estimated source pose, the [field builder](docs/four-view-model.md) creates the posed Gaussians. The [calibrated camera guide](docs/calibrated-cameras.md) shows how to place that field and render a held camera for comparison with its photograph.

Photographs by Schreuder, Bergh, Steyn and Theart (SUMediPose), and Reimat et al. (CWIPC-SXR). The capture photographs and our research adaptations use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The [HSRD four-camera and 108-camera comparison](https://yuanrui3.github.io/local-3d-studio/docs/hsrd-demo/) and the [original single-photo example](docs/real-person-demo.md) are also available.

## Run the CPU benchmark

You need Python 3.10 or 3.11. The benchmark generates its own inputs and runs on a CPU without checkpoints.

```sh
git clone https://github.com/yuanrui3/local-3d-studio.git
cd local-3d-studio
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run these commands.

```sh
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
python -m experiments.held_orientation_relief_v001 --output outputs/held-relief.json
python -m unittest test_held_orientation_relief_v001
```

The command prints `"passed": true` and writes `outputs/held-relief.json`. Use a fresh output filename on a repeat run. The benchmark makes two surfaces look identical from the front by painting equivalent shading onto one. It uses reserved oblique views to test whether the fitted relief reproduces the shading across cameras, and abstains when lighting, reflections, view coverage, or registration make that comparison unreliable.

![Generated raised fold and painted shading match head-on and diverge at a reserved oblique angle](docs/assets/held-orientation-demo.png)

[Benchmark method and outputs](docs/held-view-benchmark.md)

To inspect the generated surface in 3D, run `python -m http.server 8000 --bind 127.0.0.1` from the repository root, then open the [local synthetic preview](http://127.0.0.1:8000/viewer.html?model=docs/assets/synthetic-patch.glb).

## Single-photo mesh baseline

The [photo reconstruction guide](docs/photo-reconstruction.md) covers Python dependencies, pinned TripoSR model downloads, foreground preparation, and GLB export. It includes the commands for opening `viewer.html` locally and inspecting a generated GLB. Source photos stay on your machine during reconstruction.

Treat single-photo outputs as visual estimates. Inspect coverage and silhouette from other angles before relying on the mesh. Reserve real views separately for evaluation when you have them.

## Contribute

Reproducible setup reports, CPU-friendly fixtures, and improvements to camera, mask, and held-view evaluation are welcome. Use the [contribution guide](CONTRIBUTING.md) for testing and review expectations, [Issues](https://github.com/yuanrui3/local-3d-studio/issues) for bugs and proposals, or [Discussions](https://github.com/yuanrui3/local-3d-studio/discussions) for usage questions.

## License

The project’s original code and documentation are available under the [MIT License](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) cover upstream code, weights, and the bundled viewer. The [HSRD-100 demo](docs/hsrd-demo/CREDITS.md) documents its photo and mesh terms separately. Bring photos you have permission to use and download optional models under their upstream terms.
