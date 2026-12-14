# Selecting a reconstruction model

For “current model”, “Studio human reconstruction”, or a fit like the four-view showcase, start at the repository root. Read `studio-model.json` and `docs/four-view-model.md`. Use `python studio.py model --current` to resolve the current validated model on GitHub, or `python studio.py model` for the installed lock.

Start a new four-view fit with `python studio.py fit --current` and the arguments in the guide. The command checks the published model before using the GPU. It requires four distinct prepared images of the same pose, an anchor pose and the documented local model assets. If the available input is one photo or an uncalibrated moving clip, explain which stage and inputs the request supports. Use the single-photo TripoSR workflow when the user wants that baseline, and identify it by name in the result.

Keep the run's `manifest.json` with its `field.npz`. Run `python studio.py verify RUN_DIR --current` before describing a field as built with the current model. For a pinned historical reproduction, verify using the matching checkout offline. For a downstream game or renderer, preserve the source field hash in the actual conversion output's build record and check the deployed asset hash. A screenshot or a model name in a project README does not establish that lineage.
