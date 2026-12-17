# What the character runtime preserves

The strongest result is repeatability. One saved reconstruction can be driven through different poses, replayed on two platforms and returned to its starting state. The tests also expose where accuracy drops. **This is a production integration preview.** Commercial asset clearance and facial likeness at dialogue distance remain open.

## 1 · One saved identity versus repeating reconstruction

Both licensed research captures used four measured photographs and the pinned LHM++ PixelShuffle model. SUMediPose S11 used C1/C4/C5/C6 with C2/C3 reserved. CWIPC-SXR flight attendant used sub_1 through sub_4 with master/sub_5 reserved. No new reconstruction network was trained. The learned checkpoint and third-party components have independent training histories. These tests do not establish that the subjects are absent from upstream training data.

On S11, the native deformer replayed anchor, rest, wave with jaw, eyes and expression, kick, rest and anchor without loading the reconstruction checkpoint. Each return matched all five saved arrays exactly, including 160,000 centers. Three separate refits of those same images displaced **13,103, 13,506 and 13,588** index-matched centers by over 1 mm. These counts explain why a point edit must bind to a particular realization.

| S11 condition | P95 center error vs native | Maximum | Points over 1 mm |
|---|---:|---:|---:|
| Kick, four influences | 2.117 mm | 18.399 mm | 25,776 |
| Kick, 16 influences | 0.120 mm | 0.493 mm | 0 |
| Anchor, 16 influences | 0.151 mm | 0.616 mm | 0 |
| Wave, 16 influences, pose only | 0.217 mm | 4.331 mm | 2,875 |
| Same wave with one baked FLAME coefficient | 0.040 mm | 0.243 mm | 0 |

Same controls, full point set, no registration. The 16-weight skin retains 99.993% of the original weight on average. All 2,875 wave outliers were in the face. The independent [FLAME bake](expression.md) used rest and ±1 native probes to replay the wave's 0.75 coefficient. Only one coefficient and one synthetic wave were tested. Agreement between deformers measures implementation fidelity. Neither output is an anatomical ground truth.

## 2 · Held photographs and appearance

The [camera comparison](canonical.md#reproduce-the-held-camera-comparison) found lower 8-bit RGB error than calibrated nearest-photo transfer on all four shared foreground masks. On CWI sub_5, the nearest photograph won on silhouette and union error. A separate one-image-plus-mirror control improved one camera and worsened the other. This experiment held the four-donor placement fixed. An extra reflected image supplies no independently observed geometry.

No held image was used to create the S11 color layers. The four original donor images gave 7,246 altered head colors and 73,179 altered body colors. The native geometry and alpha maps stayed fixed.

| S11 region | C2 original → edited | C3 original → edited |
|---|---:|---:|
| Head, head layer only | 17.880 → 16.881 | 31.512 → 29.494 |
| Whole foreground, both layers | 15.747 → 15.014 | 18.620 → 17.107 |
| High-frequency body luminance residual, both layers | 0.915 → 0.938 | 0.856 → 0.871 |

The first two rows measure mean absolute 8-bit sRGB channel error on the common reference and render foreground. The head mask includes hair and headband. The third measures residuals after subtracting a one-pixel Gaussian blur, evaluated after seeing mottling. Higher is worse. This explains why the original remains the default. The layer comparison uses a different intersection from the nearest-photo test. The [layer script](../examples/evaluate_color_layers.py) reproduces both evaluations. No subject recognition or independent identity score is claimed.

## 3 · Face and real motion

Two previously screened, contiguous driving clips from one authorized performer supplied 13 and 25 frames. The destination was S11. The source images and derived private motion are excluded from delivery. One MediaPipe detector measured inner-lip distance normalized by outer eye span. A destination-only 26-level jaw sweep converted that measured gap to a control, and the detector remeasured **rendered** RGB. Recovery is rendered peak-to-peak gap divided by the source range.

| Driving clip | Raw tracker | Quarter-strength calibrated control | Calibrated transfer | Gap MAE |
|---|---:|---:|---:|---:|
| 13 frames | 0.96% | 2.68% | 106.75% | 0.00281 |
| 25 frames | 0.84% | 2.58% | 93.88% | 0.00394 |

The large improvement is specific to inverting the rendered response for a measured opening. The input includes the desired aperture. Shared detector errors, head angle, adjacent lip controls and actor identity can all affect the result. This does not test speech recognition, speech-to-face inference, teeth, cheek dynamics or perceived acting quality. See [facial evaluation](face.md) for a repeatable procedure on independently authorized recordings.

For a separate [AIST++ retargeting test](motion.md#reproduce-the-motion-diagnostics), the first take exposed a hip-origin convention error. The second used 120 frames after the fix. Held c09 mean capped error across 1,361 eligible joints was 18.64 px for motion transfer, 23.93 px for a frozen pose, and 30.44 px for time reversal. Raw triangulation from c01–08 scored 4.28 px. Enforcing the new actor's proportions still incurs a substantial penalty.

## 4 · Continuity, contact and layered scenes

* Across 434 procedural keys per actor the four loops returned to the initial pose. S11's planted sole P95 slide ranged from 0.17 to 2.30 mm. A deliberate 20 mm lateral root disturbance raised it to 18.62–19.87 mm. The second character reached 3.82 mm without disturbance. The measurement follows stable, high-opacity foot IDs using full weights.
* At the constructed pass, signed nearest-center distance to the ball surface was −1.80 mm for S11 and +5.35 mm for CWI. Moving the ball by 50 mm changed S11 to +46.71 mm. The hand target residual went from 84.41 to under 0.001 mm with planted ankles. These are marker checks. Contact forces, cloth collision and whole-body stability need an external simulation.
* Both final characters passed 2.48 million combined Python versus JavaScript point comparisons. Maximum center difference was below 0.00048 mm. Both rejected 17 corrupted cases including substituted binary or motion files. Both returned to bitwise-identical rest in each runtime. Two tinted characters 2 m apart, front and rear cameras and both submission orders produced zero wrong-front or order-sensitive pixels across 50,483 opaque overlaps in the software renderer. This test excludes semitransparent boundaries and interpenetration.
* Reserving hand IDs and scoring rest-space visibility from six directions kept all 5,771 hand samples at both reduced budgets. Against the 160k reference on a third angle reserved during rank selection, 80k actor RGB MAE fell from 5.39 to 4.26 on S11 and 9.02 to 4.63 on CWI. These compare to the full render, independent of photographic accuracy.

## 5 · Throughput and memory

A headless Chrome 158 run on Intel UHD Graphics 750 used a 720 × 640 WebGL2 target, four warm-ups, 15 measured frames per setting and a blocking one-pixel readback. Timings include CPU animation, projection, depth sorting, draw and readback. The two-actor timing uses two instances. No UI or display-refresh wait is included.

| Actors × point budget | Median frame | Throughput | JS heap snapshot | Renderer scratch |
|---|---:|---:|---:|---:|
| 1 × 40k | 16.1 ms | 61.5 fps | 124.9 MB | 3.2 MB |
| 1 × 80k | 32.5 ms | 32.0 fps | 169.7 MB | 6.2 MB |
| 1 × 160k | 53.2 ms | 17.9 fps | 180.1 MB | 12.1 MB |
| 2 × 80k | 57.1 ms | 17.5 fps | 185.0 MB | 12.1 MB |

Snapshots are browser estimates from a shared page, sensitive to garbage collection. They exclude GPU allocations and are not total process memory. A separate native replay on an RTX A5000 took 34.2 ms median across five warm deformations including CPU transfer, with 1.99 GB peak PyTorch allocation. It excludes rendering and file writing. There is no claim of real-time match-scale performance.

## 6 · Input and regression checks

Four S11 donor images were processed without camera metadata. One detection was ambiguous. The three selected views left one missing sector. In a single CWI camera fragment, four frames at indices 0, 2, 4 and 6 spanned less than 3° in estimated bearing. Correcting the sideways recording and enforcing 12° separation left one real observation and three missing sectors. Both experimental runs produced 160,000 finite animated centers. These were controlled capture assets passed through the uncalibrated route. They demonstrate that the workflow runs, with no in-the-wild accuracy claim.

The baseline v0.2.1 release passed its 56 tests and all seven synthetic relief checks. The first character runtime passed 28 additional tests. The skinned GLB passed Khronos validation with zero errors or warnings. Neither Blender nor a game engine was exercised. The protected model definitions and historical benchmark scripts match the baseline.

## Recheck locally

See [canonical](canonical.md), [expression](expression.md), [face](face.md) and [motion](motion.md) for data preparation. Use the committed example scripts on a local authorized capture. Browser benchmarking needs Playwright and Chrome. Reference scores are specific to the supplied versions and assets.

```sh
python -m unittest test_capture test_face_performance test_motion test_runtime test_studio_expression test_studio_native
python examples/verify_runtime.py runs/actor --other runs/second --output runs/parity.json
python examples/compare_deformation.py runs/four runs/actor runs/controls runs/sequence --output runs/deformation.json
python examples/check_lod.py --actor runs/four runs/actor --output runs/levels.json
node examples/stage_benchmark.cjs runs/rehearsal.studio.html runs/webgl.json /path/to/chrome
```

For the four-weight control, repeat the pack command with `--influences 4` in a new directory, keeping every other argument fixed. The original comparison preceded the visibility ranking update. The center comparison uses the same original IDs at full detail, independent of that order. Keep experimental scores and synthetic clips outside the research tables.
