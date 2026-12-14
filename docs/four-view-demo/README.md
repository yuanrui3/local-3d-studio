# Four-view human reconstruction

[Open the live demo](https://yuanrui3.github.io/local-3d-studio/docs/four-view-demo/).

Use the [four-view model guide](../four-view-model.md) to generate a new posed field from prepared views. `python studio.py model --current` identifies the validated model revision for a new run.

As a release check, we rebuilt SUMediPose from its four fitting images and rendered it at both held cameras. Comparing the new renders with the archived showcase renders gave silhouette IoU 0.9985 on C2 and 0.9989 on C3. Inside the union of each pair of silhouettes, the mean absolute RGB differences were 0.47 and 0.62 on a 0–255 scale. The table below compares the reconstruction with the actual photographs.

Four full-body photographs supply appearance, anchor pose and placement for each capture. Two different cameras evaluate the frozen reconstruction. Select **Show fit outline on photos** to trace the predicted silhouette on both held photographs. The trace uses the same opacity threshold and crop as the overlap measurement. Selecting a photograph or render opens the matching crop at a higher resolution. The turntables show 72 renders of the same frozen representation around a virtual camera orbit in 5° steps.

| Capture | Four fitting cameras, anchor first | Held cameras | Held azimuth separation | Front / side silhouette IoU |
| --- | --- | --- | ---: | ---: |
| SUMediPose S11 A1 D1, aligned index 120 | C1, C4, C5, C6 | C2, C3 | 80.8° | 0.783 / 0.759 |
| CWIPC-SXR flight attendant, role 1 take 1, 0.495 s | sub_1, sub_2, sub_3, sub_4 | master, sub_5 | 62.5° | 0.811 / 0.740 |

IoU is the intersection of the rendered and estimated foreground masks divided by their union. The reference masks come from Mask R-CNN on the held photographs. The camera calibration, photo crop and display scale are shared within each photograph–render pair. For CWI, the fitting and evaluation masks select the performer standing at the center of the rig. The side-oblique view shows the arm-pose error even though the navy fabric and cap are recognizable.

The measurement record gives the full-resolution pixel counts, mask selection and crop coordinates for each held photo. [Silhouette measurements](measurements.md)

## Capture and model credits

**SUMediPose.** Photographs by Chris-Mari Schreuder, Oloff Bergh, Lizé Steyn and Rensu P. Theart, Stellenbosch University. We selected one synchronized instant, estimated a new four-view reconstruction and cropped the photo and render together for display. [Dataset](https://doi.org/10.7910/DVN/GRRROM) · [Capture details and attribution](sumedipose/CREDITS.md)

**CWIPC-SXR.** Photographs by Ignacio Reimat, Evangelos Alexiou, Jack Jansen, Irene Viola, Shishir Subramanyam and Pablo Cesar, CWI. We selected six color-camera frames of the opening stance, corrected lens distortion, rotated the photos upright and estimated the four-view reconstruction. [Dataset and license](https://www.dis.cwi.nl/cwipc-sxr-dataset/downloads/) · [Capture details and attribution](cwisxr/CREDITS.md)

The source photographs, cropped comparisons, input sheets and turntable images in these two folders carry [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Attribute the capture authors and this project's adaptations, identify further changes, and use the same license for adaptations you share. The project's MIT license covers its original viewer code.

**Model.** LHM++ by Qiu et al., with SMPL-X by Pavlakos et al. (CVPR 2019) and FLAME by Li et al. (SIGGRAPH Asia 2017). These research displays use the LHMPP-700M-PixelShuffle checkpoint, revision `5f1c4274068e11b93721219618d36594b6087cb6`, and LHM++ source revision `906b5d9fb967ab42efb92f6fa55bf22cac86b653`. [LHM++](https://lingtengqiu.github.io/LHM%2B%2B/) · [Checkpoint terms](https://github.com/aigc3d/LHM-plusplus/blob/906b5d9fb967ab42efb92f6fa55bf22cac86b653/LICENSE_WEIGHT) · [SMPL-X](https://smpl-x.is.tue.mpg.de/) · [FLAME](https://flame.is.tue.mpg.de/)
