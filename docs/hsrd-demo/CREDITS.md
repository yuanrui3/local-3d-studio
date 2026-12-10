# HSRD-100 multiview reconstruction

Original camera photographs, camera calibration and silhouettes by **Digital Reality Lab**, from *HSRD-100: 100 High-Quality 3D Human Scans Dataset* (2025). This capture is **HSR0102-Body-019**. [Publisher and original dataset](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) · [Exact release used](https://huggingface.co/datasets/digitalrealitylab/HSRD-100/tree/9cc5e9c138dd310dc88c95c80e5db0a3ecb7971a/data/HSR0102/HSR0102-Body-019)

The dataset permits use, modification and redistribution with attribution under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The source photographs, 108-camera reconstruction and its renderings are shared under that license. When reusing them, credit Digital Reality Lab, link the dataset and license, and identify any further changes.

## Changes and fit

Local 3D Studio used 108 cameras from one pose. The fit combined calibrated silhouettes and depth estimates obtained by matching photographs. The studio reconstructed the mesh directly from the capture. The publisher’s finished scan, its texture maps and preview renders, learned avatar weights and licensed body templates were excluded. The mesh has 439,274 unique surface positions and 878,532 triangles. It is static and has baked studio lighting. A 6,144 × 6,144 pixel texture uses visible photographic patches from fitting cameras on 95.8% of triangles. Areas without a reliable patch keep their multiview vertex color. Across six fitting cameras, the texture increased mean interior luminance SSIM from 0.533 to 0.560. Mean absolute RGB error rose from 12.82 to 13.15 on a 0–255 scale. The four comparison cameras played no part in this selection.

For the comparison plates, the original camera photographs were oriented as recorded, resized and placed alongside the renders. The project z-buffer rendered the exported GLB through the original lens and camera pose. No independent zoom, warp, color matching or hand registration was applied to the render. The wider full-body images are virtual views from the two upper-camera positions.

All four cameras below were excluded from fitting geometry, choosing appearance settings and baking color. A front shoe photograph exposed an out-of-range lens projection in the initial renderer. Donor cameras A02 and F15 independently reproduced the fault. The final fit and viewer restrict projection to the invertible central branch of each calibrated radial lens. This makes the four views held-camera demonstrations with a disclosed software correction. Silhouette IoU uses the dataset's masks. Interior luminance SSIM is measured on the shared foreground with a five-pixel margin, at a raw sensor width of 1,000 pixels. Regional close-ups and full-body images measure different image content.

| Camera | Capture | Silhouette IoU | Interior luminance SSIM |
| --- | --- | ---: | ---: |
| A04 | Front upper body | 0.983 | 0.587 |
| B06 | Side upper body | 0.985 | 0.635 |
| A15 | Front shoes | 0.857 | 0.749 |
| B14 | Side shoes | 0.977 | 0.799 |

The GLB contains geometry with an embedded photographic texture and fallback vertex colors under an unlit material. The interactive viewer loads the same GLB. Its photo-matched views use the released camera distortion, and the full-body view supports dragging and zooming. The standalone mesh SHA-256 is `5c45508cb018408c84e58a5d1b805c9a9a552ee0a4a0836b5aba76e36284c41f`.

## Four-view research comparison

We ran the DanceNet3D four-view LHM++ method on four HSRD-100 photos and compared it with photogrammetry from 108 cameras. The same front and side photographs were excluded from both fits. Four views recover the sweater and headband, but the phone is missing and the profile and elbow are displaced. The 108-camera fit resolves the knit and follows both outlines more closely.

The four-view image is a rendered research result made with LHM++ (Qiu et al.), SMPL-X (Pavlakos et al., CVPR 2019), and FLAME (Li et al., SIGGRAPH Asia 2017). The downloadable mesh is the separate 108-camera photogrammetry reconstruction. [LHM++](https://lingtengqiu.github.io/LHM%2B%2B/) · [Checkpoint terms](https://github.com/aigc3d/LHM-plusplus/blob/906b5d9fb967ab42efb92f6fa55bf22cac86b653/LICENSE_WEIGHT) · [SMPL-X](https://smpl-x.is.tuebingen.mpg.de/) · [FLAME](https://flame.is.tuebingen.mpg.de/)

LHM++ estimated the pose from front camera FA01. It used FA01, B01, C03 and E01 for appearance and for placement in the camera rig. These regional photographs cover the body collectively. The DanceNet3D demonstration used four full-body views. Both the reconstruction method and the number of inputs differ between the four-view and 108-view HSRD fits. Silhouette intersection-over-union for LHM++ and dense photogrammetry, respectively, was 0.927 and 0.983 on A04 (front), and 0.816 and 0.985 on B06 (side). The neural fit used LHMPP-700M-PixelShuffle revision `5f1c4274068e11b93721219618d36594b6087cb6` and LHM++ source `906b5d9fb967ab42efb92f6fa55bf22cac86b653`. The model weights and body assets have separate upstream research terms.
