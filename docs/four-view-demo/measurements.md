# How well do the held-view silhouettes match?

Each reconstruction used four synchronized photographs. We rendered the fitted person from two additional camera positions and compared each outline with an automatically estimated person mask from that camera’s photograph. The front views scored 0.783 and 0.811. The side and side-oblique views had more disagreement, scoring 0.759 and 0.740. These four measurements describe agreement on the **outline**. Face, clothing texture, and depth require separate checks.

| Capture and held camera | Scored grid (width × height) | Intersection | Union | Missed | Extra | IoU |
|---|---:|---:|---:|---:|---:|---:|
| SUMediPose, C2 front | 1,150 × 1,800 | 265,846 | 339,585 | 34,114 | 39,625 | 0.782856 |
| SUMediPose, C3 side | 1,150 × 1,800 | 196,546 | 258,931 | 28,772 | 33,613 | 0.759067 |
| CWIPC-SXR, master front | 1,536 × 2,048 | 130,685 | 161,220 | 7,207 | 23,328 | 0.810600 |
| CWIPC-SXR, sub_5 side-oblique | 1,536 × 2,048 | 148,055 | 199,942 | 16,975 | 34,912 | 0.740490 |

**Intersection** counts pixels inside both outlines. **Missed** counts pixels inside only the photo mask. **Extra** counts pixels inside only the render. The union is the sum of those three counts. Intersection divided by union gives the score, with 1.0 indicating complete overlap.

## One- and four-photo fits on the same cameras

One or four donor photos supplied the avatar. Independently, one or four donor photos supplied the estimate of its size and position. The pose came from the same anchor photo in all four fits. Each comparison uses the full sensor for scoring. For display, each row shares a crop around the photo mask and the four predicted outlines. The two instants had previously been chosen for this demo. [SUMediPose comparison](sumedipose/one-and-four-photo-fits.png) · [CWIPC-SXR comparison](cwisxr/one-and-four-photo-fits.png)

| Held camera | 1-photo avatar, 1-photo placement | 4-photo avatar, 1-photo placement | 1-photo avatar, 4-photo placement | 4-photo avatar, 4-photo placement |
|---|---:|---:|---:|---:|
| SUMediPose C2, front | .5981 | .5953 | .7958 | .7829 |
| SUMediPose C3, side | .5742 | .5817 | .7509 | .7591 |
| CWIPC-SXR master, front | .7011 | .6935 | .8157 | .8106 |
| CWIPC-SXR sub_5, side-oblique | .5195 | .5117 | .7525 | .7405 |

At four-photo placement, we also compared RGB values on pixels shared by the photo mask and both avatars. Each pixel contributed the absolute error in its three 8-bit channels. The front and side camera means received equal weight. Rebuilding with four photos reduced mean error from **25.42 to 16.85** on SUMediPose. On CWIPC-SXR the front improved and the side worsened, taking the mean from **14.74 to 14.82**. The comparison reproduced all four original four-photo renders and their silhouette scores exactly. [Capture credits and image license](README.md#capture-and-model-credits)

## How the masks were made

The reconstruction mask includes pixels with saved 8-bit Gaussian opacity **128 or higher** in the full camera image. The demo’s optional outline traces this mask. The independent photo mask comes from TorchVision’s Mask R-CNN ResNet-50 FPN v2, using fixed COCO V1 weights. Both silhouettes can contribute error. For example, the detector can place a shoe boundary differently from a human annotator. [TorchVision model and weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html)

We resized each uncropped RGB photo to a long edge of 1,280 pixels with Lanczos resampling, retaining its aspect ratio. This gave 818 × 1,280 pixels for SUMediPose and 960 × 1,280 for CWIPC-SXR before the model’s standard internal resize. We kept person detections with confidence **above 0.60**. The SUMediPose replay took the highest-confidence person. For CWIPC-SXR it took the largest detected person box whose horizontal center fell strictly within 16% of the image width on either side of the image center. Each held photograph had exactly one person detection above threshold, and visual inspection confirmed the intended performer in all four masks. We bilinearly resized that person’s predicted mask probabilities to the full scored grid, then included pixels with probability **0.50 or higher**.

## Which pixels appear in the gallery?

We counted every scored pixel before cropping. For display, the photo and render share the bounding rectangle around the union of their masks, padded on each side by 5.5% of the longer bounding-box dimension. The margin is rounded to the nearest pixel, with a three-pixel minimum, and the crop is clipped to the image. The coordinates below use a top-left origin and exclude the right and bottom endpoints.

| Capture and camera | Crop (left, top, right, bottom) | Margin | Display image (width × height) |
|---|---|---:|---:|
| SUMediPose, C2 | 311, 39, 913, 1625 | 79 px | 474 × 1,250 |
| SUMediPose, C3 | 269, 68, 771, 1576 | 75 px | 416 × 1,250 |
| CWIPC-SXR, master | 604, 623, 972, 1676 | 52 px | 368 × 1,053 |
| CWIPC-SXR, sub_5 | 582, 529, 980, 1740 | 60 px | 398 × 1,211 |

SUMediPose uses capture S11, action A1, speed D1, synchronized annotation index 120. Cameras C1, C4, C5 and C6 supplied the fit. C2 and C3 supplied the held photographs. [SUMediPose dataset](https://doi.org/10.7910/DVN/GRRROM) · [Capture methods](https://doi.org/10.1016/j.dib.2025.111579)

CWIPC-SXR uses release 1.0.1, *s3_flight_attendant*, role 1, take 1, at master-camera time 494.600 ms. Cameras sub_1 through sub_4 supplied the fit. The held camera photos were lens-undistorted and rotated upright before comparison. [CWI dataset release](https://www.dis.cwi.nl/cwipc-sxr-dataset/downloads/) · [Capture methods](https://doi.org/10.1145/3458305.3478452)
