# CWIPC-SXR capture and attribution

These photographs show the opening standing pose from **s3_flight_attendant, role 1, take 1**, dataset version 1.0.1. All six ring cameras show the performer from head to shoes. The seventh camera looks down from overhead and was excluded.

The input set was fixed to **sub_1** (anchor), **sub_2**, **sub_3**, and **sub_4**. The held cameras are **master** (front) and **sub_5** (side-oblique). The calibrated horizontal separation of the held cameras is **62.5°** about the point nearest all six optical axes. Their three-dimensional viewing directions to that point differ by 61.2°. The four input azimuth gaps are 61.2°, 58.9°, 57.5°, 182.4°. Both held cameras fall within the largest gap.

## Synchronization

The master camera recorded the selected RGB exposure at 494.600 ms on the capture clock. Across the six recordings the raw device timestamps span 0.777 ms. Subtracting each camera’s programmed subordinate delay gives a spread of 0.027 ms for the shared trigger. The selected instant precedes the 3.395 s start of the release’s designated performance interval. It shows the performer standing before the scripted action.

| Camera | Role | Device time (ms) | Exposure delay (ms) | Shared-trigger time (ms) |
|---|---|---:|---:|---:|
| master | held | 494.600 | 0.000 | 494.600 |
| sub_1 | fit | 494.733 | 0.160 | 494.573 |
| sub_2 | fit | 494.900 | 0.320 | 494.580 |
| sub_3 | fit | 495.066 | 0.480 | 494.586 |
| sub_4 | fit | 495.222 | 0.640 | 494.582 |
| sub_5 | held | 495.377 | 0.800 | 494.577 |

## Photo processing

The contact sheet contains the original camera frames with their full field of view. Each image was rotated 90° counterclockwise for upright display and resized. The comparison uses color images undistorted with the camera-specific Azure Kinect calibration and then rotated upright. The source photos retain the captured lighting and color. The public raw files include RGB, depth and infrared streams. The selected take does not supply original 2D foreground masks.

## Credit and media license

Ignacio Reimat, Evangelos Alexiou, Jack Jansen, Irene Viola, Shishir Subramanyam and Pablo Cesar. *CWIPC-SXR: Point Cloud Dynamic Human Dataset for Social XR*. ACM MMSys, 2021. [Dataset](https://www.dis.cwi.nl/cwipc-sxr-dataset/) · [Paper](https://doi.org/10.1145/3458305.3478452)

The dataset and adapted visual material are licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. Retain credit and a link to the license, identify the adaptations, and distribute adapted visual material under the same license for noncommercial use. [Dataset licensing](https://www.dis.cwi.nl/cwipc-sxr-dataset/downloads/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
