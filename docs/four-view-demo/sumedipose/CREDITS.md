# SUMediPose four-view reconstruction

Chris-Mari Schreuder, Oloff Bergh, Lizé Steyn and Rensu P. Theart, Stellenbosch University. Capture S11, action A1, speed D1. The six published RGB photographs share index 120 in the authors’ time-aligned camera and motion-capture annotations. The original images measure 1150 × 1800 pixels. [Dataset](https://doi.org/10.7910/DVN/GRRROM) · [Capture methods](https://doi.org/10.1016/j.dib.2025.111579)

| Role | Camera | Original photograph |
| --- | --- | --- |
| Input, pose anchor | C1 | `C1S11A1D1_0388.jpg` |
| Input | C4 | `C4S11A1D1_0318.jpg` |
| Input | C5 | `C5S11A1D1_0382.jpg` |
| Input | C6 | `C6S11A1D1_0387.jpg` |
| Held front | C2 | `C2S11A1D1_0377.jpg` |
| Held side | C3 | `C3S11A1D1_0381.jpg` |

The photographs from C1, C4, C5 and C6 supplied appearance, pose and placement for a 160,000-Gaussian LHM++ fit. C2 and C3 supplied evaluation photographs after fitting. Their camera positions differ by 80.8° in azimuth around the calibration wand. The six-camera calibration uses the publisher’s stereo parameters and five shared wand landmarks from a separate calibration recording. Their median reprojection error was 2.29 pixels across six cameras.

The comparison includes the authors’ photographs, a new reconstruction and shared display crops. Each photograph and its corresponding render have the same crop and scale. The six-photograph contact sheet retains the original camera framing. Silhouette scores use a person mask estimated from each held photograph.

The front silhouette intersection over union was 0.783. The side scored 0.759. The render preserves the downward head pitch and the shape of the shorts in both views. It stands slightly taller in both comparisons. The hands and feet differ in position, and texture across the face and chest is softer than in the photographs.

The source photographs and photo-based comparison graphics use **CC BY-NC-SA 4.0**. Attribute the creators, identify changes, use the work for noncommercial purposes and license shared adaptations under the same terms. [Creative Commons license](https://creativecommons.org/licenses/by-nc-sa/4.0/)
