# Run the four-view human model

Use this workflow to produce the same type of 160,000-Gaussian posed field used in the four-view demo. The four images condition appearance and shape. An independently supplied SMPL-X pose puts the field in the first camera's coordinate system. Camera registration and held-view rendering are separate steps. [View the demo](four-view-demo/) · [Model lock](../studio-model.json)

## Install the model runtime

Use a dedicated Linux or WSL2 environment with an NVIDIA GPU. The tested configuration uses Python 3.10, PyTorch 2.3.0+cu121, torchvision 0.18.0+cu121, xformers 0.0.26.post1, FlashAttention 2.5.8, PyTorch3D 0.7.6 and the precompiled gsplat 1.4.0 wheel for this Torch/CUDA pair. The GPU replay on an RTX A5000 allocated a peak of 6.80 GB. Additional GPU memory is needed for the driver and libraries. [Pinned upstream installation instructions](https://github.com/aigc3d/LHM-plusplus/blob/906b5d9fb967ab42efb92f6fa55bf22cac86b653/INSTALL.md) · [gsplat wheel](https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt23cu121-cp310-cp310-linux_x86_64.whl) · [FlashAttention wheel](https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl)

From the Studio repository, clone the source into a separate directory and follow the dependency setup at that revision. Use the PixelShuffle and body assets specified below when you reach the model download step. Keep the checkout at the pinned commit. The runner checks tracked source and loads the entire checkpoint strictly.

```bash
git clone https://github.com/aigc3d/LHM-plusplus.git ../LHM-plusplus
git -C ../LHM-plusplus checkout --detach 906b5d9fb967ab42efb92f6fa55bf22cac86b653
```

Obtain `config.json` and `model.safetensors` from revision `5f1c4274068e11b93721219618d36594b6087cb6` of the PixelShuffle checkpoint. Place both files together in `../studio-assets/weights/`. These revision-specific URLs work independently of a hub client. The runner checks both SHA-256 digests before loading. [Model card](https://modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle) · [Configuration](https://modelscope.cn/api/v1/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle/repo?Revision=5f1c4274068e11b93721219618d36594b6087cb6&FilePath=config.json) · [Checkpoint](https://modelscope.cn/api/v1/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle/repo?Revision=5f1c4274068e11b93721219618d36594b6087cb6&FilePath=model.safetensors)

The model card lists Apache 2.0 and the source repository supplies a CC BY-NC 4.0 weight license. This workflow uses the weights under the noncommercial terms. Get the expressive SMPL-X models, MANO/FLAME correspondences and legacy FLAME 2019 under their providers' terms. The official LHM++ prior revision identifies the compatible wrapper, landmark embedding and three body-derived companion files. Keep these local. The runner checks all eleven inputs against the known file hashes, including both separately required FLAME files. [Weight license](https://github.com/aigc3d/LHM-plusplus/blob/906b5d9fb967ab42efb92f6fa55bf22cac86b653/LICENSE_WEIGHT) · [SMPL-X downloads](https://smpl-x.is.tue.mpg.de/download.php) · [FLAME downloads](https://flame.is.tue.mpg.de/download.php) · [Pinned prior files](https://huggingface.co/3DAIGC/LHMPP-Prior/tree/b683c8f68bede4f318b0bb539730b8e6711d30a0)

```text
../studio-assets/
  weights/{config.json,model.safetensors}
  human_model_files/
    smplx/{SMPLX_NEUTRAL.npz,SMPLX_MALE.npz,SMPLX_FEMALE.npz}
    smplx/{SMPL-X__FLAME_vertex_ids.npy,MANO_SMPLX_vertex_ids.pkl}
    flame/{FLAME_NEUTRAL.pkl,flame_static_embedding.pkl}
    flame/2019/generic_model.pkl
  priors/
    voxel_grid/{human_prior_constrain.npz,cano_1_volume.npz}
    dense_sample_points/1_160000.ply
```

## Prepare four images of one pose

Use four synchronized full-body photographs of the same person. Choose distinct angles, put the anchor first and preserve their order. Keep evaluation cameras out of the entire fit. The reference workflow used undistorted source images, a person foreground mask for each camera and an opaque white background. Preserve the full outline, especially shoes and hands. The model expects four 504 × 840 **RGB PNG** files.

With an RGBA cutout per input, the following Pillow function reproduces the crop, padding and resampling used for the showcase. Use a foreground alpha mask with the subject opaque and the background transparent.

```python
import math
from PIL import Image

def prepare_view(cutout_path, output_path):
    with Image.open(cutout_path) as source:
        rgba = source.convert("RGBA")
    bounds = rgba.getchannel("A").point(lambda a: 255 if a > 32 else 0).getbbox()
    if bounds is None:
        raise ValueError("Foreground mask is empty")
    subject = rgba.crop(bounds)
    height = math.ceil(max(subject.height * 1.10, subject.width * 1.10 / 0.6))
    width = math.ceil(height * 0.6)
    canvas = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    canvas.alpha_composite(subject, ((width - subject.width) // 2,
                                     (height - subject.height) // 2))
    canvas = canvas.resize((504, 840), Image.Resampling.LANCZOS)
    background = Image.new("RGBA", canvas.size, "white")
    background.alpha_composite(canvas)
    background.convert("RGB").save(output_path)
```

## Supply the anchor pose

Use the anchor subject's measured or independently estimated SMPL-X parameters. Our capture workflow ran Multi-HMR on the **original undistorted anchor photo** with its camera intrinsics transformed to match the estimator's input resize. It used the selected subject's `rotvec` and `transl_pelvis`. Each rotation is an axis-angle vector in radians. Translation is in meters in the anchor camera frame, with positive depth in front of the camera. LHM++ predicts the final body-shape coefficients from the four input views. [Multi-HMR](https://github.com/naver/multi-hmr) · [896-pixel checkpoint revision](https://huggingface.co/naver/multiHMR_896_L/tree/b315f5490ea0e174a0c79d4b80a227af9740b971)

Write a single JSON object with the following numeric arrays. Leading singleton axes are batch and frame. For a selected Multi-HMR detection, `r = person["rotvec"].detach().float().cpu().numpy().reshape(53, 3)`. The slices below refer to that 53-joint output specifically. For a different estimator, map its joint names and coordinate conventions first.

| JSON field | Shape | Value from the anchor |
| --- | --- | --- |
| `root_pose` | (1, 1, 3) | `r[0]` |
| `body_pose` | (1, 1, 21, 3) | `r[1:22]` |
| `lhand_pose`, `rhand_pose` | (1, 1, 15, 3) each | `r[22:37]`, `r[37:52]` |
| `jaw_pose` | (1, 1, 3) | `r[52]` |
| `leye_pose`, `reye_pose` | (1, 1, 3) each | Eye rotations, zero in the reference workflow |
| `expr` | (1, 1, 100) | FLAME expression coefficients, zero in the reference workflow |
| `trans` | (1, 1, 3) | `person["transl_pelvis"]` in the anchor camera frame |
| `betas` | (1, 10), optional | Accepted for compatibility with a pose export. The field uses the checkpoint's image-conditioned estimate. |

For example, serialize `body_pose` as `r[1:22][None, None].tolist()`. A dataset may supply a known SMPL-X pose directly. A calibrated camera by itself supplies no body pose.

## Fit and verify

From the Studio root, inside the prepared environment, run the command below. Replace the input paths with your own four views and pose. `--output` must name a new directory.

```bash
python studio.py fit --current --upstream ../LHM-plusplus \
  --weights ../studio-assets/weights --human-models ../studio-assets/human_model_files \
  --priors ../studio-assets/priors --anchor-pose inputs/anchor-pose.json \
  --images inputs/anchor.png inputs/side.png inputs/rear.png inputs/oblique.png \
  --output runs/four-view-01
python studio.py verify runs/four-view-01 --current
```

The commands above compare the selected model with the current lock on GitHub. For an offline historical replay, check out the corresponding Studio revision and omit `--current` from both commands. Preserve `manifest.json` beside `field.npz`. The receipt identifies the four ordered image files, anchor pose, upstream revision, checkpoint, runner and output content. A SHA-256 digest identifies one run's exact bytes. Repeated GPU inference can vary slightly.

The saved NumPy archive contains native float32 arrays for 160,000 posed Gaussians. `xyz` contains centers in the anchor coordinate system, `rotation` contains four quaternion components, `scaling` contains three positive scale values, `opacity` contains one activated opacity per Gaussian, and `shs` contains appearance in the native (160000, 1, 3) layout. Load it with `numpy.load(path, allow_pickle=False)`. The file represents this pose. Other poses require the canonical state and another animation pass, and mesh/game export requires a separate conversion.

For reproducing photographs taken from calibrated cameras, use the optional registration and rendering workflow. It fits placement using donor camera geometry and projects the field into the held cameras. [Calibrated camera workflow](calibrated-cameras.md)

## Replay check

We ran this entry point twice on the showcase's prepared inputs. It loaded all 1,523 checkpoint tensors on an RTX A5000 and produced 160,000 finite Gaussians each time. Inference after model loading took 4.39 and 4.87 seconds. Comparing one fresh run with the archived fit, the silhouette IoUs between renders were 0.99849 and 0.99887 on the two held cameras. Full-frame RGB mean absolute differences on the 0–1 scale were 0.000365 and 0.000318. These figures measure numerical agreement between two runs. The demo includes the actual held photographs for evaluating reconstruction quality. [Held-camera comparisons](four-view-demo/)
