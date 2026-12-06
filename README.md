# Image-GS resource predictor

Predicts, for a single image, the number of Gaussians $N$ and the number of
training steps for [Image-GS](https://github.com/NYU-ICL/image-gs) so that a
target PSNR is reached with a small model and a short training, then trains
Image-GS once with these parameters.

Code and models of the paper *Learned Per-Image Resource Allocation for Image
Representation with Image-GS* (M. Zając, M. Woda).

## Install

1. Install Image-GS and make it importable (place these files in the Image-GS
   repo root, or run with `PYTHONPATH` pointing at it):
   <https://github.com/NYU-ICL/image-gs>.
2. Install the predictor dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Download the models next to `predict.py`:
   ```
   curl -L -O https://github.com/michalzajac8/image-gs-heuristic/releases/download/models-v2/image-gs-predictor.pkl
   ```

## Run

```
python predict.py path/to/image.png                  # target 35 dB, no pilot
python predict.py path/to/image.png --target 30
python predict.py path/to/image.png --pilot          # add the pilot feature
python predict.py path/to/image.png --dry-run        # predict only, do not train
```

Writes `<input_stem>.pt`: the trained Gaussian parameters, final PSNR / SSIM,
predicted $N$ and steps, and image features.

| Flag | Default | Values |
|---|---|---|
| `input` | required | path to a single image (PNG, JPG, etc.) |
| `--target` | `35` | target PSNR in dB: `25, 28, 30, 32, 35, 38` |
| `--pilot` | off | short Image-GS training ($N=1000$, 400 steps) whose PSNR is an extra feature |
| `--models` | `image-gs-predictor.pkl` | path to a model pickle |
| `--device` | `cuda:0` | torch device |
| `--output` | `<input_stem>.pt` | output path |
| `--dry-run` | off | print the prediction without training |

$N$ is chosen from the grid 250, 500, 1000, 2000, 5000, 10000, 20000, 40000;
steps are rounded to multiples of 100 and clipped to 500-10000. Without
`--pilot` the prediction runs on the CPU only.

## Models (release `models-v2`)

| File | Trained on | Targets |
|---|---|---|
| `image-gs-predictor.pkl` | all 6,564 corpus images (DTD, DIV2K, Kodak) | 25, 28, 30, 32, 35, 38 dB |
| `paper-e2e.pkl` | corpus without the 51 test images of the paper (`data/exclude.json`) | 30, 35 dB |

`paper-e2e.pkl` holds the exact models of the end-to-end experiments of the
paper, including the step regressor with the 98% label (`iter_p98`) used in
the ablation. Use it with `--models paper-e2e.pkl`.

## Reproduce the models

`data/` holds everything needed to train the models without running Image-GS:
image features and the PSNR at every $N$ of the grid for each corpus image,
the step labels of all 52,507 logged runs, and the pilot PSNR of each image.

```
python train_models.py
```

With the versions of `requirements.txt` on x86-64 Linux the models are
bit-identical to the released ones; `paper-e2e.pkl` then prints the
fingerprint `4f895e6f7a98a0f33708a63d3560e83f827ac3962ba9b5e6e018052c17f53c9f`.

## Changes from `models-v1`

- The pilot feature is now the PSNR of the same short training that
  `predict.py` runs ($N=1000$, 400 steps). In v1 the models were trained on
  the PSNR of a full training at $N=1000$, which `predict.py` did not compute.
- The pilot is off by default; the paper finds no end-to-end benefit from it.
- Only absolute PSNR targets are kept (`--target`); the relative-target
  models and the `heuristic_*.pkl` variants of v1 are no longer provided.
