# Does the reconstruction residual overlap the expert outline?

This follow-up was implemented and run with OpenAI Codex in December 2026 to revisit the 2021 course project. A small, separately trained variational autoencoder produced lower mean overlap than a simple brightness threshold on eight held-out patients. The thresholded residual maps had zero overlap in four of the eight patients.

| Method | Threshold selected on validation patients | Mean test patient Dice |
| --- | ---: | ---: |
| Brightness of the original FLAIR image | 0.25 | 0.159 |
| Positive input-minus-reconstruction residual | 0.20 | 0.094 |

Dice measures the overlap between two regions, with 0 for no overlap and 1 for identical regions. For each patient, we summed intersection and mask areas over five sampled slices before calculating Dice. Each patient received equal weight. All eight test patients had some labelled abnormality in the sample. Fourteen of the forty test slices had positive outlines.

## Experiment

This pilot revisits the reconstruction idea using Mateusz Buda and colleagues' public TCGA lower-grade glioma dataset. The reference masks identify abnormal signal on FLAIR MRI and were approved by a board-certified radiologist. The image, mask and patient identifier are paired in that release. The original course experiment used a different dataset and architecture. The figures above apply only to this follow-up. [Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) · [Study](https://doi.org/10.1016/j.compbiomed.2019.05.002) · [Authors' implementation](https://github.com/mateuszbuda/brain-segmentation-pytorch)

1. Select 24 of the 110 patients by a deterministic hash order before inspecting masks. Use the first 12 patients to train, the next four to choose thresholds, and the final eight for testing. For each patient, sort slices by their numeric index and take positions at 10%, 30%, 50%, 70% and 90% of the series (zero-based, rounded down). The exact split and file digests are in [sample.csv](sample.csv).
2. Extract the FLAIR channel, downsample to 64 × 64 with bilinear interpolation, and divide intensities by 255. Train a dense VAE on the 60 training slices using only the input images. Use a 32-unit tanh hidden layer on each side of a two-dimensional Gaussian latent space. Optimize summed squared reconstruction error plus KL divergence with Adam for 50 epochs. Decode the posterior mean to obtain a deterministic reconstruction.
3. Score each pixel using either the positive part of the difference between input and reconstruction or the brightness of the original image. Upsample both score maps to the original mask resolution. Choose each method's threshold independently from 0.025 through 0.975 in steps of 0.025, maximizing mean patient Dice on the four validation patients. Ties use the lower threshold. Apply the frozen thresholds to the eight test patients.

The result suggests that reconstruction error alone was a weak localizer in this setup. Five slices per patient, eight test patients and one training run leave substantial uncertainty. Everyone in the dataset had a glioma diagnosis, so this experiment cannot estimate screening performance on healthy people. [Per-patient overlap counts and scores](results.json)

## Reproduce

Download and extract the dataset from its [original release](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). Point the script at the folder containing the individual `TCGA_*` case directories. The script checks the SHA-256 digest of every image and mask before using it. The hashes were independently compared with an [original-release manifest](https://github.com/kiselyovd/brain-mri-segmentation/blob/3c235a13016de21c390a44448818792217866710/reports/provenance/lgg-split-manifest.json) and all 240 files from the [public dataset mirror](https://github.com/ashishc628/kaggle_3m/tree/60bfe860217a655c064c6fbe6a1f8b2b7d2867c2) matched.

```sh
python -m pip install numpy==1.24.3 scipy==1.11.1 Pillow==10.0.1
python run.py /path/to/kaggle_3m --output reproduced.json
python -m unittest discover -p "test_*.py"
```

Run these commands in this directory using Python 3.11. The archived calculation used a single CPU math-library thread, set through `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The repository includes the sampling manifest, overlap counts and source code. MRI images and expert masks are distributed by the dataset authors under the terms listed on their release.
