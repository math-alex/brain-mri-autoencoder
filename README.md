# Brain MRI reconstruction with a variational autoencoder

**Could the parts of a brain MRI that an autoencoder reconstructs poorly help locate a tumour?** This Ontario Tech machine-learning course project tested that idea by training a model to reconstruct 240 × 240 grayscale images and plotting the differences. The original run recorded reconstruction losses and visual examples. A December 2026 follow-up compares the idea with expert outlines on a separate MRI collection.

Ontario Tech University, CSCI 4050U Machine Learning, Winter 2021. Archived by Mathieu Alexander Alvarez-Grekoff.

[Original 2021 notebook](archive/2021-course-notebook.ipynb) · [Runnable portfolio edition](brain_mri_vae.ipynb) · [Recorded five-epoch training history](training_history_2021.csv)

## What the experiment did

The first model compressed each MRI to two latent coordinates through a 512-unit dense layer. It reconstructed the image and displayed pixels where the input was brighter than the reconstruction. A second model trained only on normal-labelled images to explore what the decoder learned about normal anatomy. The working notebook credits François Chollet’s [Keras autoencoder tutorial](https://blog.keras.io/building-autoencoders-in-keras.html) for the architecture it adapted.

| Recorded 2021 run | Images | Pixel term in objective | Epoch 5 training | Epoch 5 validation | Final test |
| --- | ---: | --- | ---: | ---: | ---: |
| Tumour and normal labels | 3,762 | Squared error | 997.2116 | 880.7731 | 892.4172 |
| Normal labels only | 2,079 | Binary cross-entropy | 6847.5536 | 6711.8696 | — |

![Training and validation objectives across five epochs, shown separately for each loss function.](figures/training-history.svg)

Both objectives include a KL term. The first run reserved 1,129 images for testing and used 10% of the remaining 2,633 for validation. The second used its entire 624-image holdout for validation. Each row has its own objective scale. The archived test output reads **892.4172**; an old prose estimate next to that cell disagrees with the executed output.

These experiments used image-level labels and random image splits. Patient independence was unverified. The class notebook reported no tumour-boundary measurements, detection accuracy or clinically validated performance. A lower reconstruction loss can coexist with a difference map that highlights normal structures.

## Follow-up against expert outlines (December 2026)

In a small, separately trained model, we compared bright reconstruction differences with a simple brightness threshold on lower-grade glioma MRI scans. Each method's threshold was chosen using four validation patients. On 40 sampled slices from eight other patients, the brightness baseline had higher mean overlap with the manual FLAIR abnormality outlines.

| Method | Mean patient Dice |
| --- | ---: |
| Reconstruction difference from the compact VAE | 0.094 |
| Image brightness alone | 0.159 |

Dice ranges from 0 (no overlap) to 1 (identical masks). The reconstruction differences missed all annotated pixels for four of the eight test patients. The result applies to this small sample and implementation. The original 2021 model weights were unavailable. This follow-up was implemented and run with OpenAI Codex in 2026. [Protocol, code, and case-level results](replication/README.md)

## Run the notebook

1. In a **Python 3.11** virtual environment, run `python -m pip install -r requirements.txt`.
2. Download and extract the [Brain Tumor dataset from Kaggle](https://www.kaggle.com/datasets/jakeshbohaju/brain-tumor) under `data/brain-tumor/`. You can set `BRAIN_MRI_DATA` to another local directory. The loader expects a `Brain Tumor.csv` or `Brain_Tumor.csv` file with `Image` and `Class` columns, plus the corresponding 240 × 240 JPEGs. Obtain the images from their source under its terms.
3. From the repository root, run `python -m jupyterlab brain_mri_vae.ipynb` and execute the cells in order. Allow several GB of RAM for the dense weights and in-memory arrays.

The portfolio edition preserves the historical architecture, objective functions, unusual noise scaling, five epochs and batch size of 32. It adds a fixed seed, consolidates duplicate cells and sets up paths consistently. The original split and weights were never saved in the working notebook, so a new run can give different numbers.

## Evaluating the idea

The portfolio edition includes a separately labelled extension to rank held-out images by their strongest reconstruction differences. It computes image-level ROC AUC and average precision when run. No 2021 results are claimed for that extension. Testing **where** a tumour lies requires images with corresponding expert masks, a threshold chosen on validation patients and independent test patients. The [mask evaluation guide](evaluation/README.md) describes the scoring procedure.

## Provenance

This was a 2021 CSCI 4050U team project at Ontario Tech University. Mathieu Alexander Alvarez-Grekoff maintains this portfolio archive. The source comes from the course working notebook last edited May 4, 2021 and does not attribute individual notebook cells to contributors. The archived modelling code and narrative are preserved, including draft observations and coding errors. The publication copy omits account setup, private notebook metadata and embedded data or images. The CSV contains the numbers from the saved training logs.
