# Evaluate tumour outline overlap

This evaluator compares a predicted tumour mask with a manually delineated mask for the same MRI slice. The original course dataset supplies a yes/no label per image. It has no verified slice-to-outline mapping. The 2021 notebook therefore has no reported Dice score.

## Prepare the comparison

1. Choose scans with corresponding expert outlines. One option is the [lower-grade glioma MRI dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), which contains manual FLAIR abnormality masks. Using that dataset is a new evaluation on a different collection.
2. Separate patients before model fitting, threshold selection and final evaluation. If evaluating an existing checkpoint, check for overlap with the training set. Fix preprocessing, the residual definition, and the threshold on validation patients before examining test labels.
3. Export both masks for each held-out slice as single-channel, grayscale PNGs. Use 0 for background and 1 or 255 for foreground. Align them to the same scan, orientation, field of view, and grid. When converting labels between grids, use nearest-neighbour interpolation. Equal pixel dimensions alone cannot establish anatomical alignment.
4. Include all slices from every selected test patient and record the pairs in a UTF-8 CSV. Use anonymous identifiers. File paths can be relative to the CSV.

```csv
patient_id,slice_id,prediction,reference
case01,003,predictions/case01-003.png,references/case01-003.png
case01,004,predictions/case01-004.png,references/case01-004.png
```

## Run

```sh
python -m pip install Pillow
python evaluation/score_masks.py pairs.csv > overlap.json
python -m unittest discover -s evaluation -p "test_*.py"
```

For each patient, pixels are pooled over slices. Dice is twice the overlap divided by the total predicted and reference foreground. The main summary gives equal weight to each patient with at least one reference-positive pixel. A prediction that misses all of a positive patient’s tumour scores zero. For patients without any annotated tumour, the evaluator separately counts how many had a false-positive prediction. A patient with both masks empty has an undefined Dice (`null`). The JSON includes per-patient pixel counts for independent verification.

Test fixtures are synthetic and exercise the scorer only. To report results from a new experiment, identify the model checkpoint or training run, the test cohort, the mask definition, the threshold and a suitable baseline. Keep licensed images and identifiable patient records out of the repository.
