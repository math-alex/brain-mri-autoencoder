"""Score aligned binary PNG masks from a CSV manifest, pooling slices by patient."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image, ImageChops


FIELDS = ("patient_id", "slice_id", "prediction", "reference")


def read_mask(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("1", "L") or image.n_frames != 1:
            raise ValueError(f"{path}: expected a single, grayscale binary PNG")
        gray = image.convert("L")
        levels = {value for _, value in gray.getcolors()}
        if not (levels <= {0, 1} or levels <= {0, 255}):
            raise ValueError(f"{path}: expected background 0 and foreground 1 or 255")
        return gray.point(lambda value: 255 if value else 0)


def compare_pair(prediction_path, reference_path):
    prediction = read_mask(prediction_path)
    reference = read_mask(reference_path)
    if prediction.size != reference.size:
        raise ValueError(f"mask dimensions differ: {prediction.size} vs {reference.size}")
    intersection = ImageChops.darker(prediction, reference).histogram()[255]
    return prediction.histogram()[255], reference.histogram()[255], intersection


def score(manifest):
    manifest = Path(manifest)
    totals = defaultdict(lambda: {"slices": 0, "predicted_pixels": 0,
                                 "reference_pixels": 0, "overlap_pixels": 0})
    seen_ids = set()
    seen_references = set()
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames is None or not set(FIELDS).issubset(rows.fieldnames):
            raise ValueError("manifest requires columns " + ", ".join(FIELDS))
        for row in rows:
            if any(not (row[key] or "").strip() for key in FIELDS):
                raise ValueError(f"line {rows.line_num}: missing field value")
            patient, slice_id, prediction, reference = (row[key].strip() for key in FIELDS)
            ref_path = (manifest.parent / reference).resolve()
            pred_path = (manifest.parent / prediction).resolve()
            if (patient, slice_id) in seen_ids or ref_path in seen_references:
                raise ValueError(f"line {rows.line_num}: repeated slice or reference")
            if pred_path == ref_path:
                raise ValueError(f"line {rows.line_num}: prediction and reference are the same file")
            seen_ids.add((patient, slice_id))
            seen_references.add(ref_path)
            try:
                predicted, expected, overlap = compare_pair(pred_path, ref_path)
            except (OSError, ValueError) as exc:
                raise ValueError(f"line {rows.line_num} ({patient}, {slice_id}): {exc}") from exc
            patient_counts = totals[patient]
            patient_counts["slices"] += 1
            patient_counts["predicted_pixels"] += predicted
            patient_counts["reference_pixels"] += expected
            patient_counts["overlap_pixels"] += overlap

    if not totals:
        raise ValueError("manifest contains no mask pairs")
    positive_dice = []
    negative_patients = negative_with_prediction = 0
    for counts in totals.values():
        predicted = counts["predicted_pixels"]
        expected = counts["reference_pixels"]
        denominator = predicted + expected
        counts["dice"] = 2 * counts["overlap_pixels"] / denominator if denominator else None
        if expected:
            positive_dice.append(counts["dice"])
        else:
            negative_patients += 1
            negative_with_prediction += int(predicted > 0)

    return {
        "patients": len(totals),
        "slices": len(seen_ids),
        "reference_positive_patients": len(positive_dice),
        "mean_dice_on_reference_positive_patients": mean(positive_dice) if positive_dice else None,
        "reference_negative_patients": negative_patients,
        "reference_negative_patients_with_any_prediction": negative_with_prediction,
        "by_patient": dict(sorted(totals.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        result = score(args.manifest)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Mask evaluation failed: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
