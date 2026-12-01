"""Small, patient-separated reconstruction experiment on public TCGA-LGG images."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit


SIDE = 64
SEED = 20261201
THRESHOLDS = np.arange(1, 40) / 40
HERE = Path(__file__).resolve().parent


def read_split(root, rows, split):
    images, masks, patients = [], [], []
    for row in rows:
        if row["split"] != split:
            continue
        image_path, mask_path = root / row["image"], root / row["mask"]
        for path, key in [(image_path, "image_sha256"), (mask_path, "mask_sha256")]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError(f"Unexpected file content: {path.name}")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != (256, 256) or mask.size != image.size or image.mode != "RGB":
                raise ValueError(f"Unexpected image or mask layout: {image_path.name}")
            # Dataset ordering is pre-contrast, FLAIR, post-contrast.
            flair = image.getchannel(1).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
            images.append(np.asarray(flair, dtype=np.float64).ravel() / 255.0)
            raw_mask = np.asarray(mask)
            if raw_mask.ndim != 2 or not np.isin(raw_mask, [0, 1, 255]).all():
                raise ValueError(f"Expected a binary reference mask: {mask_path.name}")
            masks.append(raw_mask != 0)
        patients.append(row["patient"])
    return np.stack(images), np.stack(masks), np.asarray(patients)


def init_params(rng, pixels, hidden=32, latent=2):
    params = {}
    for key, n_in, n_out in [
        ("encoder", pixels, hidden), ("mean", hidden, latent),
        ("logvar", hidden, latent), ("decoder", latent, hidden),
        ("output", hidden, pixels),
    ]:
        bound = np.sqrt(6 / (n_in + n_out))
        params[key] = rng.uniform(-bound, bound, size=(n_in, n_out))
        params[key + "_b"] = np.zeros(n_out)
    return params


def affine(x, p, name):
    return x @ p[name] + p[name + "_b"]


def loss_and_grad(x, p, eps):
    encoded = np.tanh(affine(x, p, "encoder"))
    mu = affine(encoded, p, "mean")
    logvar = affine(encoded, p, "logvar")
    sigma = np.exp(0.5 * logvar)
    z = mu + sigma * eps
    decoded = np.tanh(affine(z, p, "decoder"))
    recon = expit(affine(decoded, p, "output"))
    error = recon - x
    loss = np.mean(np.sum(error**2, axis=1) +
                   0.5 * np.sum(mu**2 + np.exp(logvar) - 1 - logvar, axis=1))
    grad = {}

    def backward(name, inputs, delta):
        grad[name] = inputs.T @ delta
        grad[name + "_b"] = delta.sum(axis=0)
        return delta @ p[name].T

    d_out = 2 * error * recon * (1 - recon) / len(x)
    d_hidden = backward("output", decoded, d_out)
    d_z = backward("decoder", z, d_hidden * (1 - decoded**2))
    d_encoded = backward("mean", encoded, d_z + mu / len(x))
    d_logvar = 0.5 * (d_z * eps * sigma + np.expm1(logvar) / len(x))
    d_encoded += backward("logvar", encoded, d_logvar)
    backward("encoder", x, d_encoded * (1 - encoded**2))
    return loss, grad


def fit(train):
    rng = np.random.default_rng(SEED)
    p = init_params(rng, train.shape[1])
    first = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    for _ in range(50):
        for ix in np.array_split(rng.permutation(len(train)), 6):
            step += 1
            _, gradients = loss_and_grad(train[ix], p, rng.standard_normal((len(ix), 2)))
            for k, g in gradients.items():
                first[k] = 0.9 * first[k] + 0.1 * g
                second[k] = 0.999 * second[k] + 0.001 * g**2
                m, v = first[k] / (1 - 0.9**step), second[k] / (1 - 0.999**step)
                p[k] -= 0.001 * m / (np.sqrt(v) + 1e-8)
    return p


def score_maps(images, p):
    mu = affine(np.tanh(affine(images, p, "encoder")), p, "mean")
    recon = expit(affine(np.tanh(affine(mu, p, "decoder")), p, "output"))
    maps = {"residual": np.maximum(images - recon, 0), "intensity": images}
    return {
        name: np.stack([
            np.asarray(Image.fromarray(im.reshape(SIDE, SIDE).astype("float32"))
                       .resize((256, 256), Image.Resampling.BILINEAR))
            for im in scores
        ])
        for name, scores in maps.items()
    }


def score_masks(scores, truth, patients, threshold):
    predictions = scores >= threshold
    results = []
    for patient in np.unique(patients):
        subset = patients == patient
        pred, ref = predictions[subset], truth[subset]
        n_pred, n_ref = int(pred.sum()), int(ref.sum())
        hits = int((pred & ref).sum())
        results.append({"patient": str(patient), "reference_pixels": n_ref,
                        "predicted_pixels": n_pred, "intersection_pixels": hits,
                        "dice": 2 * hits / (n_pred + n_ref) if n_pred + n_ref else None})
    # Report positive-reference patients for Dice. Report empty-reference cases separately.
    positives = [entry["dice"] for entry in results if entry["reference_pixels"] > 0]
    if not positives:
        raise ValueError("No reference-positive patients in this split")
    return float(np.mean(positives)), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Folder containing the 110 TCGA case folders")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    with (HERE / "sample.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {s: {r["patient"] for r in rows if r["split"] == s}
           for s in ("train", "validation", "test")}
    assert [len(ids[s]) for s in ids] == [12, 4, 8] and len(set.union(*ids.values())) == 24
    x_train, _, _ = read_split(args.data, rows, "train")
    p = fit(x_train)
    x_val, y_val, p_val = read_split(args.data, rows, "validation")
    thresholds = {}
    for name, scores in score_maps(x_val, p).items():
        values = [score_masks(scores, y_val, p_val, t)[0] for t in THRESHOLDS]
        thresholds[name] = float(THRESHOLDS[np.argmax(values)])
    x_test, y_test, p_test = read_split(args.data, rows, "test")
    report = {}
    for name, scores in score_maps(x_test, p).items():
        dice, cases = score_masks(scores, y_test, p_test, thresholds[name])
        report[name] = {"threshold": thresholds[name], "mean_patient_dice": dice,
                        "positive_slices": int(y_test.any(axis=(1, 2)).sum()), "cases": cases}
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
