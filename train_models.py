#!/usr/bin/env python3
"""Train the Random Forest models of the paper from the data in data/.

Two model files are written:

  image-gs-predictor.pkl  all 6,564 corpus images, PSNR targets 25-38 dB, with and
                          without the pilot feature. Used by predict.py by default.
  paper-e2e.pkl           the models of the end-to-end experiments of the paper:
                          trained without the 51 test images listed in data/exclude.json,
                          targets 30 and 35 dB, plus the 98%-label step regressor of the
                          ablation.

Data (one entry per corpus image, from 52,512 Image-GS runs on DTD, DIV2K and Kodak):
  data/train_n.json         10 image features and the PSNR reached at each N of the grid
  data/train_iter.npz       per run: features, N, step at 95% / 98% of the loss decrease
  data/pilot_table.json.gz  pilot PSNR per image (N=1000, 400 steps, as in predict.py)
  data/exclude.json         test images of the end-to-end experiments

Hyperparameters: classifiers RandomForestClassifier(300 trees, depth 15, min 3 per leaf),
step regressors RandomForestRegressor(300 trees, depth 15, min 5 per leaf), random_state 42.
Results are bit-identical only with the pinned versions of requirements.txt on x86-64.

usage: python train_models.py [--out DIR]
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

DATA = Path(__file__).resolve().parent / "data"
GRID = [250, 500, 1000, 2000, 5000, 10000, 20000, 40000]
ALL_TARGETS = [25, 28, 30, 32, 35, 38]
PAPER_TARGETS = [30, 35]
CLF = dict(n_estimators=300, max_depth=15, min_samples_leaf=3, random_state=42, n_jobs=-1)
REG = dict(n_estimators=300, max_depth=15, min_samples_leaf=5, random_state=42, n_jobs=-1)


def smallest_n(curve, target):
    """Label: smallest N of the grid whose PSNR reaches the target, else the largest N."""
    for n in sorted(curve):
        if curve[n] >= target:
            return n
    return max(curve)


def build(targets, exclude, step_labels):
    rows = json.loads((DATA / "train_n.json").read_text())
    pilot = {k: float(v) for k, v in json.loads(gzip.decompress((DATA / "pilot_table.json.gz").read_bytes())).items()}
    train = [r for r in rows if r["name"] not in exclude]
    curves = {r["name"]: {int(k): min(float(v), 60.0) for k, v in r["curve"].items()} for r in train}
    X = np.array([r["features"] for r in train], dtype=float)
    Xp = np.column_stack([X, [pilot[r["name"]] for r in train]])

    models = {"n_models": {}}
    for t in targets:
        y = np.array([smallest_n(curves[r["name"]], t) for r in train])
        models["n_models"][f"B_{t}dB_no_pilot"] = RandomForestClassifier(**CLF).fit(X, y)
        models["n_models"][f"B_{t}dB_pilot"] = RandomForestClassifier(**CLF).fit(Xp, y)

    it = np.load(DATA / "train_iter.npz")
    keep = ~np.isin(it["names"], list(exclude))
    Xi = np.column_stack([it["X"][keep], it["n"][keep]])
    Xip = np.column_stack([Xi, [pilot[n] for n in it["names"][keep]]])
    models["iter_np95"] = RandomForestRegressor(**REG).fit(Xi, it["y95"][keep])
    models["iter_p95"] = RandomForestRegressor(**REG).fit(Xip, it["y95"][keep])
    if "p98" in step_labels:
        models["iter_p98"] = RandomForestRegressor(**REG).fit(Xip, it["y98"][keep])
    models["meta"] = {"version": "v2", "n_train_images": len(train), "n_iter_runs": int(keep.sum()),
                      "targets_db": targets, "excluded": sorted(exclude), "clf": CLF, "reg": REG,
                      "pilot": "N=1000, 400 steps", "grid": GRID}
    return models


def paper_fingerprint(models):
    """Predictions on the excluded test images, as checked on every GPU host of the paper."""
    rows = json.loads((DATA / "train_n.json").read_text())
    exclude = set(json.loads((DATA / "exclude.json").read_text()))
    pilot = {k: float(v) for k, v in json.loads(gzip.decompress((DATA / "pilot_table.json.gz").read_bytes())).items()}
    held = [r for r in rows if r["name"] in exclude]
    Xh = np.array([r["features"] for r in held], dtype=float)
    Xhp = np.column_stack([Xh, [pilot[r["name"]] for r in held]])
    fp = {}
    for t in PAPER_TARGETS:
        fp[f"np{t}"] = models["n_models"][f"B_{t}dB_no_pilot"].predict(Xh).tolist()
        fp[f"p{t}"] = models["n_models"][f"B_{t}dB_pilot"].predict(Xhp).tolist()
    fp["it"] = [round(float(v), 3) for v in models["iter_p98"].predict(
        np.column_stack([Xhp[:, :10], np.full(len(Xh), 5000), Xhp[:, 10]]))]
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=str(Path(__file__).resolve().parent))
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    exclude = set(json.loads((DATA / "exclude.json").read_text()))
    paper = build(PAPER_TARGETS, exclude, {"p98"})
    print(f"paper-e2e.pkl fingerprint: {paper_fingerprint(paper)}")
    joblib.dump(paper, out / "paper-e2e.pkl", compress=3)

    full = build(ALL_TARGETS, set(), set())
    joblib.dump(full, out / "image-gs-predictor.pkl", compress=3)
    for name in ("paper-e2e.pkl", "image-gs-predictor.pkl"):
        f = out / name
        print(f"{name}: {f.stat().st_size / 1e6:.0f} MB, sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
