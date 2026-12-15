"""Extract HaluEval prefix activations, fit layer-wise probes, and evaluate held-out rows."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from probes import APP_DIR, DEFAULT_BUNDLE, HIDDEN_SIZE, N_LAYERS, SCHEMA, ProbeBank


GRID = (1, 2, 4, 8, 16, 32, 64, 128)
SPLITS = ("train", "val", "test")
# Week 6 loads the FIRST Week 5 logreg_cv C for each HaluEval/model/layer
# from week5_per_seed.csv. These are the Qwen rows in the supplied Week 5 ZIP.
# The same notebook uses C=0.01 for layers without a prior sweep result.
ARCHIVED_C = {4: 0.0001, 8: 0.001, 12: 0.001, 16: 0.001,
              20: 0.001, 24: 0.0001, 28: 0.001}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write(path, writer):
    """Write then replace on the same filesystem; interrupted writes are never checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as f:
        temp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def default_dataset():
    options = [APP_DIR / "data" / "labeled_dataset_v1.csv", APP_DIR / "data" / "halueval.csv",
               APP_DIR.parent / "Tanu Singh" / "WEEK_4" / "labeled_dataset_v1.csv"]
    return next((p for p in options if p.exists()), options[0])


def select_rows(path, sizes, seed):
    """Keep the original held-out splits. Sampling is deterministic and nested by size."""
    groups = {(s, y): [] for s in SPLITS for y in ("0", "1")}
    seen_ids, question_split = set(), {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset_name"] != "halueval" or not row["answer"].strip():
                continue
            eid, split, label = row["example_id"], row["split"], row["label"]
            if eid in seen_ids or (split, label) not in groups:
                raise ValueError(f"Duplicate ID or unknown split/label for {eid}")
            normalized = " ".join(row["question"].casefold().split())
            if not normalized or question_split.setdefault(normalized, split) != split:
                raise ValueError(f"Empty question or question appearing in multiple splits: {eid}")
            if row.get("source", "teacher_forced") != "teacher_forced":
                raise ValueError(f"Unexpected HaluEval answer source for {eid}")
            seen_ids.add(eid)
            groups[split, label].append(row)
    selected = []
    for split, size in zip(SPLITS, sizes):
        if size == 1 or size < 0:
            raise ValueError("Per-split size must be at least two, or zero for all original rows.")
        for label in ("0", "1"):
            rows = sorted(groups[split, label], key=lambda r: digest([seed, r["example_id"]]))
            limit = len(rows) if size == 0 else size // 2 + int(label == "1") * (size % 2)
            if not 0 < limit <= len(rows):
                raise ValueError(f"{split} has {len(rows)} class-{label} rows, requested {limit}. "
                                 "Use size 0 for the entire original split.")
            selected.extend(rows[:limit])
    return selected


def feature_ok(path, shape):
    if not path.exists():
        return False
    try:
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        return a.shape == shape and a.dtype == np.float16 and np.isfinite(a).all()
    except (ValueError, OSError, EOFError):
        return False


def cache_features(engine, rows, prefixes, directory, batch_size):
    feature_protocol = {"model": engine.provenance, "prefixes": prefixes,
                        "cache": "week6-fp16-prefix-means-v1"}
    directory = directory / "features" / digest(feature_protocol)
    # Hash input text, including whitespace. IDs alone cannot verify an edited dataset.
    paths = [directory / (digest([r["question"], r["answer"]]) + ".npy") for r in rows]
    shape = (len(prefixes), N_LAYERS, HIDDEN_SIZE)
    missing = [i for i, p in enumerate(paths) if not feature_ok(p, shape)]
    print(f"Activation checkpoints: {len(rows)-len(missing)}/{len(rows)} reusable.", flush=True)
    for start in range(0, len(missing), batch_size):
        ids = missing[start:start + batch_size]
        texts = [(rows[i]["question"], rows[i]["answer"]) for i in ids]
        batch = np.asarray(engine.extract_batch(texts, prefixes))
        if batch.shape != (len(ids), *shape):
            raise ValueError(f"Extraction produced unexpected shape {batch.shape}.")
        for i, features in zip(ids, batch):
            a = features.astype(np.float16)
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite activation on {rows[i]['example_id']}.")
            atomic_write(paths[i], lambda f: np.save(f, a, allow_pickle=False))
        print(f"Extracted {len(rows)-len(missing)+start+len(ids)}/{len(rows)} examples.", flush=True)
    return paths, feature_protocol


def heldout_interval(labels, scores, seed):
    """Stratified percentile bootstrap of the ranking of a fixed fitted probe."""
    positives = scores[labels == 1, None]
    negatives = scores[labels == 0]
    wins = (positives > negatives).astype(np.float32) + 0.5 * (positives == negatives)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(1000):
        a = rng.integers(0, len(positives), len(positives))
        b = rng.integers(0, len(negatives), len(negatives))
        boot.append(wins[np.ix_(a, b)].mean())
    return np.percentile(boot, [2.5, 97.5]).tolist()


def fit_prefix(paths, ki, k, rows, seed):
    # Read one prefix at a time. On the complete dataset the feature bank is
    # several GB. A single prefix occupies <400 MB in float16.
    x = np.empty((len(rows), N_LAYERS, HIDDEN_SIZE), dtype=np.float16)
    for i, path in enumerate(paths):
        x[i] = np.load(path, allow_pickle=False, mmap_mode="r")[ki]
    y = np.array([int(r["label"]) for r in rows])
    tr, va, te = [np.array([r["split"] == s for r in rows]) for s in SPLITS]
    coefs, biases, layer_metrics = [], [], []
    for li in range(N_LAYERS):
        layer = x[:, li].astype(np.float32)
        sc = StandardScaler().fit(layer[tr])
        lr = LogisticRegression(C=ARCHIVED_C.get(li+1, 0.01), class_weight="balanced",
                                max_iter=300, solver="lbfgs")
        lr.fit(sc.transform(layer[tr]), y[tr])
        if lr.classes_.tolist() != [0, 1]:
            raise ValueError("Training requires both hallucinated (0) and true (1) examples.")
        # Fold the scaler into the affine transform. Persist only portable numerical arrays.
        w = lr.coef_[0] / sc.scale_
        b = lr.intercept_[0] - w @ sc.mean_
        packed = layer @ w + b
        original = lr.decision_function(sc.transform(layer))
        np.testing.assert_allclose(packed, original, rtol=1e-4, atol=1e-4)
        coefs.append(w)
        biases.append(b)
        layer_metrics.append({
            "layer": li+1, "C": lr.C,
            "val_auroc": float(roc_auc_score(1-y[va], -packed[va])),
            "test_auroc": float(roc_auc_score(1-y[te], -packed[te])),
            "test_balanced_accuracy": float(balanced_accuracy_score(1-y[te], packed[te] <= 0)),
        })
    best = max(layer_metrics, key=lambda m: m["val_auroc"])
    li = best["layer"] - 1
    selected_test_scores = -(x[te, li, :] @ coefs[li] + biases[li])
    metrics = {"selected_layer": best["layer"], "val_auroc": best["val_auroc"],
               "test_auroc": best["test_auroc"], "test_balanced_accuracy": best["test_balanced_accuracy"],
               "test_auroc_ci95": heldout_interval(1-y[te], selected_test_scores, seed),
               "layers": layer_metrics}
    print(f"k={k}: fitted all 28 layers, validation selected layer {best['layer']}.", flush=True)
    return np.stack(coefs), np.array(biases), metrics


def question_only_control(rows, seed):
    """Question wording control on exactly the same training and held-out IDs."""
    groups = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    train_rows = groups["train"]
    x = vectorizer.fit_transform(r["question"] for r in train_rows)
    control = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300)
    control.fit(x, [int(r["label"]) for r in train_rows])
    scores = {}
    for split in ("val", "test"):
        part = groups[split]
        y = np.array([1-int(r["label"]) for r in part])
        risk = -control.decision_function(vectorizer.transform(r["question"] for r in part))
        scores[f"{split}_auroc"] = float(roc_auc_score(y, risk))
        if split == "test":
            scores["test_auroc_ci95"] = heldout_interval(y, risk, seed)
    return scores


def train(args):
    from engine import QwenEngine

    prefixes = tuple(args.prefixes)
    if not prefixes or prefixes[0] != 1 or tuple(k for k in GRID if k in prefixes) != prefixes:
        raise ValueError(f"Use an increasing subset of {GRID} starting at 1.")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")
    sizes = [args.train_size, args.val_size, args.test_size]
    rows = select_rows(args.data, sizes, args.seed)
    counts = {s: dict(Counter(r["label"] for r in rows if r["split"] == s)) for s in SPLITS}
    print(f"HaluEval counts by split and original label: {counts}", flush=True)
    engine = QwenEngine(device=args.device, model_dir=args.model_dir)
    provenance = dict(engine.provenance)
    cache_dir = args.cache_dir or args.output_dir / "checkpoints"
    paths, protocol = cache_features(engine, rows, prefixes, cache_dir, args.batch_size)
    del engine
    sample = [(r["example_id"], r["split"], r["label"], p.stem) for r, p in zip(rows, paths)]
    identity = digest({"sklearn": sklearn.__version__, "protocol": protocol, "sample": sample,
                       "fit_method": "week6-balanced-lbfgs-v2", "archived_C": ARCHIVED_C})
    fit_dir = cache_dir / "fits" / identity
    coefficients, intercepts, metrics = [], [], {}
    with threadpool_limits(limits=1):
        for ki, k in enumerate(prefixes):
            fit_path = fit_dir / f"k{k}.npz"
            if fit_path.exists():
                with np.load(fit_path, allow_pickle=False) as f:
                    coef, bias, entry = f["coef"], f["bias"], json.loads(f["metrics"].item())
                print(f"k={k}: restored fitted probes.", flush=True)
            else:
                coef, bias, entry = fit_prefix(paths, ki, k, rows, args.seed)
                atomic_write(fit_path, lambda f: np.savez_compressed(
                    f, coef=coef, bias=bias, metrics=json.dumps(entry, allow_nan=False)))
            coefficients.append(coef)
            intercepts.append(bias)
            metrics[str(k)] = entry
    meta = {
        **provenance, "schema": SCHEMA, "dataset": "HaluEval", "seed": args.seed,
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "prefixes": list(prefixes), "layers": list(range(1, N_LAYERS + 1)),
        "labels": {"0": "hallucinated", "1": "true"}, "counts": counts,
        "sampling": "Class-balanced within each requested split; size 0 retains the complete original split.",
        "interval_method": "95% percentile interval, 1000 within-class held-out bootstrap samples; fixed fit and validation-selected layer.",
        "requested_sizes": sizes, "metrics": metrics, "training_fingerprint": identity,
        "question_only_tfidf": question_only_control(rows, args.seed),
        "example_ids": {s: [r["example_id"] for r in rows if r["split"] == s] for s in SPLITS},
        "score": "Uncalibrated sigmoid of negated truth-label logistic regression decision function.",
        "feature_protocol": protocol, "sklearn_version": sklearn.__version__,
    }
    bank = ProbeBank(np.stack(coefficients), np.stack(intercepts), meta)
    dest = args.output_dir / "probes.npz"
    atomic_write(dest, lambda f: np.savez_compressed(
        f, coefficients=bank._coefficients, intercepts=bank._intercepts,
        metadata=json.dumps(meta, allow_nan=False)))
    loaded = ProbeBank.load(dest)
    for ki, k in enumerate(prefixes):
        feature = np.load(paths[0], allow_pickle=False, mmap_mode="r")[ki]
        np.testing.assert_array_equal(loaded.score(k, feature), bank.score(k, feature))
    print(f"Saved and verified {len(prefixes)*N_LAYERS} trained probes: {dest}", flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=default_dataset())
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_BUNDLE.parent)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--train-size", type=int, default=64)
    ap.add_argument("--val-size", type=int, default=24)
    ap.add_argument("--test-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefixes", nargs="+", type=int, default=list(GRID))
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-dir", type=Path)
    return ap


if __name__ == "__main__":
    train(parser().parse_args())
