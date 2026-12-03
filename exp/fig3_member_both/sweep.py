"""Sweep group capacity on the archived FISH2 GC34 member_both protocol."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def evaluate(k, data, reference):
    sys.path.insert(0, str(data / "gc34_factor_replay_20261203_01"))
    import study as s

    members = s.m10[:, :k]
    valid = members >= 0
    indices = members.clip(min=0)
    assert np.array_equal(members[:, 0], np.arange(s.n))
    assert (s.fold[indices] == s.fold[:, None])[valid].all()
    assert (s.body[indices] == s.body[:, None])[valid].all()
    assert (s.comp[indices] == s.comp[:, None])[valid].all()
    frequency = np.bincount(members[valid], minlength=s.n)
    weights = valid * frequency[indices].astype(float) ** -0.5
    weights /= weights.sum(axis=1, keepdims=True)
    features = np.empty_like(s.U)
    for start in range(0, s.n, 128):
        block = slice(start, start + 128)
        features[block] = (s.X[indices[block]] * weights[block, :, None]).sum(axis=1)

    raw = np.full((s.n, len(s.classes)), np.nan)
    for fold in range(5):
        for compartment in s.scopes:
            train, _, test = s.split(fold, compartment)
            assert not np.intersect1d(s.body[train], s.body[test]).size
            raw[test] = s.score(s.fit(features, train), s.X, test)
    assert np.isfinite(raw).all()
    scores, novelty = s.memberscore(raw, members, beta=-0.5)
    aggregate = s.bodies(np.arange(s.n), scores, np.sqrt(novelty)).loc[reference.index]
    meta = s.df.drop_duplicates("body_id").set_index("body_id").loc[reference.index]
    assert np.array_equal(meta.cell_type, reference.truth) and np.array_equal(meta.fold, reference.fold)
    predicted = s.classes[aggregate.to_numpy().argmax(axis=1)]
    if k == 6:
        np.testing.assert_array_equal(predicted, reference.member_both)
    print(f"K={k}: {(predicted == reference.truth).sum()}/{len(reference)}", flush=True)
    return k, predicted, valid.sum(axis=1).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(data / "gc34_k6_train_weights_20261203_01/neuron_predictions.csv").set_index("body_id")
    assert reference.index.is_unique and len(reference) == 257
    reference = reference.sort_index()
    single = pd.read_csv(data / "gc34_single_train_group_vote_20261203/neuron_oof.csv").set_index("body_id").loc[reference.index]
    assert reference.truth.equals(single.truth) and reference.fold.equals(single.fold)
    ks = list(range(1, 11))
    # Reproduce the historical K=6 calls before evaluating any other capacity.
    checks = [evaluate(6, data, reference)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(evaluate, k, data, reference) for k in ks if k != 6]
        checks.extend(job.result() for job in jobs)
    pred = reference[["truth", "fold"]].copy()
    summary, folds = [], []
    k6_ok = reference.member_both == reference.truth
    for k, predicted, size in sorted(checks):
        if k == 1:
            np.testing.assert_array_equal(predicted, single.single_center)
        pred[f"k{k}"] = predicted
        ok = predicted == pred.truth
        summary.append((k, size, len(ok), ok.sum(), ok.mean(), f1_score(pred.truth, predicted, average="macro"),
                        (ok & ~k6_ok).sum(), (~ok & k6_ok).sum()))
        for fold in range(5):
            sel = pred.fold == fold
            folds.append((k, fold, sel.sum(), ok[sel].sum(), ok[sel].mean()))
    metrics = pd.DataFrame(summary, columns=["k", "mean_members", "n", "correct", "accuracy", "macro_f1", "gain_vs_k6", "loss_vs_k6"])
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(folds, columns=["k", "fold", "n", "correct", "accuracy"]).to_csv(out / "by_fold.csv", index=False)
    pred.to_csv(out / "neuron_oof.csv")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5, 3.4), constrained_layout=True)
    ax = fig.subplots()
    ax.plot(metrics.k, metrics.accuracy * 100, marker="o", color="#24567c")
    ax.set(xticks=ks, xlabel="Maximum mitochondria per group (K)", ylabel="Neuron accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"member_both_k_sweep.{suffix}", dpi=200)
    helper = data / "gc34_factor_replay_20261203_01/study.py"
    manifest = dict(commit=subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip(),
                    data=str(data), output=str(out.resolve()), matched_split_seed="173 + fold", ks=ks,
                    historical_helper=str(helper), helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
                    verified=["K=6 member_both", "K=1 single_center"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
