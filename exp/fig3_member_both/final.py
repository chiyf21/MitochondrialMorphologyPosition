"""Reproduce Fig3 GC34 K=6 member_both from archived embeddings and membership arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix, diags
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def group_operators(members, frame):
    n = len(frame)
    assert members.shape == (n, 6)
    np.testing.assert_array_equal(members[:, 0], np.arange(n))
    row, slot = np.where(members >= 0)
    col = members[row, slot]
    body = frame.body_id.to_numpy()
    np.testing.assert_array_equal(body[row], body[col])
    h = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    assert h.data.max() == 1 and frame.groupby("body_id").fold.nunique().max() == 1
    freq = np.asarray(h.sum(axis=0)).ravel()
    def normalized(mat):
        return diags(1 / np.asarray(mat.sum(axis=1)).ravel()) @ mat
    w = normalized(h @ diags(freq ** -0.5))
    novelty = np.sqrt(w @ (1 / freq))
    cover = normalized(h.T @ diags(novelty))
    return w, novelty, cover


def fitted_scores(x, groups, train, test, y):
    scaler = StandardScaler().fit(groups[train])
    model = LogisticRegression(C=1, class_weight="balanced", max_iter=3000)
    model.fit(scaler.transform(groups[train]), y[train])
    assert model.n_iter_.max() < 3000
    inputs = scaler.transform(x[test])
    if len(model.classes_) == 2:
        return model.decision_function(inputs)
    return model.predict_log_proba(inputs)


def celltype(frame, x, members, classes):
    y = np.searchsorted(classes, frame.cell_type.to_numpy())
    assert (classes[y] == frame.cell_type).all()
    # Match the archived float32 fit including its member-order summation.
    valid = members >= 0
    indices = members.clip(min=0)
    freq = np.bincount(members[valid], minlength=len(frame))[indices].astype(float)
    weights = valid * freq ** -0.5
    weights /= weights.sum(axis=1, keepdims=True)
    novelty = np.sqrt((weights / freq).sum(axis=1))
    train_x = np.empty_like(x)
    for start in range(0, len(frame), 128):
        block = slice(start, start + 128)
        train_x[block] = (x[indices[block]] * weights[block, :, None]).sum(axis=1)
    scores = np.full((len(frame), len(classes)), np.nan)
    for fold in range(5):
        for side in ("axon", "dendrite"):
            eligible = (frame.compartment == side) & (frame.fold != fold)
            bodies = frame.loc[eligible, ["body_id", "cell_type"]].drop_duplicates().sort_values("body_id")
            splitter = StratifiedKFold(4, shuffle=True, random_state=173 + fold)
            train_bodies, _ = next(splitter.split(bodies, bodies.cell_type))
            train = eligible & frame.body_id.isin(bodies.body_id.iloc[train_bodies])
            test = (frame.compartment == side) & (frame.fold == fold)
            scores[test] = fitted_scores(x, train_x, train, test, y)
    assert np.isfinite(scores).all()
    score = pd.DataFrame((scores[indices] * weights[:, :, None]).sum(axis=1), columns=classes)
    g = pd.Series(novelty)
    g /= g.groupby([frame.body_id, frame.compartment]).transform("mean")
    means = score.mul(g, axis=0).groupby(frame.body_id).mean()
    meta = frame.groupby("body_id").agg(truth=("cell_type", "first"), fold=("fold", "first"), n_mito=("record_id", "size"))
    meta["prediction"] = means.idxmax(axis=1)
    return meta.join(means.add_prefix("log_score_")).query("n_mito >= 5")


def compartments(frame, x, w, novelty, cover, scope_ref):
    y = (frame.compartment == "axon").to_numpy().astype(int)
    train_x = np.asarray(w @ x, dtype=np.float32)
    raw = np.full(len(frame), np.nan)
    for fold in range(5):
        test = frame.fold == fold
        raw[test] = fitted_scores(x, train_x, ~test, test, y)
    assert np.isfinite(raw).all()
    group_score = w @ raw
    mito_score = cover @ group_score
    pred = frame[["record_id", "body_id", "compartment", "fold"]].rename(columns={"compartment": "truth"}).copy()
    label = lambda score: np.where(score > 0, "axon", "dendrite")
    pred["prediction"] = label(mito_score)
    pred["score"] = mito_score
    pred["group_predict_center"] = label(group_score)
    groups = pred.assign(weight=novelty, weighted=novelty * group_score).groupby(["body_id", "truth"])
    scope = groups.agg(weight=("weight", "sum"), weighted=("weighted", "sum"), via_mito_score=("score", "mean"),
                       n_mito=("score", "size"), fold=("fold", "first")).loc[scope_ref.index].copy()
    np.testing.assert_array_equal(scope.n_mito, scope_ref.n_mito)
    scope["direct_score"] = scope.pop("weighted") / scope.pop("weight")
    scope["prediction"] = label(scope.direct_score)
    scope["via_mito_prediction"] = label(scope.via_mito_score)
    return pred.set_index("record_id"), scope.reset_index()


def write_matrix(out, name, table, labels):
    matrix = pd.DataFrame(confusion_matrix(table.truth, table.prediction, labels=labels), index=labels, columns=labels)
    fractions = matrix.div(matrix.sum(axis=1), axis=0)
    for suffix, data in [("counts", matrix), ("row_fraction", fractions)]:
        data.rename_axis("true_label").to_csv(out / f"{name}_{suffix}.csv")
    fig, ax = plt.subplots(figsize=(5.2, 5.2), layout="constrained")
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels)
    ax.tick_params(labelsize=15 if len(labels) > 2 else 22)
    if len(labels) > 2:
        plt.setp(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    ok = (table.truth == table.prediction)
    return dict(endpoint=name, n=len(ok), correct=int(ok.sum()), accuracy=ok.mean(),
                macro_f1=f1_score(table.truth, table.prediction, average="macro"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = d / "gc34_k6_mean_lr_baseline_20261203"
    joint = d / "gc34_joint_task_k6_weights_20261203_01"
    files = [base / f for f in ("cohort.csv","instance_features.npy","classes.txt","groups.npz")]
    files += [joint / "members.npy", d / "gc34_direct_compartment_20261203_01/group_predictions.csv"]
    frame = pd.read_csv(files[0])
    x = np.load(files[1], mmap_mode="r")
    classes = np.array(files[2].read_text().split())
    assert x.shape == (len(frame),1536) and frame.record_id.is_unique
    assert set(frame.compartment.unique()) == {"axon", "dendrite"}
    m1 = np.load(files[3])["rows"]
    m2 = np.load(files[4])
    side = frame.compartment.to_numpy()
    mixed = lambda m: np.any((m>=0) & (side[m.clip(min=0)] != side[:,None]), axis=1).sum()
    assert mixed(m1) == 0
    group_operators(m1, frame)
    cell = celltype(frame, x, m1, classes)
    archive = pd.read_csv(d / "gc34_k6_train_weights_20261203_01/neuron_predictions.csv").set_index("body_id").sort_index()
    assert cell.index.equals(archive.index) and cell.truth.equals(archive.truth) and cell.fold.equals(archive.fold)
    np.testing.assert_array_equal(cell.prediction, archive.member_both)
    w, novelty, cover = group_operators(m2, frame)
    ref = pd.read_csv(files[5]).rename(columns={"compartment":"truth"}).set_index(["body_id","truth"])
    mito, scope = compartments(frame, x, w, novelty, cover, ref)
    old = pd.read_csv(joint / "compartment_scores.csv.gz").set_index("record_id").loc[mito.index]
    np.testing.assert_array_equal(mito.fold, old.fold)
    np.testing.assert_array_equal(mito.truth, old.compartment)
    np.testing.assert_array_equal(mito.score > 0, old.member_both > 0)
    np.testing.assert_array_equal(scope.prediction == "axon", ref.member_both_direct)
    np.testing.assert_array_equal(scope.via_mito_prediction == "axon", ref.member_both_via_mito)
    plt.rcParams["pdf.fonttype"] = 42
    outputs = [("celltype_neuron", cell.reset_index(), classes),
               ("compartment_mito", mito.reset_index(), ["axon","dendrite"]),
               ("compartment_scope_direct", scope, ["axon","dendrite"])]
    metrics = []
    for name, table, labels in outputs:
        table.to_csv(out / f"{name}_oof.csv", index=False)
        metrics.append(write_matrix(out, name, table, labels))
    fig, ax = plt.subplots(figsize=(1.5, 3.7), layout="constrained")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1), cmap="Blues"), cax=ax)
    fig.savefig(out / "shared_colorbar.pdf")
    plt.close(fig)
    summary = pd.DataFrame(metrics)
    summary.to_csv(out / "metrics.csv", index=False)
    files += [d / "gc34_k6_train_weights_20261203_01/neuron_predictions.csv", joint / "compartment_scores.csv.gz"]
    manifest = dict(commit=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip(),
                    method="member_both", k=6, diameter_um_exclusive=80, inner_seed="173 + outer_fold", outer_folds=5,
                    input_version="FISH2 full416 E043 QC K24 GC34 reviewed 20261202",
                    numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                    pandas=pd.__version__, mixed_compartment_groups=int(mixed(m2)),
                    sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(summary.to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
