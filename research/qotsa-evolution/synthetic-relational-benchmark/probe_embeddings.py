"""Post-hoc held-out probes on frozen local bi-encoder embeddings.

Purpose (motivated by Gemini's philosophy-of-science review):
  Separate "not readable by uniform cosine similarity" from "not recoverable by a
  supervised readout on the frozen embedding vectors."

Timing disclosure:
  Designed and run AFTER inspecting the primary cosine and cross-encoder scores
  (results.json). Reported explicitly as a post-hoc diagnostic.

Strict zero-leakage protocol:
  1. Split strictly by item_id (5-fold StratifiedKFold over item_id, stratified by
     subcategory) so all 4 comparisons of an item stay together in train or test.
  2. Antisymmetric candidate-difference formulation: label y = 1 if c1 is right else 0
     (exact 50/50 balance inside every item). Every scaler and hyperparameter C is
     fitted strictly inside each training fold.
  3. Three probes of increasing expressiveness (plus negative leakage control):
     - Probe 1 (Weighted cosine / diagonal linear readout): L2-regularized logistic
       regression without intercept on standardized x = v_q * (v_c1 - v_c2), with C
       selected by inner item-grouped CV over [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100].
       Uniform cosine is the special case of equal weights w_d = const.
     - Probe 2 (Bilinear low-rank readout): PCA(k=32) on train embeddings ->
       logistic regression on flattened outer product outer(z_q, z_c1 - z_c2) (1,024 dims),
       testing whether query-side and candidate-side relational subspaces exist even when
       misaligned across coordinates (e.g., passive query vs active candidate).
     - Probe 3 (Antisymmetric Siamese MLP): shared scorer f(q, c) on standardized
       [q, c, q*c, |q-c|], predicting f(q, c1) - f(q, c2) (128 hidden units, ReLU, AdamW).
     - Negative leakage control: standardized (v_c1 - v_c2) alone without v_q -> ~0.500.
  4. Cross-template check (leave-one-subcategory-out): train on 6 subcategories, test on
     the unseen 7th subcategory to separate general relational geometry from template cues.

Zero paid API calls. Uses only local cached bi-encoders.
"""
from pathlib import Path
import hashlib
import json
import os
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
ITEMS_PATH = HERE / "items.json"
OUT_PATH = HERE / "probe-results.json"
DEFAULT_MODEL_CACHE = Path(
    "/Users/carlosdaniel/Documents/Projects/Personal/carlosjimenez88m.github.io/.research-cache/fear-lyrics/model-cache"
)
MODEL_CACHE = Path(os.environ.get("QOTSA_MODEL_CACHE", str(DEFAULT_MODEL_CACHE)))
SEED = 20261103
CATEGORIES = ("roles", "order", "condition")
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

BIENCODERS = {
    "bge_m3": ("BAAI/bge-m3", "", "", False),
    "e5_large": (
        "intfloat/multilingual-e5-large-instruct",
        "Instruct: Given a query, retrieve the passage that expresses the exact same relation.\nQuery: ",
        "",
        True,
    ),
    "e5_small": ("intfloat/multilingual-e5-small", "query: ", "passage: ", True),
    "minilm": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "",
        "",
        True,
    ),
}


def encode_items(items, spec, device):
    mid, qp, dp, use_cf = spec
    kwargs = {"device": device, "local_files_only": True}
    if use_cf:
        kwargs["cache_folder"] = str(MODEL_CACHE)
    model = SentenceTransformer(mid, **kwargs)
    unique_cands = sorted({t for it in items for t in (it["c1"], it["c2"])})
    unique_queries = sorted({c["query"] for it in items for c in it["comparisons"]})
    cand_vecs = model.encode([dp + t for t in unique_cands], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    query_vecs = model.encode([qp + t for t in unique_queries], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return dict(zip(unique_cands, cand_vecs)), dict(zip(unique_queries, query_vecs))


def build_arrays(items, c_map, q_map):
    X_had, X_diff_only, Vq, V1, V2, y, item_idx, cats, subs, sorders = [], [], [], [], [], [], [], [], [], []
    for i, it in enumerate(items):
        v1 = c_map[it["c1"]]
        v2 = c_map[it["c2"]]
        diff = v1 - v2
        for comp in it["comparisons"]:
            vq = q_map[comp["query"]]
            X_had.append(vq * diff)
            X_diff_only.append(diff)
            Vq.append(vq)
            V1.append(v1)
            V2.append(v2)
            y.append(1 if comp["right"] == "c1" else 0)
            item_idx.append(i)
            cats.append(it["category"])
            subs.append(it["subcategory"])
            sorders.append(comp["surface_order"])
    return (
        np.asarray(X_had, dtype=np.float32),
        np.asarray(X_diff_only, dtype=np.float32),
        np.asarray(Vq, dtype=np.float32),
        np.asarray(V1, dtype=np.float32),
        np.asarray(V2, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(item_idx, dtype=np.int64),
        np.asarray(cats),
        np.asarray(subs),
        np.asarray(sorders),
    )


def fit_predict_scaled_logreg(X_tr, y_tr, item_tr, X_te, fit_intercept=False):
    """Standardize without centering (preserve antisymmetry sign!) and tune C by inner item-grouped CV."""
    scale = np.std(X_tr, axis=0)
    scale[scale < 1e-8] = 1.0
    Z_tr = X_tr / scale
    Z_te = X_te / scale

    uniq = np.unique(item_tr)
    inner_k = min(4, len(uniq))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(uniq)
    inner_folds = np.array_split(perm, inner_k)

    best_c, best_acc = 1.0, -1.0
    for c_val in C_GRID:
        accs = []
        for f_items in inner_folds:
            val_m = np.isin(item_tr, f_items)
            trn_m = ~val_m
            clf = LogisticRegression(C=c_val, fit_intercept=fit_intercept, max_iter=500, random_state=SEED)
            clf.fit(Z_tr[trn_m], y_tr[trn_m])
            accs.append(float((clf.predict(Z_tr[val_m]) == y_tr[val_m]).mean()))
        mean_acc = float(np.mean(accs))
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_c = c_val

    clf = LogisticRegression(C=best_c, fit_intercept=fit_intercept, max_iter=500, random_state=SEED)
    clf.fit(Z_tr, y_tr)
    return clf.predict(Z_te), best_c


def fit_predict_bilinear(Vq, V1, V2, y, item_idx, tr_mask, te_mask, k=32):
    """Low-rank bilinear probe z_q^T W (z_c1 - z_c2) via PCA(k) fitted strictly on train."""
    pool_tr = np.vstack([Vq[tr_mask], V1[tr_mask], V2[tr_mask]])
    pca = PCA(n_components=k, random_state=SEED)
    pca.fit(pool_tr)

    def make_outer(m):
        zq = pca.transform(Vq[m])
        zd = pca.transform(V1[m]) - pca.transform(V2[m])
        return np.einsum("bi,bj->bij", zq, zd).reshape(-1, k * k)

    O_tr = make_outer(tr_mask)
    O_te = make_outer(te_mask)
    preds, _ = fit_predict_scaled_logreg(O_tr, y[tr_mask], item_idx[tr_mask], O_te, fit_intercept=False)
    return preds


class AntisymMLP(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d, hidden),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, 1),
        )

    def forward(self, f1, f2):
        return (self.net(f1) - self.net(f2)).squeeze(-1)


def train_eval_mlp(Vq, V1, V2, y, tr_mask, te_mask, device, epochs=80, lr=1e-3, wd=1e-2, seed=SEED):
    torch.manual_seed(seed)
    def feat(q, c):
        return np.concatenate([q, c, q * c, np.abs(q - c)], axis=-1)

    F1_tr = feat(Vq[tr_mask], V1[tr_mask])
    F2_tr = feat(Vq[tr_mask], V2[tr_mask])
    scaler = StandardScaler()
    scaler.fit(np.vstack([F1_tr, F2_tr]))
    F1_tr_s = torch.tensor(scaler.transform(F1_tr), dtype=torch.float32, device=device)
    F2_tr_s = torch.tensor(scaler.transform(F2_tr), dtype=torch.float32, device=device)
    y_tr = torch.tensor(y[tr_mask], dtype=torch.float32, device=device)

    model = AntisymMLP(Vq.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(F1_tr_s, F2_tr_s), y_tr)
        loss.backward()
        opt.step()

    model.eval()
    F1_te_s = torch.tensor(scaler.transform(feat(Vq[te_mask], V1[te_mask])), dtype=torch.float32, device=device)
    F2_te_s = torch.tensor(scaler.transform(feat(Vq[te_mask], V2[te_mask])), dtype=torch.float32, device=device)
    with torch.no_grad():
        logits_te = model(F1_te_s, F2_te_s).cpu().numpy()
    return (logits_te > 0).astype(np.int64)


def eval_margins(margins, y, cats, sorders, item_idx):
    """Evaluate signed margins (positive -> predicts y=1, negative -> predicts y=0, |m|<=1e-12 -> tie=0.5)."""
    signed = np.where(y == 1, margins, -margins)
    acc = np.where(np.abs(signed) <= 1e-12, 0.5, np.where(signed > 0, 1.0, 0.0))
    strict = (signed > 1e-12).astype(float)
    uniq_items = np.unique(item_idx)
    all4 = [1.0 if strict[item_idx == u].all() else 0.0 for u in uniq_items]
    item_means = np.array([acc[item_idx == u].mean() for u in uniq_items], dtype=float)
    rng = np.random.default_rng(SEED)
    bidx = rng.integers(0, len(item_means), size=(10000, len(item_means)))
    lo, hi = np.quantile(item_means[bidx].mean(axis=1), [0.025, 0.975])
    return {
        "overall": round(float(acc.mean()), 4),
        "strict_accuracy": round(float(strict.mean()), 4),
        "n_ties": int(np.sum(np.abs(signed) <= 1e-12)),
        "item_boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "by_category": {c: round(float(acc[cats == c].mean()), 4) for c in CATEGORIES},
        "congruent": round(float(acc[sorders == "congruent"].mean()), 4),
        "incongruent": round(float(acc[sorders == "incongruent"].mean()), 4),
        "strict_4of4_item": round(float(np.mean(all4)), 4),
    }


def eval_preds(correct_mask, cats, sorders, item_idx):
    uniq_items = np.unique(item_idx)
    all4 = [1.0 if correct_mask[item_idx == u].all() else 0.0 for u in uniq_items]
    item_means = np.array([correct_mask[item_idx == u].mean() for u in uniq_items], dtype=float)
    rng = np.random.default_rng(SEED)
    bidx = rng.integers(0, len(item_means), size=(10000, len(item_means)))
    lo, hi = np.quantile(item_means[bidx].mean(axis=1), [0.025, 0.975])
    return {
        "overall": round(float(correct_mask.mean()), 4),
        "item_boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "by_category": {c: round(float(correct_mask[cats == c].mean()), 4) for c in CATEGORIES},
        "congruent": round(float(correct_mask[sorders == "congruent"].mean()), 4),
        "incongruent": round(float(correct_mask[sorders == "incongruent"].mean()), 4),
        "strict_4of4_item": round(float(np.mean(all4)), 4),
    }


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    raw = ITEMS_PATH.read_text()
    items_sha = hashlib.sha256(raw.encode()).hexdigest()
    items = json.loads(raw)["items"]
    item_subs = np.array([it["subcategory"] for it in items])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    item_folds = list(skf.split(np.arange(len(items)), item_subs))
    unique_subs = sorted(set(item_subs))

    results = {
        "schema": "rag-relational-posthoc-embedding-probes-v2",
        "timing": "post_hoc_after_cosine_scoring",
        "items_sha256": items_sha,
        "n_items": len(items),
        "n_comparisons": 840,
        "cv_design": "5-fold StratifiedKFold over item_id (stratified by subcategory; all 4 comparisons of an item stay in the same fold; zero pair leakage; scalers and C tuned inside each training fold).",
        "cross_template_design": "Leave-one-subcategory-out (train on 6 subcategories, test on unseen 7th subcategory).",
        "models": {},
    }

    print(f"{'Model':<10} {'Cos':>6} {'WCos5':>7} {'Bilin5':>7} {'MLP5':>7} | {'WCosX':>7} {'BilinX':>7} {'MLPX':>7} | {'Leak':>6}")
    print("-" * 82)

    for mkey, spec in BIENCODERS.items():
        c_map, q_map = encode_items(items, spec, device)
        X_had, X_diff_only, Vq, V1, V2, y, item_idx, cats, subs, sorders = build_arrays(items, c_map, q_map)
        cos_margins = np.sum(Vq * V1, axis=1) - np.sum(Vq * V2, axis=1)

        wcos_pred = np.zeros_like(y)
        bilin_pred = np.zeros_like(y)
        mlp_pred = np.zeros_like(y)
        ctrl_pred = np.zeros_like(y)

        for fold_i, (tr_items, te_items) in enumerate(item_folds):
            tr_m = np.isin(item_idx, tr_items)
            te_m = np.isin(item_idx, te_items)
            wcos_pred[te_m], _ = fit_predict_scaled_logreg(X_had[tr_m], y[tr_m], item_idx[tr_m], X_had[te_m])
            bilin_pred[te_m] = fit_predict_bilinear(Vq, V1, V2, y, item_idx, tr_m, te_m, k=32)
            mlp_pred[te_m] = train_eval_mlp(Vq, V1, V2, y, tr_m, te_m, device, seed=SEED + fold_i)
            ctrl_pred[te_m], _ = fit_predict_scaled_logreg(X_diff_only[tr_m], y[tr_m], item_idx[tr_m], X_diff_only[te_m])

        x_wcos = np.zeros_like(y)
        x_bilin = np.zeros_like(y)
        x_mlp = np.zeros_like(y)
        for s_i, sub in enumerate(unique_subs):
            te_m = (subs == sub)
            tr_m = ~te_m
            x_wcos[te_m], _ = fit_predict_scaled_logreg(X_had[tr_m], y[tr_m], item_idx[tr_m], X_had[te_m])
            x_bilin[te_m] = fit_predict_bilinear(Vq, V1, V2, y, item_idx, tr_m, te_m, k=32)
            x_mlp[te_m] = train_eval_mlp(Vq, V1, V2, y, tr_m, te_m, device, seed=SEED + 100 + s_i)

        m_res = {
            "model_id": spec[0],
            "dim": int(Vq.shape[1]),
            "uniform_cosine": eval_margins(cos_margins, y, cats, sorders, item_idx),
            "weighted_cosine_5fold_cv": eval_preds(wcos_pred == y, cats, sorders, item_idx),
            "bilinear_pca32_5fold_cv": eval_preds(bilin_pred == y, cats, sorders, item_idx),
            "antisym_mlp_5fold_cv": eval_preds(mlp_pred == y, cats, sorders, item_idx),
            "weighted_cosine_leave_one_subcat_out": eval_preds(x_wcos == y, cats, sorders, item_idx),
            "bilinear_pca32_leave_one_subcat_out": eval_preds(x_bilin == y, cats, sorders, item_idx),
            "antisym_mlp_leave_one_subcat_out": eval_preds(x_mlp == y, cats, sorders, item_idx),
            "leakage_control_diff_only_5fold_cv": round(float((ctrl_pred == y).mean()), 4),
        }
        results["models"][mkey] = m_res
        print(
            f"{mkey:<10} {m_res['uniform_cosine']['overall']:>6.3f} "
            f"{m_res['weighted_cosine_5fold_cv']['overall']:>7.3f} "
            f"{m_res['bilinear_pca32_5fold_cv']['overall']:>7.3f} "
            f"{m_res['antisym_mlp_5fold_cv']['overall']:>7.3f} | "
            f"{m_res['weighted_cosine_leave_one_subcat_out']['overall']:>7.3f} "
            f"{m_res['bilinear_pca32_leave_one_subcat_out']['overall']:>7.3f} "
            f"{m_res['antisym_mlp_leave_one_subcat_out']['overall']:>7.3f} | "
            f"{m_res['leakage_control_diff_only_5fold_cv']:>6.3f}"
        )

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nWrote {OUT_PATH}\n")
    for mkey, m in results["models"].items():
        print(f"=== {mkey} ===")
        for pname in (
            "uniform_cosine",
            "weighted_cosine_5fold_cv",
            "bilinear_pca32_5fold_cv",
            "antisym_mlp_5fold_cv",
            "weighted_cosine_leave_one_subcat_out",
            "bilinear_pca32_leave_one_subcat_out",
            "antisym_mlp_leave_one_subcat_out",
        ):
            p = m[pname]
            bc = p["by_category"]
            print(
                f"  {pname:<37} all={p['overall']:.3f} {p['item_boot_ci95']} "
                f"R={bc['roles']:.3f} O={bc['order']:.3f} C={bc['condition']:.3f} "
                f"cong={p['congruent']:.3f} inc={p['incongruent']:.3f} 4/4={p['strict_4of4_item']:.3f}"
            )


if __name__ == "__main__":
    main()
