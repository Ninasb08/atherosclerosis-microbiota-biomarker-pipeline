#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ================ IDENTIFICACIÓN DE BIOMARCADORES EN MICROBIOTA FECAL ================

import warningsls

warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
from pathlib import Path
import os
import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.metrics import recall_score

from collections import Counter

# Importación del paquete orf
try:
    import orf  # orf==0.2.0
except ImportError as e:
    raise ImportError("No se pudo importar 'orf'. Instala orf==0.2.0 en tu entorno virtual.") from e

# ----------------- ARGUMENTOS CLI -------------------
parser = argparse.ArgumentParser(description="ORF con CLR, preselección y CV, con estructura de directorios flexible")
parser.add_argument("--abund", required=True, type=str)
parser.add_argument("--meta",  required=True, type=str)
parser.add_argument("--tax",   required=True, type=str)
parser.add_argument("--outdir",required=True, type=str)

parser.add_argument("--pseudocount", type=float, default=1e-6)
parser.add_argument("--prevalence-min", type=int, default=4)
parser.add_argument("--topk-var", type=int, default=100)
parser.add_argument("--cv-splits", type=int, default=5)
parser.add_argument("--perm-n-repeats", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)

# Hiperparámetros ORF
parser.add_argument("--n-estimators", type=int, default=1000)
parser.add_argument("--min-samples-leaf", type=int, default=3)
parser.add_argument("--max-features", type=float, default=0.1,
                    help="En orf==0.2.0 debe ser float/int/None. Recomendado 0.1.")
parser.add_argument("--honesty", action="store_true")
parser.add_argument("--no-replace", action="store_true")
parser.add_argument("--no-class-weights", action="store_true")

# Balanced Bagging
parser.add_argument("--balance", choices=["none", "bagging"], default="none",
                    help="Balanceo dentro de TRAIN por fold (sin fuga). Recomendado: bagging.")
parser.add_argument("--balance-repeats", type=int, default=10,
                    help="Nº de repeticiones de bagging por fold (solo si --balance bagging).")
parser.add_argument("--balance-target", type=str, default="min",
                    help="Tamaño por clase: 'min'|'median'|'max' o un entero (p.ej. 50).")

# Decodificación de clase 
parser.add_argument("--decode", choices=["argmax", "median", "expected"], default="argmax",
                    help=("Cómo convertir probabilidades -> clase. "
                          "argmax=clase más probable (recomendado). "
                          "median=mediana (CDF>=0.5, ordinal). "
                          "expected=clase más cercana a E[Y] (tu v6 original)."))

args = parser.parse_args()

# ----------------- PATHS -------------------
ABUND_PATH = Path(args.abund).resolve()
META_PATH  = Path(args.meta).resolve()
TAX_PATH   = Path(args.tax).resolve()
RES_DIR    = Path(args.outdir).resolve()
RES_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- COMPROBACIONES TEMPRANOS -------------------
def _check_exists_isfile(p: Path, label: str):
    if not p.exists():
        raise FileNotFoundError(f"[{label}] No existe la ruta: {p}")
    if not p.is_file():
        raise ValueError(f"[{label}] La ruta no es un archivo: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"[{label}] El archivo está vacío: {p}")
    if not os.access(p, os.R_OK):
        raise PermissionError(f"[{label}] Sin permiso de lectura: {p}")

def _check_tsv_readable(p: Path, label: str, nrows: int = 5):
    try:
        df_head = pd.read_csv(p, sep="\t", nrows=nrows)
    except Exception as e:
        raise ValueError(f"[{label}] No se pudo leer como TSV con separador '\\t': {p}") from e
    if df_head.shape[1] == 1:
        raise ValueError(f"[{label}] El archivo se ha leído como una sola columna. ¿Seguro que está tabulado? {p}")
    return df_head

_check_exists_isfile(ABUND_PATH, "ABUNDANCIAS")
_check_exists_isfile(META_PATH,  "METADATOS")
_check_exists_isfile(TAX_PATH,   "TAXONOMÍA")

ab_head = _check_tsv_readable(ABUND_PATH, "ABUNDANCIAS")
md_head = _check_tsv_readable(META_PATH,  "METADATOS")
tx_head = _check_tsv_readable(TAX_PATH,   "TAXONOMÍA")

# Metadatos mínimos exigidos
md_cols_norm = [c.strip().lower() for c in md_head.columns]
md_ren_map = {
    "file_name": "File_name", "filename": "File_name", "sample": "File_name", "sample_id": "File_name",
    "attribute_severity": "ATTRIBUTE_severity", "severity": "ATTRIBUTE_severity",
}
md_cols_after = [md_ren_map.get(c, c) for c in md_cols_norm]
if ("File_name" not in md_cols_after) or ("ATTRIBUTE_severity" not in md_cols_after):
    raise ValueError(f"[METADATOS] Falta File_name y/o ATTRIBUTE_severity. Detectado: {md_cols_after}")

# Taxonomía mínima exigida
tx_cols_norm = [c.strip().lower() for c in tx_head.columns]
if ("seq" not in tx_cols_norm) and ("seq_id" not in tx_cols_norm):
    raise ValueError(f"[TAXONOMÍA] Debe existir columna Seq o Seq_ID. Detectado: {list(tx_head.columns)}")

# ----------------- FUNCIONES -------------------
def clr_transform(X_df: pd.DataFrame, pseudocount: float = 1e-6) -> pd.DataFrame:
    X = X_df.astype(float).copy()
    X += pseudocount
    X = X.div(X.sum(axis=1), axis=0)
    logs = np.log(X)
    gm = logs.mean(axis=1).values.reshape(-1, 1)
    clr = logs.values - gm
    return pd.DataFrame(clr, index=X.index, columns=X.columns)

def permutation_importance_progress(estimator, X, y, scorer, n_repeats=5, features=None, batch=25, seed=42):
    rng = np.random.default_rng(seed)
    if features is None:
        features = list(X.columns)
    base = scorer(estimator, X, y)
    imps = np.zeros(len(features), dtype=float)
    Xw = X.copy()
    t0 = time.time()
    for i, feat in enumerate(features, 1):
        col = Xw[feat].to_numpy()
        scores = []
        for _ in range(n_repeats):
            shuffled = col.copy()
            rng.shuffle(shuffled)
            Xw[feat] = shuffled
            scores.append(scorer(estimator, Xw, y))
        Xw[feat] = col
        imps[i-1] = base - np.mean(scores)
        if i % batch == 0 or i == len(features):
            elapsed = time.time() - t0
            print(f"[perm] {i}/{len(features)} features procesadas | elapsed {elapsed:.1f}s", flush=True)
    return imps, features

# ---------- ORF: extracción de probas ----------
def orf_predict_proba(estimator, X) -> np.ndarray:
    out = estimator.predict(X, prob=True)
    if isinstance(out, dict) and "predictions" in out:
        P = np.asarray(out["predictions"])
        if P.ndim == 2 and P.shape[0] == X.shape[0]:
            return P

    out = estimator.predict(X)
    if isinstance(out, dict) and "predictions" in out:
        P = np.asarray(out["predictions"])
        if P.ndim == 2 and P.shape[0] == X.shape[0]:
            return P

    if isinstance(out, np.ndarray) and out.ndim == 2 and out.shape[0] == X.shape[0]:
        return out

    raise RuntimeError(f"No puedo extraer probabilidades de ORF. Tipo devuelto: {type(out)}")

def orf_predict_labels(estimator, X, classes, method: str = "argmax") -> np.ndarray:
    """
    Decodificación probas->clase (FIX):
      - argmax  : clase más probable (recomendado; evita colapso al centro)
      - median  : ordinal, mediana vía CDF>=0.5
      - expected: ordinal, clase más cercana a E[Y] (tu v6 original)
    """
    P = orf_predict_proba(estimator, X)  # (n, K)

    classes_int = np.asarray(classes, dtype=int)
    classes_int = np.sort(np.unique(classes_int))

    # Normaliza defensivo si no suma ~1
    row_sums = P.sum(axis=1, keepdims=True)
    if (not np.all(np.isfinite(row_sums))) or np.any(row_sums <= 0):
        raise RuntimeError("Probabilidades no válidas (sumas por fila <=0 o NaN/Inf).")
    if not np.allclose(row_sums.mean(), 1.0, atol=1e-2):
        P = P / row_sums

    m = (method or "argmax").strip().lower()

    if m == "argmax":
        idx = P.argmax(axis=1)
        return classes_int[idx].astype(int)

    if m == "median":
        cdf = np.cumsum(P, axis=1)
        idx = (cdf >= 0.5).argmax(axis=1)
        return classes_int[idx].astype(int)

    if m == "expected":
        y_exp = P @ classes_int.astype(float)
        idx = np.argmin(np.abs(y_exp[:, None] - classes_int[None, :]), axis=1)
        return classes_int[idx].astype(int)

    raise ValueError(f"--decode no soportado: {method}")

# ---------- Balanced sampling ----------
def _balance_target_n(y_train: pd.Series, target: str) -> int:
    counts = y_train.value_counts()
    t = str(target).strip().lower()
    if t == "min":
        return int(counts.min())
    if t == "median":
        return int(np.median(counts.values))
    if t == "max":
        return int(counts.max())
    return int(t)

def make_balanced_indices(y_train: pd.Series, target: str, rng: np.random.Generator) -> np.ndarray:
    n = _balance_target_n(y_train, target)
    y_vals = y_train.values
    classes = sorted(pd.unique(y_train))
    idx_all = []
    for c in classes:
        idx_c = np.where(y_vals == c)[0]
        replace = n > len(idx_c)
        pick = rng.choice(idx_c, size=n, replace=replace)
        idx_all.append(pick)
    idx = np.concatenate(idx_all)
    rng.shuffle(idx)
    return idx

class ORFEnsemble:
    """Wrapper mínimo para que permutation_importance funcione con promedio de probas."""
    def __init__(self, models):
        self.models = list(models)

    def predict(self, X, prob=False):
        Psum = None
        for m in self.models:
            P = orf_predict_proba(m, X)
            if Psum is None:
                Psum = np.zeros_like(P, dtype=float)
            Psum += P
        Pavg = Psum / float(len(self.models))
        return {"output": "probs", "prob": True, "predictions": Pavg, "variances": None}

# ---------- Constructor ORF ----------
import inspect
def _build_orf_with_fallback(random_state, mf_value: float):
    try:
        params = inspect.signature(orf.OrderedForest.__init__).parameters
    except Exception:
        params = None

    def _supports(name: str) -> bool:
        return (params is None) or (name in params)

    def _kwargs(max_features_value: float):
        kws = {}
        if _supports("n_estimators"):
            kws["n_estimators"] = args.n_estimators
        if _supports("min_samples_leaf"):
            kws["min_samples_leaf"] = args.min_samples_leaf
        if _supports("max_features"):
            kws["max_features"] = float(max_features_value)
        if _supports("replace"):
            kws["replace"] = (not args.no_replace)
        if _supports("honesty"):
            kws["honesty"] = args.honesty
        if _supports("n_jobs"):
            kws["n_jobs"] = -1
        if _supports("random_state"):
            kws["random_state"] = random_state
        return kws

    try:
        return orf.OrderedForest(**_kwargs(mf_value))
    except Exception:
        return orf.OrderedForest(**_kwargs(0.3))

# ----------------- CARGA DE LOS DATOS -------------------
ab = pd.read_csv(ABUND_PATH, sep="\t", index_col=0)
ab.columns = ab.columns.astype(str).str.strip()

if not np.issubdtype(ab.to_numpy().dtype, np.number):
    raise ValueError("[ABUNDANCIAS] Contiene valores no numéricos.")
if (ab.values < 0).any():
    raise ValueError("[ABUNDANCIAS] Valores negativos detectados.")

md = pd.read_csv(META_PATH, sep="\t")
md_cols_norm_full = [c.strip().lower() for c in md.columns]
md_ren_map_full = {
    "file_name": "File_name",
    "filename": "File_name",
    "sample": "File_name",
    "sample_id": "File_name",
    "attribute_severity": "ATTRIBUTE_severity",
    "severity": "ATTRIBUTE_severity",
}
md.columns = [md_ren_map_full.get(c, c) for c in md_cols_norm_full]
md["File_name"] = md["File_name"].astype(str).str.strip()
md["ATTRIBUTE_severity"] = md["ATTRIBUTE_severity"].astype(str).str.strip()

# Alineación de las muestras
ab_cols_str = ab.columns.astype(str)
sample_ids = md["File_name"].astype(str).tolist()
common = [s for s in sample_ids if s in set(ab_cols_str)]
if len(common) == 0:
    raise ValueError("No hay intersección entre File_name y columnas de abundancias.")
X_raw = ab.T.loc[common]

md = md.set_index("File_name").loc[X_raw.index]
md.index.name = "File_name"
md = md.reset_index()
if "File_name" not in md.columns and "index" in md.columns:
    md = md.rename(columns={"index": "File_name"})
assert list(X_raw.index.astype(str)) == list(md["File_name"].astype(str))

# Filtrado de taxones con suma>0
df_fecal = ab.loc[:, X_raw.index].copy()
df_fecal = df_fecal[df_fecal.sum(axis=1) > 0]
print(f"Muestras incluidas: {df_fecal.shape[1]}")
print(f"Taxones tras eliminar suma 0: {df_fecal.shape[0]}")

X_counts = df_fecal.T.copy()  # muestras x taxones

# Taxonomía
tx = pd.read_csv(TAX_PATH, sep="\t", header=0)
cols_norm = [c.strip().lower() for c in tx.columns]
rename_map = {
    "seq":"Seq", "seq_id":"Seq", "kingdom":"Kingdom", "phylum":"Phylum", "class":"Class",
    "order":"Order", "family":"Family", "genus":"Genus", "species":"Species"
}
tx.columns = [rename_map.get(c, c.title()) for c in cols_norm]
tx = tx.set_index("Seq")
tax_fecal_all = tx.reindex(df_fecal.index)

# y (severidad)
sev_series = md["ATTRIBUTE_severity"].astype(str).str.strip().str.lower()
import re
def _map_sev(v: str) -> int:
    if v.isdigit():
        return int(v)
    if v in {"control","ctrl","healthy","san","sano"}:
        return 0
    m = re.search(r"(\d+)", v)
    if m:
        return int(m.group(1))
    raise ValueError(f"Etiqueta de severidad no reconocida: '{v}'")

y = sev_series.map(_map_sev).astype(int)
if y.min() != 0:
    y = y - y.min()
y = pd.Series(y.values, index=X_counts.index, name="severity")

labels_sorted = sorted(pd.unique(y))
print("Severidades (y) presentes:", labels_sorted)
print(f"[decode] método seleccionado: {args.decode}")

# ----------------- Validación cruzada -------------------
cls_counts = pd.Series(y).value_counts()
min_class_n = int(cls_counts.min())
if args.cv_splits > min_class_n:
    print(f"[AVISO] cv-splits={args.cv_splits} > min_clase={min_class_n}. Ajustando a {min_class_n}.")
    args.cv_splits = min_class_n

skf = StratifiedKFold(n_splits=args.cv_splits, shuffle=True, random_state=args.seed)

fold_rows, pred_rows = [], []
cm_total = np.zeros((len(labels_sorted), len(labels_sorted)), dtype=int)

mf_parsed = float(args.max_features)
use_weights = not args.no_class_weights

for fold_id, (tr_idx, te_idx) in enumerate(skf.split(X_counts, y), start=1):
    Xtr_counts, Xte_counts = X_counts.iloc[tr_idx], X_counts.iloc[te_idx]
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]

    # Prevalencia SOLO en TRAIN
    pres = (Xtr_counts > 0).sum(axis=0)
    keep_prev = pres[pres >= max(1, args.prevalence_min)].index.tolist()
    if len(keep_prev) == 0:
        raise ValueError(f"[fold {fold_id}] Con --prevalence-min={args.prevalence_min} no queda ninguna feature.")
    Xtr_counts = Xtr_counts[keep_prev]
    Xte_counts = Xte_counts.reindex(columns=keep_prev).fillna(0.0)

    # CLR
    Xtr_clr = clr_transform(Xtr_counts, pseudocount=args.pseudocount)
    Xte_clr = clr_transform(Xte_counts, pseudocount=args.pseudocount)

    # Varianza SOLO en TRAIN
    vars_tr = Xtr_clr.var(axis=0, ddof=1).sort_values(ascending=False)
    K = min(args.topk_var, vars_tr.shape[0])
    sel_feats_fold = vars_tr.index[:K].tolist()
    Xtr_sel = Xtr_clr[sel_feats_fold]
    Xte_sel = Xte_clr.reindex(columns=sel_feats_fold)

    # Estandarización SOLO en TRAIN
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_std = pd.DataFrame(scaler.fit_transform(Xtr_sel), index=Xtr_sel.index, columns=Xtr_sel.columns)
    Xte_std = pd.DataFrame(scaler.transform(Xte_sel), index=Xte_sel.index, columns=Xte_sel.columns)

    # Pesos solo si NO bagging
    if use_weights and args.balance == "none":
        freq = ytr.value_counts().to_dict()
        inv = {c: 1.0 / f for c, f in freq.items()}
        sample_weight = ytr.map(inv).astype(float).values
    else:
        sample_weight = None

    # ---- Entrenamiento + Predicción ----
    if args.balance == "bagging":
        rng = np.random.default_rng(args.seed + 10000 * fold_id)
        models = []
        for r in range(args.balance_repeats):
            idxb = make_balanced_indices(ytr, args.balance_target, rng)
            Xb = Xtr_std.iloc[idxb]
            yb = ytr.iloc[idxb]
            m = _build_orf_with_fallback(args.seed + 1000 * fold_id + r, mf_parsed)
            m.fit(X=Xb, y=yb)
            models.append(m)
        model_for_pred = ORFEnsemble(models)
    else:
        model = _build_orf_with_fallback(args.seed + fold_id, mf_parsed)
        try:
            if sample_weight is not None:
                model.fit(X=Xtr_std, y=ytr, sample_weight=sample_weight)
            else:
                model.fit(X=Xtr_std, y=ytr)
        except TypeError:
            model.fit(X=Xtr_std, y=ytr)
        model_for_pred = model

    yhat = orf_predict_labels(model_for_pred, Xte_std, classes=labels_sorted, method=args.decode)

    acc  = accuracy_score(yte, yhat)
    bacc = balanced_accuracy_score(yte, yhat)
    kappa = cohen_kappa_score(yte, yhat, weights="quadratic")

    pred_dist = dict(Counter(yhat))
    recall_by_class = {int(c): recall_score((yte==c).astype(int), (yhat==c).astype(int), zero_division=0)
                       for c in labels_sorted}

    fold_rows.append({
        "fold": fold_id,
        "n_features": len(sel_feats_fold),
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "kappa_quadratic": kappa,
        "pred_dist": pred_dist,
        "recall_by_class": recall_by_class
    })
    cm_total += confusion_matrix(yte, yhat, labels=labels_sorted)
    pred_rows.append(pd.DataFrame({"fold": fold_id, "sample": Xte_std.index, "y_true": yte.values, "y_pred": yhat}))

preds = pd.concat(pred_rows, ignore_index=True)
metrics = pd.DataFrame(fold_rows)
cv_summary = pd.DataFrame({
    "metric": ["accuracy", "balanced_accuracy", "kappa_quadratic"],
    "mean": [metrics["accuracy"].mean(), metrics["balanced_accuracy"].mean(), metrics["kappa_quadratic"].mean()],
    "std":  [metrics["accuracy"].std(ddof=1), metrics["balanced_accuracy"].std(ddof=1), metrics["kappa_quadratic"].std(ddof=1)]
})

cm_df = pd.DataFrame(cm_total, index=labels_sorted, columns=labels_sorted)

metrics.to_csv(RES_DIR / "metrics_by_fold.csv", index=False)
cv_summary.to_csv(RES_DIR / "metrics_summary.csv", index=False)
preds.to_csv(RES_DIR / "predictions.csv", index=False)
cm_df.to_csv(RES_DIR / "confusion_matrix.csv")

print("\n==== CV terminada ====")
print(cv_summary)

# ----------------- MODELO FINAL + PERMUTACIÓN -------------------
presence_counts_all = (X_counts > 0).sum(axis=0)
keep_prev_all = presence_counts_all[presence_counts_all >= max(1, args.prevalence_min)].index
X_counts_all = X_counts[keep_prev_all]

X_clr_all = clr_transform(X_counts_all, pseudocount=args.pseudocount)

vars_all = X_clr_all.var(axis=0, ddof=1).sort_values(ascending=False)
K_all = min(args.topk_var, vars_all.shape[0])
sel_feats = vars_all.index[:K_all].tolist()

scaler_all = StandardScaler(with_mean=True, with_std=True)
X_sel = pd.DataFrame(scaler_all.fit_transform(X_clr_all[sel_feats]),
                     index=X_clr_all.index, columns=sel_feats)

# Entrenamiento final
if args.balance == "bagging":
    rng = np.random.default_rng(args.seed + 99999)
    models_final = []
    for r in range(args.balance_repeats):
        idxb = make_balanced_indices(y, args.balance_target, rng)
        Xb = X_sel.iloc[idxb]
        yb = y.iloc[idxb]
        m = _build_orf_with_fallback(args.seed + 5000 + r, mf_parsed)
        m.fit(X=Xb, y=yb)
        models_final.append(m)
    final_model = ORFEnsemble(models_final)
else:
    final_model = _build_orf_with_fallback(args.seed, mf_parsed)
    if use_weights:
        freq_all = y.value_counts().to_dict()
        inv_all = {c: 1.0 / f for c, f in freq_all.items()}
        sample_weight_all = y.map(inv_all).astype(float).values
    else:
        sample_weight_all = None
    try:
        if sample_weight_all is not None:
            final_model.fit(X=X_sel, y=y, sample_weight=sample_weight_all)
        else:
            final_model.fit(X=X_sel, y=y)
    except TypeError:
        final_model.fit(X=X_sel, y=y)

# Características seleccionadas
tax_fecal = tax_fecal_all.reindex(sel_feats)
pd.DataFrame({"feature": sel_feats}).join(tax_fecal[["Genus","Species"]], on="feature") \
  .to_csv(RES_DIR / "selected_features.csv", index=False)

# Permutación global
def _score_accuracy_robusto(estimator, X, y_vec):
    yhat_ = orf_predict_labels(estimator, X, classes=labels_sorted, method=args.decode)
    return accuracy_score(y_vec, yhat_)

imps, feat_list = permutation_importance_progress(
    final_model, X_sel, y,
    scorer=_score_accuracy_robusto,
    n_repeats=args.perm_n_repeats,
    features=sel_feats,
    batch=25,
    seed=args.seed
)

imp_df = pd.DataFrame({"feature": feat_list, "importance_perm": imps})
annot = tax_fecal[["Genus", "Species"]].copy()
annot["Species"] = annot["Species"].fillna("NA")
out = imp_df.join(annot, on="feature").sort_values("importance_perm", ascending=False)
out.to_csv(RES_DIR / "importances_perm_selected.csv", index=False)

# Biomarcadores por clase
def _score_recall_class(estimator, X, y_vec, target_class: int):
    yhat_ = orf_predict_labels(estimator, X, classes=labels_sorted, method=args.decode)
    return recall_score((y_vec == target_class).astype(int),
                        (yhat_ == target_class).astype(int), zero_division=0)

def permutation_importance_classwise(estimator, X, y, target_class: int,
                                     n_repeats=5, features=None, seed=42, batch=25):
    if features is None:
        features = list(X.columns)
    scorer = lambda est, X_, y_: _score_recall_class(est, X_, y_, target_class)
    return permutation_importance_progress(estimator, X, y, scorer,
                                           n_repeats=n_repeats, features=features,
                                           batch=batch, seed=seed)

classes_sorted = sorted(pd.unique(y))
biomarkers_rows = []

mu_by_class = {c: X_clr_all.loc[y == c, sel_feats].mean(axis=0) for c in classes_sorted}
mu_all_others = {
    c: X_clr_all.loc[y != c, sel_feats].mean(axis=0) if (y != c).sum() > 0 else pd.Series(0.0, index=sel_feats)
    for c in classes_sorted
}

for c in classes_sorted:
    imps_c, feats_c = permutation_importance_classwise(
        final_model, X_sel, y, target_class=c,
        n_repeats=args.perm_n_repeats, features=sel_feats, seed=args.seed, batch=25
    )
    imp_df_c = pd.DataFrame({"feature": feats_c, "importance_perm_class": imps_c})
    diff_clr = (mu_by_class[c] - mu_all_others[c]).rename("mean_diff_clr")
    out_c = imp_df_c.join(annot, on="feature").join(diff_clr, on="feature")
    out_c = out_c.sort_values("importance_perm_class", ascending=False).reset_index(drop=True)

    out_top10 = out_c.head(10).copy()
    out_top10.insert(0, "severity_class", c)
    biomarkers_rows.append(out_top10)

    out_c.to_csv(RES_DIR / f"biomarkers_class_{c}.csv", index=False)

biomarkers_top10_all = pd.concat(biomarkers_rows, ignore_index=True)
biomarkers_top10_all.to_csv(RES_DIR / "biomarkers_top10_by_severity.csv", index=False)

# Resultados (ficheros de salida)

print("\nListo. Resultados en --outdir:")
print(" - metrics_by_fold.csv")
print(" - metrics_summary.csv")
print(" - confusion_matrix.csv")
print(" - predictions.csv")
print(" - selected_features.csv")
print(" - importances_perm_selected.csv")
print(" - " + ", ".join([f"biomarkers_class_{c}.csv" for c in classes_sorted]))
print(" - biomarkers_top10_by_severity.csv")