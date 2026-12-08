# -*- coding: utf-8 -*-
"""Evaluate single-strain benchmarks and the configured DMoE comparisons."""

import os
import io
import sys
import time
import copy
import warnings
import itertools
import numpy as np
import pandas as pd

from scipy.special import erf
from scipy.stats import spearmanr
from scipy import stats

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, median_absolute_error,
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    average_precision_score, brier_score_loss, log_loss, confusion_matrix,
    f1_score, matthews_corrcoef
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    import matplotlib.pyplot as plt
    HAS_PLT = True
except Exception:
    HAS_PLT = False

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

warnings.simplefilter("ignore")

# Configuration
STRAINS = ["H1N1", "H3N2", "B"]
SHEET_NAME = os.environ.get("DMOE_SHEET", '免疫原性数据 (2)')

THRESH_NEG = 10.0
POST_CUT = 40.0
FOLD_INCREASE = 4.0

LOG_4 = float(np.log(4.0))
LOG_40 = float(np.log(40.0))

# Baseline titer routing threshold
ROUTE_PRE_CUT = 40.0
ROUTE_LOG_CUT = float(np.log(ROUTE_PRE_CUT))

SEED = 42

OUTPUT_DIR = os.environ.get("DMOE_OUTPUT_DIR", "outputs")
DATA_DIR = os.environ.get("DMOE_DATA_DIR", "inputs")
PATHS = {year: os.path.join(DATA_DIR, f"{year}.xlsx") for year in (2012, 2014, 2015)}

# Gradient boosting parameter grid
GBM_PARAM_GRID = [
    {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.03},
    {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.03},
    {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.05},
    {'n_estimators': 400, 'max_depth': 3, 'learning_rate': 0.03},
    {'n_estimators': 400, 'max_depth': 4, 'learning_rate': 0.03},
]

NN_CONFIG = {
    "embed_dim": 16,
    "n_heads": 4,
    "n_layers": 3,
    "dropout": 0.30,
    "leaf_embed_dim": 32,
    "ff_dim": 128,
    "mlp_hidden1": 128,
    "mlp_hidden2": 64,
    "weight_decay": 5e-4,
    "lr": 1e-3,
    "batch_size": 64,
    "max_epochs": 120,
    "patience": 10,
    "min_delta": 1e-4,
    "sigma_floor": 0.10,
    "lambda_cls": 0.50,
}

# Standalone TabTransformer settings
TABTR_BM_CONFIG = {
    "embed_dim": 16,
    "n_heads": 4,
    "n_layers": 3,
    "dropout": 0.30,
    "ff_dim": 128,
    "mlp_hidden1": 128,
    "mlp_hidden2": 64,
    "weight_decay": 5e-4,
    "lr": 1e-3,
    "batch_size": 64,
    "max_epochs": 120,
    "patience": 10,
    "min_delta": 1e-4,
    "lambda_cls": 0.50,
}

MIN_HEAD_N_TRAIN = 60
MIN_HEAD_N_VAL = 30

# Comparator settings
N_SPLITS = 5
THR_SELECT_METRIC = "acc"
APPLY_PLATT_TO_BENCHMARKS = True

# Columns for the main and diagnostic tables
MAIN_COLS = [
    "Strain","Model","FeatMode","Train_n","Test_n",
    "Int_R2","Ext_R2",
    "Int_RMSE","Ext_RMSE",
    "Int_FoldErr","Ext_FoldErr",
    "Int_Ser_AUC","Ext_Ser_AUC",
    "Ext_Ser_Acc","Thr_oof",
    "Beta_fusion","Bias_logpost"
]

APPENDIX_COLS = [
    # Regression diagnostics
    "Int_MAE","Ext_MAE","Int_MedAE","Ext_MedAE",
    "Int_Spearman","Ext_Spearman",
    "Int_Cover95","Ext_Cover95",
    "Int_FoldErr_Lancet","Ext_FoldErr_Lancet",
    # Classification diagnostics
    "Ext_Ser_BalAcc","Ext_Ser_PRAUC",
    "Ext_Ser_F1","Ext_Ser_MCC",
    "Ext_Ser_PPV","Ext_Ser_NPV",
    "Ext_Ser_Brier","Ext_Ser_ECE","Ext_Ser_LogLoss",
    "Ext_Ser_TPR","Ext_Ser_TNR",
    # Model fitting settings
    "Alpha_neg_mean","Alpha_pos_mean","Beta_fusion","Bias_logpost",
]

# Bootstrap settings
N_BOOT = 2000
BOOT_SEED = 2025

# Strain-specific feature settings
VIRAL_WEIGHT_BY_STRAIN = {"H3N2": 0.25}
DROP_YEAR_WHEN_VIRAL_FOR_STRAIN = {"H3N2": True}

# Logging
class Logger(object):
    def __init__(self):
        self.terminal = sys.stdout
        self.log = io.StringIO()

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def get_content(self):
        return self.log.getvalue()

logger = Logger()
sys.stdout = logger

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Normal distribution probabilities
def norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def prob_geq(mu, sigma, thr):
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = (thr - mu) / np.maximum(1e-8, sigma)
    return 1.0 - norm_cdf(z)

# Load precomputed sequence covariates



from ha_features import load_ha_features

def generate_viral_features():
    return load_ha_features()

# Load data, build features, and define outcomes
def derive_seroconversion(pre_titer, post_titer, pre_pos_cut=10, post_cut=40, fold_increase=4):
    if pd.isna(pre_titer) or pd.isna(post_titer):
        return np.nan
    if pre_titer < pre_pos_cut:
        return 1.0 if post_titer >= post_cut else 0.0
    else:
        return 1.0 if post_titer >= fold_increase * pre_titer else 0.0

def load_and_prepare_data(paths, df_viral, age_filter="all"):
    df_list = []
    for year, path in paths.items():
        if not os.path.exists(path):
            print(f"[WARN] missing: {path}")
            continue
        df = pd.read_excel(path, sheet_name=SHEET_NAME)

        if age_filter == "infant":
            if "年龄（岁）" in df.columns:
                df = df[df["年龄（岁）"] < 3].copy()
            if df.empty:
                continue

        rename_dict = {
            '性别': 'Sex',
            '年龄（月）': 'Age_months',
            '年龄（岁）': 'Age_years',
            '试验分组': 'Group',
            'BMI (kg/m^2)': 'BMI'
        }
        for s in STRAINS:
            rename_dict[f'{s}1'] = f'{s}_pre'
            rename_dict[f'{s}2'] = f'{s}_post'
            rename_dict[f'{s}11'] = f'{s}_pre'
            rename_dict[f'{s}12'] = f'{s}_post'

        df.rename(columns={k: v for k, v in rename_dict.items() if k in df.columns}, inplace=True)

        df["year"] = year
        df['age_group'] = np.where(df.get('Age_years', 99) < 3, 'Infant', 'Adult')

        titer_cols = [f"{s}_{t}" for s in STRAINS for t in ["pre", "post"]]
        for col in titer_cols:
            if col in df.columns:
                df[f"{col}_lt10"] = (df[col].astype(str) == "<10").astype(int)
                df[col] = pd.to_numeric(df[col].replace("<10", 5.0), errors="coerce")

        need_cols = [c for c in (titer_cols + ["Age_years", "Sex"]) if c in df.columns]
        df.dropna(subset=need_cols, inplace=True)

        for s in STRAINS:
            if f"{s}_pre" in df.columns:
                df[f"{s}_log_pre"] = df[f"{s}_pre"].apply(lambda x: np.log(x) if x > 0 else np.nan)
            if f"{s}_post" in df.columns:
                df[f"{s}_log_post"] = df[f"{s}_post"].apply(lambda x: np.log(x) if x > 0 else np.nan)
            if f"{s}_log_pre" in df.columns and f"{s}_log_post" in df.columns:
                df[f"{s}_log_fold"] = df[f"{s}_log_post"] - df[f"{s}_log_pre"]

            if f"{s}_pre" in df.columns and f"{s}_post" in df.columns:
                df[f"{s}_seroconv"] = df.apply(
                    lambda r: derive_seroconversion(r[f"{s}_pre"], r[f"{s}_post"]),
                    axis=1
                )

        for s in STRAINS:
            if f"{s}_seroconv" in df.columns:
                df.dropna(subset=[f"{s}_seroconv"], inplace=True)

        df["Birth_Year"] = df["year"] - df["Age_years"]
        df["Inject_History_Proxy"] = df["Age_years"].apply(lambda x: np.log1p(x))

        df_list.append(df)

    if not df_list:
        return None

    df_all = pd.concat(df_list, ignore_index=True)

    # Join sequence covariates by strain and year
    pca_cols = [c for c in df_viral.columns if c.startswith("Seq_PC")]
    for strain in STRAINS:
        df_s = df_viral[df_viral["Strain"] == strain].copy()
        if df_s.empty:
            continue
        rename_map = {c: f"{strain}_{c}" for c in pca_cols}
        df_s = df_s.rename(columns=rename_map).drop(columns=["Strain", "Strain_Name"], errors="ignore")
        df_all = pd.merge(df_all, df_s[["year"] + list(rename_map.values())], on="year", how="left")
        for c in rename_map.values():
            if c in df_all.columns:
                df_all[c] = df_all[c].fillna(0)

    # Summarize baseline titers across strains
    log_pre_cols = [f"{s}_log_pre" for s in STRAINS if f"{s}_log_pre" in df_all.columns]
    if log_pre_cols:
        df_all["max_log_pre"] = df_all[log_pre_cols].max(axis=1)
        df_all["mean_log_pre"] = df_all[log_pre_cols].mean(axis=1)

    df_all["Birth_Era"] = pd.cut(
        df_all["Birth_Year"],
        bins=[-np.inf, 1957, 1968, 1977, 2009, np.inf],
        labels=["Pre-57", "H2N2", "H3N2-Era1", "H1N1-Re", "Pandemic"]
    ).astype(object).fillna("Pandemic")

    df_all["Birth_Era_Code"] = LabelEncoder().fit_transform(df_all["Birth_Era"].astype(str))
    df_all["Group"] = df_all["Group"].fillna("Unknown")

    for s in STRAINS:
        if f"{s}_log_pre" not in df_all.columns:
            continue
        df_all[f"{s}_is_baseline_negative"] = (df_all[f"{s}_pre"] < THRESH_NEG).astype(int)
        df_all[f"{s}_log_pre_sq"] = df_all[f"{s}_log_pre"] ** 2
        df_all[f"{s}_inter_hist"] = df_all[f"{s}_log_pre"] * df_all["Inject_History_Proxy"]
        df_all[f"{s}_neg_x_era"] = df_all[f"{s}_is_baseline_negative"] * df_all["Birth_Era_Code"]
        try:
            df_all[f"{s}_pre_group"] = pd.cut(
                df_all[f"{s}_pre"], bins=[-1, 9, 39, 159, 999999],
                labels=["Neg", "Low", "Med", "High"]
            ).astype(object)
        except Exception:
            df_all[f"{s}_pre_group"] = "Unknown"

        # Add baseline titers from the other strains
        for o in [x for x in STRAINS if x != s]:
            if f"{o}_log_pre" in df_all.columns:
                df_all[f"{s}_cross_{o}"] = df_all[f"{o}_log_pre"]
            else:
                df_all[f"{s}_cross_{o}"] = 0.0

    df_all.fillna(0, inplace=True)
    return df_all

# Evaluation metrics
def compute_fold_error(actual_linear, predicted_linear):
    actual = np.array(actual_linear, dtype=float)
    predicted = np.array(predicted_linear, dtype=float)
    eps = 1e-9
    actual = np.maximum(actual, eps)
    predicted = np.maximum(predicted, eps)
    fold = np.maximum(predicted / actual, actual / predicted)
    return float(np.median(fold))

def folderr_lancet_from_log_rmse(rmse_log, log_base="ln"):
    rmse_log = float(rmse_log)
    if log_base.lower() == "log10":
        return float(10 ** rmse_log)
    return float(np.exp(rmse_log))

def expected_calibration_error(y_true, p, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        acc_bin = y_true[mask].mean()
        conf_bin = p[mask].mean()
        ece += (mask.sum() / len(p)) * abs(acc_bin - conf_bin)
    return float(ece)

def calibration_slope_intercept(y_true, p):
    """Fit a logistic calibration intercept and slope."""
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        lr = LogisticRegression(solver="lbfgs", max_iter=5000)
        lr.fit(x, y_true)
        a = float(lr.intercept_[0])
        b = float(lr.coef_[0][0])
        return a, b
    except Exception:
        return np.nan, np.nan

def metrics_binary_full(y_true, p, thr=0.5, ece_bins=15):
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)

    out = {}
    if len(np.unique(y_true)) == 2:
        out["AUC"] = float(roc_auc_score(y_true, p))
        out["PRAUC"] = float(average_precision_score(y_true, p))
    else:
        out["AUC"] = np.nan
        out["PRAUC"] = np.nan

    out["Acc"] = float(accuracy_score(y_true, pred))
    out["BalAcc"] = float(balanced_accuracy_score(y_true, pred))
    out["F1"] = float(f1_score(y_true, pred)) if len(np.unique(y_true)) == 2 else np.nan
    out["MCC"] = float(matthews_corrcoef(y_true, pred)) if len(np.unique(y_true)) == 2 else np.nan
    out["Brier"] = float(brier_score_loss(y_true, p))
    try:
        out["LogLoss"] = float(log_loss(y_true, np.clip(p, 1e-7, 1 - 1e-7)))
    except Exception:
        out["LogLoss"] = np.nan
    out["ECE"] = float(expected_calibration_error(y_true, p, n_bins=ece_bins))

    a, b = calibration_slope_intercept(y_true, p)
    out["Cal_Intercept"] = a
    out["Cal_Slope"] = b

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        out["TPR"] = tp / max(1, tp + fn)  # Sensitivity
        out["TNR"] = tn / max(1, tn + fp)  # Specificity
        out["PPV"] = tp / max(1, tp + fp)  # Precision
        out["NPV"] = tn / max(1, tn + fn)
    except Exception:
        out["TPR"] = np.nan
        out["TNR"] = np.nan
        out["PPV"] = np.nan
        out["NPV"] = np.nan

    return out

def metrics_regression_logpost(y_true_log_post, pred_mu_log_post, pred_sigma=None):
    y_true = np.asarray(y_true_log_post, dtype=float)
    y_pred = np.asarray(pred_mu_log_post, dtype=float)

    out = {}
    out["R2"] = float(r2_score(y_true, y_pred))
    out["RMSE"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    out["MAE"] = float(mean_absolute_error(y_true, y_pred))
    out["MedAE"] = float(median_absolute_error(y_true, y_pred))

    out["FoldErr"] = compute_fold_error(np.exp(y_true), np.exp(y_pred))
    out["FoldErr_Lancet"] = folderr_lancet_from_log_rmse(out["RMSE"], log_base="ln")

    try:
        out["Spearman"] = float(spearmanr(y_true, y_pred).correlation)
    except Exception:
        out["Spearman"] = np.nan

    if pred_sigma is not None:
        sig = np.asarray(pred_sigma, dtype=float)
        z = np.abs(y_true - y_pred) / np.maximum(sig, 1e-8)
        out["Cover95"] = float(np.mean(z <= 1.96))
    else:
        out["Cover95"] = np.nan

    return out

def choose_threshold(y_true, p, metric="acc"):
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    best_thr, best_val = 0.5, -1e18
    for thr in np.linspace(0.05, 0.95, 19):
        pred = (p >= thr).astype(int)
        if metric.lower() == "balacc":
            val = balanced_accuracy_score(y_true, pred)
        else:
            val = accuracy_score(y_true, pred)
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr, float(best_val)

def platt_calibrate(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y).astype(int)
    lr = LogisticRegression(solver="lbfgs", max_iter=2000)
    lr.fit(logit, y)
    return lr

def platt_apply(p, lr):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return lr.predict_proba(logit)[:, 1]

# Bootstrap confidence intervals
def bootstrap_ci_metric(y_true, y_pred, metric_fn, n_boot=2000, seed=2025):
    """Return the bootstrap mean and interval for one metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 2:
        m = float(metric_fn(y_true, y_pred))
        return m, (np.nan, np.nan)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    vals = np.array(vals, dtype=float)
    return float(np.mean(vals)), (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

def paired_bootstrap_delta_ci(y_true, pred_a, pred_b, metric_fn, n_boot=2000, seed=2025):
    """Return the paired bootstrap difference and interval for two predictions."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)
    if n <= 2:
        d = float(metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))
        return d, (np.nan, np.nan)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas.append(float(metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])))
    deltas = np.array(deltas, dtype=float)
    return float(np.mean(deltas)), (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)))

# DeLong test for paired AUCs
def _compute_midrank(x):
    x = np.asarray(x)
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2

def _fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)

    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    s = sx / m + sy / n
    return aucs, s

def delong_pvalue(y_true, p1, p2):
    """Compute the two-sided DeLong p-value for the AUC difference."""
    y_true = np.asarray(y_true).astype(int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    if len(np.unique(y_true)) != 2:
        return np.nan
    order = np.argsort(-y_true)  # Order positive outcomes before negatives
    y_sorted = y_true[order]
    p1_sorted = p1[order]
    p2_sorted = p2[order]
    m = int(y_sorted.sum())
    if m == 0 or m == len(y_sorted):
        return np.nan
    preds = np.vstack([p1_sorted, p2_sorted])
    aucs, s = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 1e-12:
        return 1.0
    z = diff / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(p)

# Select predictors by strain and input set
def build_features_for_strain(df, strain, mode="single"):
    """Select target-strain or full predictors and apply the strain-specific year rule."""
    base_common = ["Age_months", "Sex", "age_group", "BMI", "Birth_Year", "Birth_Era", "Group", "year"]

    strain_spec = [f"{strain}_{f}" for f in
                   ["log_pre", "is_baseline_negative", "neg_x_era", "log_pre_sq", "inter_hist", "pre_group"]]
    if f"{strain}_pre_lt10" in df.columns:
        strain_spec.append(f"{strain}_pre_lt10")
    if f"{strain}_post_lt10" in df.columns:
        strain_spec.append(f"{strain}_post_lt10")

    viral_cols = [c for c in df.columns if c.startswith(f"{strain}_Seq_PC")]

    # Exclude year from H3N2 inputs when sequence covariates are included
    if strain in DROP_YEAR_WHEN_VIRAL_FOR_STRAIN and DROP_YEAR_WHEN_VIRAL_FOR_STRAIN[strain]:
        if len(viral_cols) > 0:
            base_common = [c for c in base_common if c != "year"]

    feats = base_common + strain_spec + viral_cols

    if mode == "full":
        for col in ["mean_log_pre", "max_log_pre"]:
            if col in df.columns:
                feats.append(col)
        for o in [x for x in STRAINS if x != strain]:
            c = f"{strain}_cross_{o}"
            if c in df.columns:
                feats.append(c)

    feats = [c for c in list(dict.fromkeys(feats)) if c in df.columns]
    return feats

# Define the standalone TabTransformer
class TabTransformerBaseline(nn.Module):
    """Encode categorical and continuous inputs for regression and classification."""
    def __init__(self, cat_dims, n_cont,
                 embed_dim=16, n_heads=4, n_layers=3, dropout=0.3,
                 ff_dim=128, mlp_hidden1=128, mlp_hidden2=64):
        super().__init__()
        self.cat_dims = cat_dims

        self.cat_embeds = nn.ModuleList([nn.Embedding(c, embed_dim) for c in cat_dims])
        self.cont_norm = nn.LayerNorm(n_cont) if n_cont > 0 else None

        if len(cat_dims) > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=n_heads, dropout=dropout,
                batch_first=True, dim_feedforward=ff_dim
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            cat_out_dim = len(cat_dims) * embed_dim
        else:
            self.transformer = None
            cat_out_dim = 0

        in_dim = cat_out_dim + n_cont

        self.backbone = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden1, mlp_hidden2), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head_reg = nn.Linear(mlp_hidden2, 1)
        self.head_cls = nn.Linear(mlp_hidden2, 1)

    def forward(self, x_cat, x_cont):
        if len(self.cat_dims) > 0:
            embs = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1)
            ctx = self.transformer(embs)
            flat_cat = ctx.flatten(1)
        else:
            flat_cat = torch.zeros((x_cont.size(0), 0), device=x_cont.device)

        if self.cont_norm is not None:
            x_cont = self.cont_norm(x_cont)

        x = torch.cat([flat_cat, x_cont], dim=1)
        h = self.backbone(x)
        y_reg = self.head_reg(h)
        y_logit = self.head_cls(h)
        return y_reg, y_logit

def _bm_build_preprocessors(X_train):
    cat_cols = [c for c in X_train.columns
                if (X_train[c].dtype == "object") or ("group" in c.lower()) or ("era" in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]

    le_dict = {}
    cat_dims = []
    for c in cat_cols:
        le = LabelEncoder().fit(X_train[c].astype(str))
        le_dict[c] = le
        cat_dims.append(len(le.classes_) + 1)

    scaler = None
    if cont_cols:
        scaler = StandardScaler().fit(X_train[cont_cols])

    return cat_cols, cont_cols, le_dict, cat_dims, scaler

def _bm_transform_cat(df, cat_cols, le_dict):
    if len(cat_cols) == 0:
        return np.zeros((len(df), 0), dtype=np.int64)
    x = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for i, c in enumerate(cat_cols):
        le = le_dict[c]
        vals = df[c].astype(str).values
        x[:, i] = [le.transform([v])[0] if v in le.classes_ else len(le.classes_) for v in vals]
    return x

def _bm_transform_cont(df, cont_cols, scaler):
    if len(cont_cols) == 0:
        return np.zeros((len(df), 0), dtype=np.float32)
    return scaler.transform(df[cont_cols]).astype(np.float32)

def train_tabtransformer_baseline(
    X_train, y_reg, y_cls, X_pred,
    sample_weight=None,
    seed=42
):
    """Fit the standalone model and predict log-fold changes and probabilities."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cat_cols, cont_cols, le_dict, cat_dims, scaler = _bm_build_preprocessors(X_train)

    xtr_cat = _bm_transform_cat(X_train, cat_cols, le_dict)
    xtr_cont = _bm_transform_cont(X_train, cont_cols, scaler)
    xpd_cat = _bm_transform_cat(X_pred, cat_cols, le_dict)
    xpd_cont = _bm_transform_cont(X_pred, cont_cols, scaler)

    ytr_reg = torch.FloatTensor(np.asarray(y_reg, dtype=float)).view(-1, 1)
    ytr_cls = torch.FloatTensor(np.asarray(y_cls, dtype=float)).view(-1, 1)

    if sample_weight is None:
        wtr = torch.ones((len(X_train), 1), dtype=torch.float32)
    else:
        wtr = torch.FloatTensor(np.asarray(sample_weight, dtype=float)).reshape(-1, 1)

    ds = TensorDataset(
        torch.LongTensor(xtr_cat),
        torch.FloatTensor(xtr_cont),
        ytr_reg, ytr_cls, wtr
    )
    loader = DataLoader(ds, batch_size=TABTR_BM_CONFIG["batch_size"], shuffle=True)

    model = TabTransformerBaseline(
        cat_dims=cat_dims,
        n_cont=len(cont_cols),
        embed_dim=TABTR_BM_CONFIG["embed_dim"],
        n_heads=TABTR_BM_CONFIG["n_heads"],
        n_layers=TABTR_BM_CONFIG["n_layers"],
        dropout=TABTR_BM_CONFIG["dropout"],
        ff_dim=TABTR_BM_CONFIG["ff_dim"],
        mlp_hidden1=TABTR_BM_CONFIG["mlp_hidden1"],
        mlp_hidden2=TABTR_BM_CONFIG["mlp_hidden2"]
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=TABTR_BM_CONFIG["lr"], weight_decay=TABTR_BM_CONFIG["weight_decay"])
    mse = nn.MSELoss(reduction="none")
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_loss = 1e18
    best_w = copy.deepcopy(model.state_dict())
    bad = 0

    # Monitor training loss for early stopping
    for ep in range(TABTR_BM_CONFIG["max_epochs"]):
        model.train()
        total = 0.0
        denom = 0.0
        for xc, xn, yr, yc, ww in loader:
            xc = xc.to(device)
            xn = xn.to(device)
            yr = yr.to(device)
            yc = yc.to(device)
            ww = ww.to(device)

            opt.zero_grad()
            pr_reg, pr_logit = model(xc, xn)

            loss_reg = (mse(pr_reg, yr) * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
            loss_cls = (bce(pr_logit, yc) * ww).sum() / torch.clamp(ww.sum(), min=1e-8)

            loss = loss_reg + TABTR_BM_CONFIG["lambda_cls"] * loss_cls
            loss.backward()
            opt.step()

            total += loss.item()
            denom += 1.0

        train_loss = total / max(1.0, denom)

        if train_loss < best_loss - TABTR_BM_CONFIG["min_delta"]:
            best_loss = train_loss
            best_w = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= TABTR_BM_CONFIG["patience"]:
                break

    model.load_state_dict(best_w)
    model.eval()

    with torch.no_grad():
        xc = torch.LongTensor(xpd_cat).to(device)
        xn = torch.FloatTensor(xpd_cont).to(device)
        pr_reg, pr_logit = model(xc, xn)
        pred_reg = pr_reg.detach().cpu().numpy().flatten()
        pred_prob = torch.sigmoid(pr_logit).detach().cpu().numpy().flatten()

    return pred_reg, pred_prob

# Fit and evaluate single-strain benchmarks
def train_benchmark_model(name, X_train, y_train_reg, y_train_cls, X_pred, w_train):
    if name == "TabTransformer":
        return train_tabtransformer_baseline(
            X_train, y_train_reg, y_train_cls, X_pred,
            sample_weight=w_train,
            seed=SEED
        )

    cat_cols = [c for c in X_train.columns if (X_train[c].dtype == "object") or ("group" in c.lower()) or ("era" in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), cont_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    if name == "Lasso":
        reg = Pipeline([('pre', preprocessor), ('m', Lasso(alpha=0.01, random_state=SEED))])
        clf = Pipeline([('pre', preprocessor), ('m', LogisticRegression(max_iter=2000, solver="lbfgs"))])
    elif name == "RandomForest":
        reg = Pipeline([('pre', preprocessor),
                        ('m', RandomForestRegressor(n_estimators=500, max_depth=14, n_jobs=-1, random_state=SEED))])
        clf = Pipeline([('pre', preprocessor),
                        ('m', RandomForestClassifier(n_estimators=500, max_depth=14, n_jobs=-1, random_state=SEED))])
    elif name == "LightGBM" and HAS_LGBM:
        reg = Pipeline([('pre', preprocessor),
                        ('m', LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=31,
                                           subsample=0.9, colsample_bytree=0.9,
                                           random_state=SEED, verbose=-1))])
        clf = Pipeline([('pre', preprocessor),
                        ('m', LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=31,
                                             subsample=0.9, colsample_bytree=0.9,
                                             random_state=SEED, verbose=-1))])
    else:
        return None

    reg.fit(X_train, y_train_reg, m__sample_weight=w_train)
    clf.fit(X_train, y_train_cls, m__sample_weight=w_train)

    pred_reg = reg.predict(X_pred)
    pred_prob = clf.predict_proba(X_pred)[:, 1]
    return pred_reg, pred_prob

def run_benchmarks(df_train_pool, df_test, df_calib, pred_store=None):
    """Evaluate benchmarks and collect external predictions for comparison."""
    print("\n>>> [Benchmarks] Single-Strain inputs ...")
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    bm_names = ["Lasso", "RandomForest", "TabTransformer"]
    if HAS_LGBM:
        bm_names.append("LightGBM")

    all_rows = []

    for strain in STRAINS:
        target_fold = f"{strain}_log_fold"
        post_col = f"{strain}_log_post"
        ser_col = f"{strain}_seroconv"
        if target_fold not in df_train_pool.columns:
            continue

        feats = build_features_for_strain(df_train_pool, strain, mode="single")

        X = df_train_pool[feats].reset_index(drop=True)
        y_reg = df_train_pool[target_fold].reset_index(drop=True)
        y_cls = df_train_pool[ser_col].astype(int).reset_index(drop=True)

        base_w = df_train_pool["year"].apply(lambda y: 3.0 if y == 2014 else 1.0).values
        neg_w = df_train_pool[f"{strain}_is_baseline_negative"].apply(lambda x: 1.5 if x == 1 else 1.0).values
        w = (base_w * neg_w).astype(float)

        X_ext = df_test[feats].reset_index(drop=True)
        y_ext_cls = df_test[ser_col].astype(int).values

        X_cal = df_calib[feats].reset_index(drop=True) if (df_calib is not None and len(df_calib)) else None
        y_cal = df_calib[ser_col].astype(int).values if (df_calib is not None and len(df_calib)) else None

        for name in bm_names:
            print(f"  - {strain} | {name}")

            oof_pred_fold = np.zeros(len(X), dtype=float)
            oof_pred_prob = np.zeros(len(X), dtype=float)

            for tr, va in kf.split(X):
                out = train_benchmark_model(
                    name,
                    X.iloc[tr], y_reg.iloc[tr], y_cls.iloc[tr],
                    X.iloc[va], w[tr]
                )
                if out is None:
                    continue
                pr_f, pr_p = out
                oof_pred_fold[va] = pr_f
                oof_pred_prob[va] = pr_p

            thr_oof, _ = choose_threshold(y_cls.values, oof_pred_prob, metric=THR_SELECT_METRIC)

            platt_model = None
            if APPLY_PLATT_TO_BENCHMARKS and (X_cal is not None) and (len(X_cal) > 0) and (len(np.unique(y_cal)) == 2):
                out_cal = train_benchmark_model(name, X, y_reg, y_cls, X_cal, w)
                if out_cal is not None:
                    _, p_cal = out_cal
                    try:
                        platt_model = platt_calibrate(p_cal, y_cal)
                    except Exception:
                        platt_model = None

            # Summarize out-of-fold predictions
            pred_logpost_int = df_train_pool[f"{strain}_log_pre"].values + oof_pred_fold
            m_reg_int = metrics_regression_logpost(df_train_pool[post_col].values, pred_logpost_int, pred_sigma=None)

            p_int = oof_pred_prob.copy()
            if platt_model is not None:
                try:
                    p_int = platt_apply(p_int, platt_model)
                except Exception:
                    pass
            m_ser_int = metrics_binary_full(y_cls.values, p_int, thr=thr_oof)

            # Refit and evaluate the external cohort
            out_ext = train_benchmark_model(name, X, y_reg, y_cls, X_ext, w)
            if out_ext is None:
                continue
            pr_fold_ext, p_ext = out_ext

            pred_logpost_ext = df_test[f"{strain}_log_pre"].values + pr_fold_ext
            m_reg_ext = metrics_regression_logpost(df_test[post_col].values, pred_logpost_ext, pred_sigma=None)

            if platt_model is not None:
                try:
                    p_ext = platt_apply(p_ext, platt_model)
                except Exception:
                    pass
            m_ser_ext = metrics_binary_full(y_ext_cls, p_ext, thr=thr_oof)

            model_key = f"BM_{name}(Single)"
            all_rows.append({
                "Strain": strain,
                "Model": model_key,
                "FeatMode": "single",
                "Train_n": int(len(df_train_pool)),
                "Test_n": int(len(df_test)),
                "Thr_oof": float(thr_oof),

                "Int_R2": m_reg_int["R2"],
                "Ext_R2": m_reg_ext["R2"],
                "Int_RMSE": m_reg_int["RMSE"],
                "Ext_RMSE": m_reg_ext["RMSE"],
                "Int_FoldErr": m_reg_int["FoldErr"],
                "Ext_FoldErr": m_reg_ext["FoldErr"],
                "Int_FoldErr_Lancet": m_reg_int["FoldErr_Lancet"],
                "Ext_FoldErr_Lancet": m_reg_ext["FoldErr_Lancet"],
                "Int_MAE": m_reg_int["MAE"],
                "Ext_MAE": m_reg_ext["MAE"],
                "Int_MedAE": m_reg_int["MedAE"],
                "Ext_MedAE": m_reg_ext["MedAE"],
                "Int_Spearman": m_reg_int["Spearman"],
                "Ext_Spearman": m_reg_ext["Spearman"],
                "Int_Cover95": m_reg_int["Cover95"],
                "Ext_Cover95": m_reg_ext["Cover95"],

                "Int_Ser_AUC": m_ser_int["AUC"],
                "Ext_Ser_AUC": m_ser_ext["AUC"],
                "Int_Ser_PRAUC": m_ser_int["PRAUC"],
                "Ext_Ser_PRAUC": m_ser_ext["PRAUC"],
                "Ext_Ser_Acc": m_ser_ext["Acc"],
                "Ext_Ser_BalAcc": m_ser_ext["BalAcc"],
                "Ext_Ser_F1": m_ser_ext["F1"],
                "Ext_Ser_MCC": m_ser_ext["MCC"],
                "Ext_Ser_PPV": m_ser_ext["PPV"],
                "Ext_Ser_NPV": m_ser_ext["NPV"],
                "Ext_Ser_Brier": m_ser_ext["Brier"],
                "Ext_Ser_ECE": m_ser_ext["ECE"],
                "Ext_Ser_LogLoss": m_ser_ext["LogLoss"],
                "Ext_Ser_TPR": m_ser_ext["TPR"],
                "Ext_Ser_TNR": m_ser_ext["TNR"],
                "Ext_Ser_Cal_Intercept": m_ser_ext["Cal_Intercept"],
                "Ext_Ser_Cal_Slope": m_ser_ext["Cal_Slope"],

                "Bias_logpost": np.nan,
                "Beta_fusion": np.nan,
                "Alpha_neg_mean": np.nan,
                "Alpha_pos_mean": np.nan,
            })

            if pred_store is not None:
                pred_store[(strain, model_key)] = {
                    "y_logpost": df_test[post_col].values.astype(float),
                    "pred_logpost": pred_logpost_ext.astype(float),
                    "y_ser": y_ext_cls.astype(int),
                    "p_ser": p_ext.astype(float)
                }

    return pd.DataFrame(all_rows)

# Fit DMoE by baseline titer group
class TabTransformerGaussianMulti(nn.Module):
    def __init__(self, cat_dims, n_cont,
                 embed_dim=16, n_heads=4, n_layers=3, dropout=0.3,
                 max_leaves=5000, leaf_embed_dim=32,
                 ff_dim=128, mlp_hidden1=128, mlp_hidden2=64):
        super().__init__()
        self.cat_dims = cat_dims
        self.cat_embeds = nn.ModuleList([nn.Embedding(c, embed_dim) for c in cat_dims])
        self.cont_norm = nn.LayerNorm(n_cont) if n_cont > 0 else None

        self.leaf_embed = nn.Embedding(max_leaves, leaf_embed_dim)
        self.leaf_norm = nn.LayerNorm(leaf_embed_dim)

        if len(cat_dims) > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=n_heads, dropout=dropout,
                batch_first=True, dim_feedforward=ff_dim
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:
            self.transformer = None

        in_dim = len(cat_dims) * embed_dim + n_cont + leaf_embed_dim

        self.backbone = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden1, mlp_hidden2), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head_mu = nn.Linear(mlp_hidden2, 1)
        self.head_log_sigma = nn.Linear(mlp_hidden2, 1)
        self.head_ser_logit = nn.Linear(mlp_hidden2, 1)

    def forward(self, x_cat, x_cont, x_leaf):
        if len(self.cat_dims) > 0:
            embs = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1)
            ctx = self.transformer(embs)
            flat_cat = ctx.flatten(1)
        else:
            flat_cat = torch.zeros((x_cont.size(0), 0), device=x_cont.device)

        if self.cont_norm is not None:
            x_cont = self.cont_norm(x_cont)

        leaf_emb = self.leaf_embed(x_leaf).mean(dim=1)
        leaf_emb = self.leaf_norm(leaf_emb)

        x = torch.cat([flat_cat, x_cont, leaf_emb], dim=1)
        h = self.backbone(x)

        mu = self.head_mu(h)
        log_sigma = self.head_log_sigma(h)
        ser_logit = self.head_ser_logit(h)
        return mu, log_sigma, ser_logit

class GaussianNLL(nn.Module):
    def __init__(self, sigma_floor=0.1):
        super().__init__()
        self.sigma_floor = sigma_floor

    def forward(self, mu, log_sigma, y, w=None):
        sigma = torch.nn.functional.softplus(log_sigma) + self.sigma_floor
        z = (y - mu) / sigma
        nll = 0.5 * (z ** 2) + torch.log(sigma)
        if w is not None:
            nll = nll * w
            return nll.sum() / torch.clamp(w.sum(), min=1e-8)
        return nll.mean()

def build_preprocessors(X_train, cat_cols, cont_cols):
    pre_nn = {"le": {}, "scaler": None}
    pre_gb = {"le": {}}
    cat_dims = []
    if cat_cols:
        for c in cat_cols:
            le = LabelEncoder().fit(X_train[c].astype(str))
            pre_nn["le"][c] = le
            pre_gb["le"][c] = le
            cat_dims.append(len(le.classes_) + 1)
    if cont_cols:
        pre_nn["scaler"] = StandardScaler().fit(X_train[cont_cols])
    return pre_nn, pre_gb, cat_dims

def transform_cat(df, pre, cat_cols):
    x_cat = np.zeros((len(df), max(1, len(cat_cols))), dtype=np.int64)
    if cat_cols:
        for i, c in enumerate(cat_cols):
            le = pre["le"][c]
            vals = df[c].astype(str).values
            x_cat[:, i] = [le.transform([v])[0] if v in le.classes_ else len(le.classes_) for v in vals]
    return x_cat

def transform_cont(df, scaler, cont_cols):
    if cont_cols:
        return scaler.transform(df[cont_cols])
    return np.zeros((len(df), 0), dtype=np.float32)

def optimal_alpha_closed_form(mu_nn, mu_gb, y_true):
    mu_nn = np.asarray(mu_nn, dtype=float)
    mu_gb = np.asarray(mu_gb, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    d = mu_nn - mu_gb
    denom = float(np.sum(d * d))
    if denom <= 1e-12:
        return 0.5
    a = float(np.sum(d * (y_true - mu_gb)) / denom)
    return float(np.clip(a, 0.0, 1.0))

def train_one_head_gaussian_multitask(
    X_train, y_train_fold, y_train_ser,
    X_val, y_val_fold, y_val_ser,
    weights_train,
    viral_cols=None,
    viral_weight_nn=1.0,
    seed=42
):
    """Fit one routing head using tree leaf embeddings and tabular inputs."""
    set_seed(seed)

    cat_cols = [c for c in X_train.columns
                if (X_train[c].dtype == "object") or ("group" in c.lower()) or ("era" in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]

    pre_nn, pre_gb, cat_dims = build_preprocessors(X_train, cat_cols, cont_cols)

    # Fit the gradient boosting regressor
    X_tr_gb = X_train.copy()
    X_va_gb = X_val.copy()
    for c in cat_cols:
        le = pre_gb["le"][c]
        X_tr_gb[c] = X_tr_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        X_va_gb[c] = X_va_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

    best_cfg, best_val = None, 1e18
    if len(X_train) > 50:
        for cfg in GBM_PARAM_GRID:
            tmp = GradientBoostingRegressor(random_state=seed, loss="squared_error", **cfg)
            tmp.fit(X_tr_gb, y_train_fold, sample_weight=weights_train)
            pred = tmp.predict(X_va_gb)
            mse = float(mean_squared_error(y_val_fold.values, pred))
            if mse < best_val:
                best_val = mse
                best_cfg = cfg
    else:
        best_cfg = {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.03}

    model_gb = GradientBoostingRegressor(random_state=seed, loss="squared_error", **best_cfg)
    model_gb.fit(X_tr_gb, y_train_fold, sample_weight=weights_train)

    leaf_tr = model_gb.apply(X_tr_gb).astype(np.int64)
    leaf_va = model_gb.apply(X_va_gb).astype(np.int64)

    # Initialize the neural network
    xtr_cat = transform_cat(X_train, pre_nn, cat_cols)
    xva_cat = transform_cat(X_val, pre_nn, cat_cols)
    xtr_cont = transform_cont(X_train, pre_nn["scaler"], cont_cols)
    xva_cont = transform_cont(X_val, pre_nn["scaler"], cont_cols)

    # Weight sequence covariates after standardization
    viral_cont_idx = []
    if viral_cols is not None and len(viral_cols) > 0:
        viral_cont_idx = [cont_cols.index(c) for c in viral_cols if c in cont_cols]
        if len(viral_cont_idx) > 0 and float(viral_weight_nn) != 1.0:
            xtr_cont[:, viral_cont_idx] = xtr_cont[:, viral_cont_idx] * float(viral_weight_nn)
            xva_cont[:, viral_cont_idx] = xva_cont[:, viral_cont_idx] * float(viral_weight_nn)

    ytr = torch.FloatTensor(y_train_fold.values).view(-1, 1)
    yva = torch.FloatTensor(y_val_fold.values).view(-1, 1)
    ytr_ser = torch.FloatTensor(y_train_ser.values).view(-1, 1)
    yva_ser = torch.FloatTensor(y_val_ser.values).view(-1, 1)
    wtr = torch.FloatTensor(weights_train.values).view(-1, 1)

    train_ds = TensorDataset(
        torch.LongTensor(xtr_cat),
        torch.FloatTensor(xtr_cont),
        torch.LongTensor(leaf_tr),
        ytr, ytr_ser, wtr
    )
    val_ds = TensorDataset(
        torch.LongTensor(xva_cat),
        torch.FloatTensor(xva_cont),
        torch.LongTensor(leaf_va),
        yva, yva_ser
    )

    train_loader = DataLoader(train_ds, batch_size=NN_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=NN_CONFIG["batch_size"] * 4, shuffle=False)

    model_nn = TabTransformerGaussianMulti(
        cat_dims=cat_dims, n_cont=len(cont_cols),
        embed_dim=NN_CONFIG["embed_dim"], n_heads=NN_CONFIG["n_heads"], n_layers=NN_CONFIG["n_layers"],
        dropout=NN_CONFIG["dropout"], max_leaves=5000, leaf_embed_dim=NN_CONFIG["leaf_embed_dim"],
        ff_dim=NN_CONFIG["ff_dim"], mlp_hidden1=NN_CONFIG["mlp_hidden1"], mlp_hidden2=NN_CONFIG["mlp_hidden2"]
    )

    opt = optim.AdamW(model_nn.parameters(), lr=NN_CONFIG["lr"], weight_decay=NN_CONFIG["weight_decay"])
    crit_reg = GaussianNLL(sigma_floor=NN_CONFIG["sigma_floor"])
    crit_cls = nn.BCEWithLogitsLoss(reduction="none")

    best_loss = 1e18
    best_w = copy.deepcopy(model_nn.state_dict())
    bad = 0

    for ep in range(NN_CONFIG["max_epochs"]):
        model_nn.train()
        for xc, xn, xl, yy, yser, ww in train_loader:
            opt.zero_grad()
            mu, log_sigma, ser_logit = model_nn(xc, xn, xl)

            loss_reg = crit_reg(mu, log_sigma, yy, w=ww)

            bce = crit_cls(ser_logit, yser)
            loss_cls = (bce * ww).sum() / torch.clamp(ww.sum(), min=1e-8)

            loss = loss_reg + NN_CONFIG["lambda_cls"] * loss_cls
            loss.backward()
            opt.step()

        model_nn.eval()
        vloss = 0.0
        with torch.no_grad():
            for xc, xn, xl, yy, yser in val_loader:
                mu, log_sigma, ser_logit = model_nn(xc, xn, xl)
                v_reg = crit_reg(mu, log_sigma, yy, w=None)
                v_cls = crit_cls(ser_logit, yser).mean()
                vloss += (v_reg + NN_CONFIG["lambda_cls"] * v_cls).item()
        vloss /= max(1, len(val_loader))

        if vloss < best_loss - NN_CONFIG["min_delta"]:
            best_loss = vloss
            best_w = copy.deepcopy(model_nn.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= NN_CONFIG["patience"]:
                break

    model_nn.load_state_dict(best_w)

    # Estimate the fusion weight on the validation fold
    model_nn.eval()
    with torch.no_grad():
        mu_va, _, _ = model_nn(
            torch.LongTensor(xva_cat),
            torch.FloatTensor(xva_cont),
            torch.LongTensor(leaf_va)
        )
        mu_va = mu_va.numpy().flatten()

    mu_gb_va = model_gb.predict(X_va_gb)
    alpha_head = optimal_alpha_closed_form(mu_va, mu_gb_va, y_val_fold.values)

    pkg = {
        "model_nn": model_nn,
        "model_gb": model_gb,
        "alpha": alpha_head,
        "pre_nn": pre_nn,
        "pre_gb": pre_gb,
        "cat_cols": cat_cols,
        "cont_cols": cont_cols,
        "viral_cont_idx": viral_cont_idx,
        "viral_weight_nn": float(viral_weight_nn),
    }
    return pkg

def predict_fold_distribution_and_directprob(X_df, pkg):
    """Return the neural and tree means, neural scale, and direct probability."""
    model_nn = pkg["model_nn"]
    model_gb = pkg["model_gb"]
    pre_nn = pkg["pre_nn"]
    pre_gb = pkg["pre_gb"]
    cat_cols = pkg["cat_cols"]
    cont_cols = pkg["cont_cols"]
    viral_cont_idx = pkg.get("viral_cont_idx", [])
    viral_weight_nn = pkg.get("viral_weight_nn", 1.0)

    X_gb = X_df.copy()
    for c in cat_cols:
        le = pre_gb["le"][c]
        X_gb[c] = X_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

    leaf = model_gb.apply(X_gb).astype(np.int64)
    mu_gb = model_gb.predict(X_gb)

    xcat = transform_cat(X_df, pre_nn, cat_cols)
    xcont = transform_cont(X_df, pre_nn["scaler"], cont_cols)

    if viral_cont_idx is not None and len(viral_cont_idx) > 0 and float(viral_weight_nn) != 1.0:
        xcont[:, viral_cont_idx] = xcont[:, viral_cont_idx] * float(viral_weight_nn)

    model_nn.eval()
    with torch.no_grad():
        mu_nn, log_sigma, ser_logit = model_nn(
            torch.LongTensor(xcat),
            torch.FloatTensor(xcont),
            torch.LongTensor(leaf)
        )
        mu_nn = mu_nn.numpy().flatten()
        sigma_nn = (torch.nn.functional.softplus(log_sigma) + NN_CONFIG["sigma_floor"]).numpy().flatten()
        p_ser_direct = torch.sigmoid(ser_logit).numpy().flatten()

    return mu_nn, mu_gb, sigma_nn, p_ser_direct

def infer_seroconv_from_fold(df, strain, mu_fold, sigma_fold, bias_logpost=0.0):
    log_pre = df[f"{strain}_log_pre"].values.astype(float)
    pre_titer = df[f"{strain}_pre"].values.astype(float)

    mu_log_post = log_pre + mu_fold - bias_logpost
    sigma_log_post = sigma_fold

    mask_sus = pre_titer < THRESH_NEG
    p_ser = np.zeros(len(df), dtype=float)

    p_ser[mask_sus] = prob_geq(mu_log_post[mask_sus], sigma_log_post[mask_sus], LOG_40)
    p_ser[~mask_sus] = prob_geq(mu_fold[~mask_sus], sigma_fold[~mask_sus], LOG_4)

    return {
        "mu_log_post": mu_log_post,
        "p_ser_analytic": np.clip(p_ser, 0.0, 1.0)
    }

def run_schemeC(df_train_pool, df_test, df_calib, feat_mode="full", tag="OurModel", pred_store=None):
    """Run cross-validation and external prediction for the configured DMoE inputs."""
    print(f"\n>>> [{tag}] Scheme C | feat_mode={feat_mode}")
    print(f"[Routing] log_pre < ln(40) => Neg-head; else Pos-head.")

    results = []
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for strain in STRAINS:
        target_fold = f"{strain}_log_fold"
        post_col = f"{strain}_log_post"
        ser_label = f"{strain}_seroconv"
        if target_fold not in df_train_pool.columns:
            continue

        feats = build_features_for_strain(df_train_pool, strain, mode=feat_mode)

        X = df_train_pool[feats].reset_index(drop=True)
        y_fold = df_train_pool[target_fold].reset_index(drop=True)
        y_ser = df_train_pool[ser_label].astype(int).reset_index(drop=True)

        viral_cols_in_feats = [c for c in X.columns if c.startswith(f"{strain}_Seq_PC")]

        viral_weight_this = float(VIRAL_WEIGHT_BY_STRAIN.get(strain, 1.0))
        viral_cols_for_weight = viral_cols_in_feats if (strain in VIRAL_WEIGHT_BY_STRAIN and len(viral_cols_in_feats) > 0) else None

        log_pre_route = df_train_pool[f"{strain}_log_pre"].reset_index(drop=True)
        route_mask_all = (log_pre_route.values.astype(float) < ROUTE_LOG_CUT)

        base_w = df_train_pool["year"].apply(lambda yy: 3.0 if yy == 2014 else 1.0).reset_index(drop=True)
        bw = df_train_pool[f"{strain}_is_baseline_negative"].apply(lambda z: 1.5 if z == 1 else 1.0).reset_index(drop=True)
        w = base_w * bw

        fold_pkgs = []
        oof_mu_fold = np.zeros(len(X), dtype=float)
        oof_sig_fold = np.zeros(len(X), dtype=float)
        oof_p_direct = np.zeros(len(X), dtype=float)

        for f, (tr_idx, va_idx) in enumerate(kf.split(X)):
            tr_neg = tr_idx[route_mask_all[tr_idx]]
            tr_pos = tr_idx[~route_mask_all[tr_idx]]
            va_neg = va_idx[route_mask_all[va_idx]]
            va_pos = va_idx[~route_mask_all[va_idx]]

            if (len(tr_neg) >= MIN_HEAD_N_TRAIN) and (len(va_neg) >= MIN_HEAD_N_VAL):
                pkg_neg = train_one_head_gaussian_multitask(
                    X.iloc[tr_neg].copy(), y_fold.iloc[tr_neg].copy(), y_ser.iloc[tr_neg].copy(),
                    X.iloc[va_neg].copy(), y_fold.iloc[va_neg].copy(), y_ser.iloc[va_neg].copy(),
                    w.iloc[tr_neg].copy(),
                    viral_cols=viral_cols_for_weight,
                    viral_weight_nn=viral_weight_this,
                    seed=SEED
                )
            else:
                pkg_neg = train_one_head_gaussian_multitask(
                    X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                    X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                    w.iloc[tr_idx].copy(),
                    viral_cols=viral_cols_for_weight,
                    viral_weight_nn=viral_weight_this,
                    seed=SEED
                )

            if (len(tr_pos) >= MIN_HEAD_N_TRAIN) and (len(va_pos) >= MIN_HEAD_N_VAL):
                pkg_pos = train_one_head_gaussian_multitask(
                    X.iloc[tr_pos].copy(), y_fold.iloc[tr_pos].copy(), y_ser.iloc[tr_pos].copy(),
                    X.iloc[va_pos].copy(), y_fold.iloc[va_pos].copy(), y_ser.iloc[va_pos].copy(),
                    w.iloc[tr_pos].copy(),
                    viral_cols=viral_cols_for_weight,
                    viral_weight_nn=viral_weight_this,
                    seed=SEED
                )
            else:
                pkg_pos = train_one_head_gaussian_multitask(
                    X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                    X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                    w.iloc[tr_idx].copy(),
                    viral_cols=viral_cols_for_weight,
                    viral_weight_nn=viral_weight_this,
                    seed=SEED
                )

            mu_blend_va = np.zeros(len(va_idx), dtype=float)
            sig_va = np.zeros(len(va_idx), dtype=float)
            pdir_va = np.zeros(len(va_idx), dtype=float)

            idx_map = {idx: k for k, idx in enumerate(va_idx)}

            if len(va_neg) > 0:
                mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X.iloc[va_neg].copy(), pkg_neg)
                a = pkg_neg["alpha"]
                mu_blend = a * mu_nn + (1 - a) * mu_gb
                for j, real_idx in enumerate(va_neg):
                    k = idx_map[real_idx]
                    mu_blend_va[k] = mu_blend[j]
                    sig_va[k] = sig[j]
                    pdir_va[k] = pdir[j]

            if len(va_pos) > 0:
                mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X.iloc[va_pos].copy(), pkg_pos)
                a = pkg_pos["alpha"]
                mu_blend = a * mu_nn + (1 - a) * mu_gb
                for j, real_idx in enumerate(va_pos):
                    k = idx_map[real_idx]
                    mu_blend_va[k] = mu_blend[j]
                    sig_va[k] = sig[j]
                    pdir_va[k] = pdir[j]

            oof_mu_fold[va_idx] = mu_blend_va
            oof_sig_fold[va_idx] = sig_va
            oof_p_direct[va_idx] = pdir_va

            fold_pkgs.append({"neg": pkg_neg, "pos": pkg_pos})
            print(f"  [{strain}] Fold {f+1}/{N_SPLITS} done. alpha_neg={pkg_neg['alpha']:.2f}, alpha_pos={pkg_pos['alpha']:.2f}", end="\r")

        print(f"\n  [{strain}] CV complete.")

        # Summarize out-of-fold predictions
        internal_inf = infer_seroconv_from_fold(df_train_pool.reset_index(drop=True), strain, oof_mu_fold, oof_sig_fold, bias_logpost=0.0)
        m_reg_int = metrics_regression_logpost(
            df_train_pool[post_col].values,
            internal_inf["mu_log_post"],
            pred_sigma=oof_sig_fold
        )

        y_ser_int = y_ser.values
        p_ser_analytic_int = internal_inf["p_ser_analytic"]

        # Select the probability fusion weight by out-of-fold AUC
        best_beta, best_auc = 0.5, -1.0
        for beta in np.linspace(0, 1, 11):
            p_mix = beta * oof_p_direct + (1 - beta) * p_ser_analytic_int
            try:
                auc = roc_auc_score(y_ser_int, p_mix)
            except Exception:
                auc = 0.5
            if auc > best_auc:
                best_auc = float(auc)
                best_beta = float(beta)

        p_ser_mix_int = best_beta * oof_p_direct + (1 - best_beta) * p_ser_analytic_int

        best_thr, _ = choose_threshold(y_ser_int, p_ser_mix_int, metric=THR_SELECT_METRIC)
        m_ser_int = metrics_binary_full(y_ser_int, p_ser_mix_int, thr=best_thr)

        # Ensemble predictions from the five folds
        X_ext = df_test[feats].copy()
        logpre_ext = df_test[f"{strain}_log_pre"].values.astype(float)
        route_ext = (logpre_ext < ROUTE_LOG_CUT)

        mu_list, sig_list, pdir_list = [], [], []
        for pk in fold_pkgs:
            pkg_neg, pkg_pos = pk["neg"], pk["pos"]
            mu_ext_fold = np.zeros(len(X_ext), dtype=float)
            sig_ext_fold = np.zeros(len(X_ext), dtype=float)
            pdir_ext_fold = np.zeros(len(X_ext), dtype=float)

            idx_neg = np.where(route_ext)[0]
            idx_pos = np.where(~route_ext)[0]

            if len(idx_neg) > 0:
                mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X_ext.iloc[idx_neg].copy(), pkg_neg)
                a = pkg_neg["alpha"]
                mu_ext_fold[idx_neg] = a * mu_nn + (1 - a) * mu_gb
                sig_ext_fold[idx_neg] = sig
                pdir_ext_fold[idx_neg] = pdir

            if len(idx_pos) > 0:
                mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X_ext.iloc[idx_pos].copy(), pkg_pos)
                a = pkg_pos["alpha"]
                mu_ext_fold[idx_pos] = a * mu_nn + (1 - a) * mu_gb
                sig_ext_fold[idx_pos] = sig
                pdir_ext_fold[idx_pos] = pdir

            mu_list.append(mu_ext_fold)
            sig_list.append(sig_ext_fold)
            pdir_list.append(pdir_ext_fold)

        mu_ext = np.mean(np.vstack(mu_list), axis=0)
        sig_ext = np.mean(np.vstack(sig_list), axis=0)
        p_dir_ext = np.mean(np.vstack(pdir_list), axis=0)

        # Estimate the titer bias adjustment using 2014 controls
        bias_logpost = 0.0
        if df_calib is not None and len(df_calib) > 0:
            X_cal = df_calib[feats].copy()
            logpre_cal = df_calib[f"{strain}_log_pre"].values.astype(float)
            route_cal = (logpre_cal < ROUTE_LOG_CUT)

            mu_cal_list = []
            for pk in fold_pkgs:
                pkg_neg, pkg_pos = pk["neg"], pk["pos"]
                mu_cal_fold = np.zeros(len(X_cal), dtype=float)
                idx_neg = np.where(route_cal)[0]
                idx_pos = np.where(~route_cal)[0]

                if len(idx_neg) > 0:
                    mu_nn, mu_gb, _, _ = predict_fold_distribution_and_directprob(X_cal.iloc[idx_neg].copy(), pkg_neg)
                    a = pkg_neg["alpha"]
                    mu_cal_fold[idx_neg] = a * mu_nn + (1 - a) * mu_gb
                if len(idx_pos) > 0:
                    mu_nn, mu_gb, _, _ = predict_fold_distribution_and_directprob(X_cal.iloc[idx_pos].copy(), pkg_pos)
                    a = pkg_pos["alpha"]
                    mu_cal_fold[idx_pos] = a * mu_nn + (1 - a) * mu_gb

                mu_cal_list.append(mu_cal_fold)

            mu_cal = np.mean(np.vstack(mu_cal_list), axis=0)
            pred_cal_logpost = df_calib[f"{strain}_log_pre"].values + mu_cal
            bias_logpost = float(np.mean(pred_cal_logpost) - np.mean(df_calib[post_col].values))

        ext_inf = infer_seroconv_from_fold(df_test, strain, mu_ext, sig_ext, bias_logpost=bias_logpost)
        m_reg_ext = metrics_regression_logpost(
            df_test[post_col].values,
            ext_inf["mu_log_post"],
            pred_sigma=sig_ext
        )

        p_ser_analytic_ext = ext_inf["p_ser_analytic"]
        p_ser_mix_ext = best_beta * p_dir_ext + (1 - best_beta) * p_ser_analytic_ext

        # Fit Platt calibration using 2014 controls
        if df_calib is not None and len(df_calib) > 0:
            X_cal = df_calib[feats].copy()
            logpre_cal = df_calib[f"{strain}_log_pre"].values.astype(float)
            route_cal = (logpre_cal < ROUTE_LOG_CUT)

            p_mix_cal_list = []
            for pk in fold_pkgs:
                pkg_neg, pkg_pos = pk["neg"], pk["pos"]
                sig_cal_fold = np.zeros(len(X_cal), dtype=float)
                pdir_cal_fold = np.zeros(len(X_cal), dtype=float)
                mu_cal_fold = np.zeros(len(X_cal), dtype=float)

                idx_neg = np.where(route_cal)[0]
                idx_pos = np.where(~route_cal)[0]

                if len(idx_neg) > 0:
                    mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X_cal.iloc[idx_neg].copy(), pkg_neg)
                    a = pkg_neg["alpha"]
                    mu_cal_fold[idx_neg] = a * mu_nn + (1 - a) * mu_gb
                    sig_cal_fold[idx_neg] = sig
                    pdir_cal_fold[idx_neg] = pdir
                if len(idx_pos) > 0:
                    mu_nn, mu_gb, sig, pdir = predict_fold_distribution_and_directprob(X_cal.iloc[idx_pos].copy(), pkg_pos)
                    a = pkg_pos["alpha"]
                    mu_cal_fold[idx_pos] = a * mu_nn + (1 - a) * mu_gb
                    sig_cal_fold[idx_pos] = sig
                    pdir_cal_fold[idx_pos] = pdir

                cal_inf = infer_seroconv_from_fold(df_calib, strain, mu_cal_fold, sig_cal_fold, bias_logpost=0.0)
                p_ana_cal = cal_inf["p_ser_analytic"]
                p_mix_cal = best_beta * pdir_cal_fold + (1 - best_beta) * p_ana_cal
                p_mix_cal_list.append(p_mix_cal)

            p_mix_cal_avg = np.mean(np.vstack(p_mix_cal_list), axis=0)

            y_cal = df_calib[f"{strain}_seroconv"].astype(int).values
            try:
                calib_model = platt_calibrate(p_mix_cal_avg, y_cal)
                p_ser_mix_ext = platt_apply(p_ser_mix_ext, calib_model)
            except Exception:
                pass

        y_ser_ext = df_test[ser_label].astype(int).values
        m_ser_ext = metrics_binary_full(y_ser_ext, p_ser_mix_ext, thr=best_thr)

        model_key = f"{tag}_SchemeC({feat_mode})"
        results.append({
            "Strain": strain,
            "Model": model_key,
            "FeatMode": feat_mode,
            "Train_n": int(len(df_train_pool)),
            "Test_n": int(len(df_test)),
            "Bias_logpost": float(bias_logpost),
            "Beta_fusion": float(best_beta),
            "Thr_oof": float(best_thr),
            "Alpha_neg_mean": float(np.mean([pk["neg"]["alpha"] for pk in fold_pkgs])),
            "Alpha_pos_mean": float(np.mean([pk["pos"]["alpha"] for pk in fold_pkgs])),

            "Int_R2": m_reg_int["R2"],
            "Ext_R2": m_reg_ext["R2"],
            "Int_RMSE": m_reg_int["RMSE"],
            "Ext_RMSE": m_reg_ext["RMSE"],
            "Int_FoldErr": m_reg_int["FoldErr"],
            "Ext_FoldErr": m_reg_ext["FoldErr"],
            "Int_FoldErr_Lancet": m_reg_int["FoldErr_Lancet"],
            "Ext_FoldErr_Lancet": m_reg_ext["FoldErr_Lancet"],
            "Int_MAE": m_reg_int["MAE"],
            "Ext_MAE": m_reg_ext["MAE"],
            "Int_MedAE": m_reg_int["MedAE"],
            "Ext_MedAE": m_reg_ext["MedAE"],
            "Int_Spearman": m_reg_int["Spearman"],
            "Ext_Spearman": m_reg_ext["Spearman"],
            "Int_Cover95": m_reg_int["Cover95"],
            "Ext_Cover95": m_reg_ext["Cover95"],

            "Int_Ser_AUC": m_ser_int["AUC"],
            "Ext_Ser_AUC": m_ser_ext["AUC"],
            "Int_Ser_PRAUC": m_ser_int["PRAUC"],
            "Ext_Ser_PRAUC": m_ser_ext["PRAUC"],
            "Ext_Ser_Acc": m_ser_ext["Acc"],
            "Ext_Ser_BalAcc": m_ser_ext["BalAcc"],
            "Ext_Ser_F1": m_ser_ext["F1"],
            "Ext_Ser_MCC": m_ser_ext["MCC"],
            "Ext_Ser_PPV": m_ser_ext["PPV"],
            "Ext_Ser_NPV": m_ser_ext["NPV"],
            "Ext_Ser_Brier": m_ser_ext["Brier"],
            "Ext_Ser_ECE": m_ser_ext["ECE"],
            "Ext_Ser_LogLoss": m_ser_ext["LogLoss"],
            "Ext_Ser_TPR": m_ser_ext["TPR"],
            "Ext_Ser_TNR": m_ser_ext["TNR"],
            "Ext_Ser_Cal_Intercept": m_ser_ext["Cal_Intercept"],
            "Ext_Ser_Cal_Slope": m_ser_ext["Cal_Slope"],
        })

        print(f"  [{strain}] Ext Reg R2={m_reg_ext['R2']:.3f}, RMSE={m_reg_ext['RMSE']:.3f}, FoldErr={m_reg_ext['FoldErr']:.2f}x | "
              f"Ext AUC={m_ser_ext['AUC']:.3f}, Acc={m_ser_ext['Acc']:.3f}")

        if pred_store is not None:
            pred_store[(strain, model_key)] = {
                "y_logpost": df_test[post_col].values.astype(float),
                "pred_logpost": ext_inf["mu_log_post"].astype(float),
                "y_ser": y_ser_ext.astype(int),
                "p_ser": p_ser_mix_ext.astype(float)
            }

    return pd.DataFrame(results)

# Plot external metrics
def plot_metric_bars(df_cmp, metric, out_path, title=None):
    if not HAS_PLT:
        return None
    if df_cmp is None or df_cmp.empty:
        return None

    strains = sorted(df_cmp["Strain"].unique())
    models = list(df_cmp["Model"].unique())

    mat = np.zeros((len(strains), len(models)), dtype=float)
    for i, s in enumerate(strains):
        for j, m in enumerate(models):
            sub = df_cmp[(df_cmp["Strain"] == s) & (df_cmp["Model"] == m)]
            mat[i, j] = float(sub[metric].values[0]) if len(sub) else np.nan

    x = np.arange(len(strains))
    width = 0.8 / max(1, len(models))

    plt.figure(figsize=(12, 4.8))
    for j, m in enumerate(models):
        plt.bar(x + j * width, mat[:, j], width=width, label=m)
    plt.xticks(x + width * (len(models)-1)/2, strains)
    plt.ylabel(metric)
    plt.title(title if title else metric)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()
    return out_path

# Compare external metrics with the highest-ranked baseline
def build_delta_vs_best(df_cmp, pred_store, our_model_filter="OurModel_SchemeC\\(full\\)"):
    """Compare DMoE with the highest-ranked external baseline for each strain."""
    rows = []
    for s in sorted(df_cmp["Strain"].unique()):
        sub = df_cmp[df_cmp["Strain"] == s].copy()
        our = sub[sub["Model"].str.contains(our_model_filter)].copy()
        base = sub[sub["Model"].str.startswith("BM_")].copy()
        if len(our) == 0 or len(base) == 0:
            continue
        our_row = our.iloc[0]
        base_row = base.sort_values(["Ext_Ser_AUC", "Ext_R2"], ascending=False).iloc[0]

        our_key = (s, str(our_row["Model"]))
        base_key = (s, str(base_row["Model"]))
        if our_key not in pred_store or base_key not in pred_store:
            continue

        y_ser = pred_store[our_key]["y_ser"]
        p_our = pred_store[our_key]["p_ser"]
        p_base = pred_store[base_key]["p_ser"]

        y_lp = pred_store[our_key]["y_logpost"]
        pred_lp_our = pred_store[our_key]["pred_logpost"]
        pred_lp_base = pred_store[base_key]["pred_logpost"]

        def auc_fn(y, p): return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        d_auc, (d_auc_lo, d_auc_hi) = paired_bootstrap_delta_ci(
            y_ser, p_our, p_base, auc_fn, n_boot=N_BOOT, seed=BOOT_SEED
        )
        p_delong = delong_pvalue(y_ser, p_our, p_base)

        def r2_fn(y, p): return r2_score(y, p)
        d_r2, (d_r2_lo, d_r2_hi) = paired_bootstrap_delta_ci(
            y_lp, pred_lp_our, pred_lp_base, r2_fn, n_boot=N_BOOT, seed=BOOT_SEED + 1
        )
        def rmse_fn(y, p): return float(np.sqrt(mean_squared_error(y, p)))
        d_rmse, (d_rmse_lo, d_rmse_hi) = paired_bootstrap_delta_ci(
            y_lp, pred_lp_our, pred_lp_base, rmse_fn, n_boot=N_BOOT, seed=BOOT_SEED + 2
        )

        _, (our_auc_lo, our_auc_hi) = bootstrap_ci_metric(y_ser, p_our, auc_fn, n_boot=N_BOOT, seed=BOOT_SEED + 3)
        _, (our_r2_lo, our_r2_hi) = bootstrap_ci_metric(y_lp, pred_lp_our, r2_fn, n_boot=N_BOOT, seed=BOOT_SEED + 4)
        _, (our_rmse_lo, our_rmse_hi) = bootstrap_ci_metric(y_lp, pred_lp_our, rmse_fn, n_boot=N_BOOT, seed=BOOT_SEED + 5)

        rows.append({
            "Strain": s,
            "OurModel": str(our_row["Model"]),
            "BestBaseline": str(base_row["Model"]),
            "Our_Ext_AUC": float(our_row["Ext_Ser_AUC"]),
            "Base_Ext_AUC": float(base_row["Ext_Ser_AUC"]),
            "Delta_AUC": float(d_auc),
            "Delta_AUC_CI95": f"[{d_auc_lo:.4f}, {d_auc_hi:.4f}]",
            "DeLong_p": float(p_delong) if p_delong == p_delong else np.nan,

            "Our_Ext_R2": float(our_row["Ext_R2"]),
            "Base_Ext_R2": float(base_row["Ext_R2"]),
            "Delta_R2": float(d_r2),
            "Delta_R2_CI95": f"[{d_r2_lo:.4f}, {d_r2_hi:.4f}]",

            "Our_Ext_RMSE": float(our_row["Ext_RMSE"]),
            "Base_Ext_RMSE": float(base_row["Ext_RMSE"]),
            "Delta_RMSE": float(d_rmse),
            "Delta_RMSE_CI95": f"[{d_rmse_lo:.4f}, {d_rmse_hi:.4f}]",

            "Our_AUC_CI95": f"[{our_auc_lo:.4f}, {our_auc_hi:.4f}]",
            "Our_R2_CI95": f"[{our_r2_lo:.4f}, {our_r2_hi:.4f}]",
            "Our_RMSE_CI95": f"[{our_rmse_lo:.4f}, {our_rmse_hi:.4f}]",
        })
    return pd.DataFrame(rows)

# Write the Word report
def add_df_table_to_doc(doc, df, title, max_rows=None):
    doc.add_heading(title, level=2)
    if df is None or df.empty:
        doc.add_paragraph("[Empty]")
        return
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows).copy()
        doc.add_paragraph(f"[Showing first {max_rows} rows]")
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for i, c in enumerate(df.columns):
        table.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, v in enumerate(row.values):
            if isinstance(v, float):
                cells[i].text = f"{v:.4f}"
            else:
                cells[i].text = str(v)

def generate_word_report(output_dir, df_all, df_main, df_appendix, df_delta, figs, log_text, script_text):
    if not HAS_DOCX:
        print("[WARN] python-docx not installed, skip Word report.")
        return None

    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"ALL_Comparison_Report_PAPERREADY_{ts}.docx")
    doc = Document()

    title = doc.add_heading("Influenza Vaccine Immunogenicity Prediction: Scheme C vs Benchmarks (Paper-ready)", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Generated at: {ts}")

    doc.add_heading("1. Experiment Design", level=1)
    doc.add_paragraph("Train pool = 2012 + 2014; External test = 2015 control group; Calibration pool = 2014 control group.")
    doc.add_paragraph("Benchmarks use Single-Strain inputs (no cross-strain info).")
    doc.add_paragraph("Our model is Scheme C (Dual-Head MoE) with two settings: Full features vs Single-Strain ablation.")
    doc.add_paragraph(f"Threshold selection metric on OOF: {THR_SELECT_METRIC}. Platt calibration for benchmarks: {APPLY_PLATT_TO_BENCHMARKS}.")
    doc.add_paragraph("Main table contains prioritized metrics for manuscript; Appendix table contains expanded diagnostics (calibration/uncertainty/etc.).")
    doc.add_paragraph("Model sync note: Only H3N2 uses viral PCA weight=0.25 in NN continuous features after scaling; and drops 'year' when viral included.")
    doc.add_paragraph("Baseline note: Added BM_TabTransformer(Single) as a direct TabTransformer baseline (single-strain inputs).")

    doc.add_heading("2. Main Results (Manuscript-ready Table)", level=1)
    add_df_table_to_doc(doc, df_main, "Main Summary Table")

    doc.add_heading("3. Delta vs Best Baseline (External, with 95% CI + DeLong p)", level=1)
    add_df_table_to_doc(doc, df_delta, "Delta Table (External)")

    doc.add_heading("4. Figures", level=1)
    if figs:
        for fp, cap in figs:
            doc.add_paragraph(cap)
            try:
                doc.add_picture(fp, width=Inches(6.5))
            except Exception:
                doc.add_paragraph(f"[WARN] cannot insert figure: {fp}")

    doc.add_page_break()
    doc.add_heading("Appendix A. Expanded Metrics (Diagnostics)", level=1)
    add_df_table_to_doc(doc, df_appendix, "Appendix Table (Expanded Metrics)", max_rows=None)

    doc.add_page_break()
    doc.add_heading("Appendix B. Full All-Metrics Table (for traceability)", level=1)
    add_df_table_to_doc(doc, df_all, "All Metrics Table", max_rows=None)

    doc.add_heading("Appendix C. Run Log", level=1)
    p = doc.add_paragraph()
    run = p.add_run(log_text)
    run.font.name = "Courier New"
    run.font.size = Pt(8)

    doc.add_page_break()
    doc.add_heading("Appendix D. Full Code", level=1)
    p2 = doc.add_paragraph()
    run2 = p2.add_run(script_text)
    run2.font.name = "Courier New"
    run2.font.size = Pt(7)

    doc.save(path)
    print(f"\n[Word Report] saved: {path}")
    return path

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(SEED)

    print("=== ALL-IN-ONE RUN: Benchmarks + SchemeC + Ablation (Paper-ready) ===")
    df_viral = generate_viral_features()

    df_all = load_and_prepare_data(PATHS, df_viral, age_filter="all")
    if df_all is None or df_all.empty:
        print("[ERROR] no data loaded.")
        return None

    df_train_pool = df_all[df_all["year"].isin([2012, 2014])].copy()
    df_2015 = df_all[df_all["year"] == 2015].copy()
    df_test = df_2015[df_2015["Group"] == "对照组"].copy()
    df_calib = df_train_pool[(df_train_pool["year"] == 2014) & (df_train_pool["Group"] == "对照组")].copy()

    print(f"[Data] Train pool: {len(df_train_pool)} (2012+2014)")
    print(f"[Data] External test: {len(df_test)} (2015 control)")
    print(f"[Data] Calib pool: {len(df_calib)} (2014 control)")

    pred_store = {}

    df_bm = run_benchmarks(df_train_pool, df_test, df_calib, pred_store=pred_store)
    df_our_full = run_schemeC(df_train_pool, df_test, df_calib, feat_mode="full", tag="OurModel", pred_store=pred_store)
    df_our_single = run_schemeC(df_train_pool, df_test, df_calib, feat_mode="single", tag="OurModel_Ablation", pred_store=pred_store)

    df_cmp = pd.concat([df_bm, df_our_full, df_our_single], ignore_index=True)

    df_delta = build_delta_vs_best(df_cmp, pred_store, our_model_filter=r"OurModel_SchemeC\(full\)")

    main_cols = [c for c in MAIN_COLS if c in df_cmp.columns]
    appendix_cols = [c for c in APPENDIX_COLS if c in df_cmp.columns]

    df_main = df_cmp[main_cols].copy()
    id_cols = ["Strain", "Model", "FeatMode", "Train_n", "Test_n", "Thr_oof"]
    id_cols = [c for c in id_cols if c in df_cmp.columns]
    df_appendix = df_cmp[id_cols + [c for c in appendix_cols if c not in id_cols]].copy()

    csv_all = os.path.join(OUTPUT_DIR, "comparison_summary_all.csv")
    csv_main = os.path.join(OUTPUT_DIR, "comparison_summary_main.csv")
    csv_app = os.path.join(OUTPUT_DIR, "comparison_summary_appendix.csv")
    csv_delta = os.path.join(OUTPUT_DIR, "delta_vs_best_external.csv")

    df_cmp.to_csv(csv_all, index=False, encoding="utf-8-sig")
    df_main.to_csv(csv_main, index=False, encoding="utf-8-sig")
    df_appendix.to_csv(csv_app, index=False, encoding="utf-8-sig")
    df_delta.to_csv(csv_delta, index=False, encoding="utf-8-sig")

    print(f"\n[Saved] all metrics: {csv_all}")
    print(f"[Saved] main table:  {csv_main}")
    print(f"[Saved] appendix:    {csv_app}")
    print(f"[Saved] delta table: {csv_delta}")

    figs = []
    if HAS_PLT and (df_cmp is not None) and (len(df_cmp) > 0):
        fig1 = os.path.join(OUTPUT_DIR, "Ext_R2_barplot.png")
        fig2 = os.path.join(OUTPUT_DIR, "Ext_Ser_AUC_barplot.png")
        p1 = plot_metric_bars(df_cmp, "Ext_R2", fig1, title="External R2 (log_post)")
        p2 = plot_metric_bars(df_cmp, "Ext_Ser_AUC", fig2, title="External AUC (Seroconversion)")
        if p1: figs.append((p1, "Figure: External R2 by model and strain"))
        if p2: figs.append((p2, "Figure: External AUC by model and strain"))

    log_path = os.path.join(OUTPUT_DIR, "all_run_log_paperready.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(logger.get_content())
    print(f"[Saved] log: {log_path}")

    try:
        this_file = os.path.abspath(__file__)
        code_copy_path = os.path.join(OUTPUT_DIR, os.path.basename(this_file).replace(".py", "_PAPERREADY_COPY.py"))
        with open(this_file, "r", encoding="utf-8") as fr:
            code = fr.read()
        with open(code_copy_path, "w", encoding="utf-8") as fw:
            fw.write(code)
        print(f"[Saved] code copy: {code_copy_path}")
        script_text = code
    except Exception:
        script_text = "[WARN] Cannot read __file__ (maybe notebook)."

    report_path = generate_word_report(
        OUTPUT_DIR,
        df_cmp,
        df_main,
        df_appendix,
        df_delta,
        figs,
        logger.get_content(),
        script_text
    )

    print("\n=== DONE ===")
    return report_path

if __name__ == "__main__":
    start = time.time()
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n[Critical Error] {e}")
        traceback.print_exc()
        raise SystemExit(1) from e
    finally:
        sys.stdout = logger.terminal
        print(f"\nTotal Time: {(time.time() - start) / 60:.1f} min")
