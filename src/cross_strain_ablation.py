# -*- coding: utf-8 -*-
"""Evaluate DMoE with full and single-strain predictor sets."""

import os
import io
import sys
import time
import copy
import warnings
import itertools
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from scipy.special import erf

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import (
    r2_score, mean_squared_error,
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    average_precision_score, brier_score_loss, log_loss, confusion_matrix
)

warnings.simplefilter("ignore")

# Configuration
STRAINS = ["H1N1", "H3N2", "B"]
SHEET_NAME = os.environ.get("DMOE_SHEET", '免疫原性数据 (2)')

THRESH_NEG = 10.0
POST_CUT = 40.0
FOLD_INCREASE = 4.0
LOG_4 = float(np.log(4.0))
LOG_40 = float(np.log(40.0))

ROUTE_PRE_CUT = 40.0
ROUTE_LOG_CUT = float(np.log(ROUTE_PRE_CUT))

SEED = 42

OUTPUT_DIR = os.environ.get("DMOE_OUTPUT_DIR", "outputs")
DATA_DIR = os.environ.get("DMOE_DATA_DIR", "inputs")
PATHS = {year: os.path.join(DATA_DIR, f"{year}.xlsx") for year in (2012, 2014, 2015)}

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
    "dropout": 0.25,
    "leaf_embed_dim": 32,
    "ff_dim": 128,
    "mlp_hidden1": 128,
    "mlp_hidden2": 64,
    "weight_decay": 5e-4,
    "lr": 1e-3,
    "batch_size": 64,
    "max_epochs": 140,
    "patience": 14,
    "min_delta": 1e-4,
    "sigma_floor": 0.10,
    "lambda_cls_by_strain": {
        "H1N1": 0.80,
        "H3N2": 1.00,
        "B": 0.90,
    },
    "earlystop_auc_weight": 0.35,
}

MIN_HEAD_N_TRAIN = 60
MIN_HEAD_N_VAL = 30

VIRAL_WEIGHT_BY_STRAIN = {"H3N2": 1}
DROP_YEAR_WHEN_VIRAL_FOR_STRAIN = {"H3N2": False}

ROBUST_CFG = {
    "use_drift_monotonic": True,
    "drift_lambda_by_strain": {"H1N1": 0.005, "H3N2": 0.003, "B": 0.002},
    "drift_scale_low": 1.05,
    "drift_scale_high": 1.20,
    "drift_margin": 0.0,
    "use_age_consistency": True,
    "age_lambda_by_strain": {"H1N1": 0.005, "H3N2": 0.001, "B": 0.001},
    "age_jitter_std_years": 2.0,
    "age_clip_min": 1.0,
    "age_clip_max": 95.0,
}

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


# Probability utilities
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


# Load trial data and build features
def derive_seroconversion(pre_titer, post_titer, pre_pos_cut=10, post_cut=40, fold_increase=4):
    if pd.isna(pre_titer) or pd.isna(post_titer):
        return np.nan
    if pre_titer < pre_pos_cut:
        return 1.0 if post_titer >= post_cut else 0.0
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
        df['year'] = year
        df['age_group'] = np.where(df.get('Age_years', 99) < 3, 'Infant', 'Adult')

        titer_cols = [f"{s}_{t}" for s in STRAINS for t in ['pre', 'post']]
        for col in titer_cols:
            if col in df.columns:
                df[f"{col}_lt10"] = (df[col].astype(str) == "<10").astype(int)
                df[col] = pd.to_numeric(df[col].replace("<10", 5.0), errors='coerce')

        need_cols = [c for c in (titer_cols + ['Age_years', 'Sex']) if c in df.columns]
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
                    lambda r: derive_seroconversion(r[f"{s}_pre"], r[f"{s}_post"]), axis=1
                )

        for s in STRAINS:
            if f"{s}_seroconv" in df.columns:
                df.dropna(subset=[f"{s}_seroconv"], inplace=True)

        df['Birth_Year'] = df['year'] - df['Age_years']
        df['Inject_History_Proxy'] = df['Age_years'].apply(lambda x: np.log1p(x))
        df_list.append(df)

    if not df_list:
        return None

    df_all = pd.concat(df_list, ignore_index=True)

    pca_cols = [c for c in df_viral.columns if c.startswith('Seq_PC')]
    for strain in STRAINS:
        df_s = df_viral[df_viral['Strain'] == strain].copy()
        if df_s.empty:
            continue
        rename_map = {c: f"{strain}_{c}" for c in pca_cols}
        df_s = df_s.rename(columns=rename_map).drop(columns=['Strain', 'Strain_Name'], errors='ignore')
        df_all = pd.merge(df_all, df_s[['year'] + list(rename_map.values())], on='year', how='left')
        for c in rename_map.values():
            if c in df_all.columns:
                df_all[c] = df_all[c].fillna(0)

        pc1, pc2, pc3 = f"{strain}_Seq_PC1", f"{strain}_Seq_PC2", f"{strain}_Seq_PC3"
        if pc1 in df_all.columns and pc2 in df_all.columns and pc3 in df_all.columns:
            df_all[f"{strain}_A3"] = np.sqrt(
                df_all[pc1].astype(float).values ** 2 +
                df_all[pc2].astype(float).values ** 2 +
                df_all[pc3].astype(float).values ** 2
            )
        else:
            df_all[f"{strain}_A3"] = 0.0

    log_pre_cols = [f"{s}_log_pre" for s in STRAINS if f"{s}_log_pre" in df_all.columns]
    if log_pre_cols:
        df_all['max_log_pre'] = df_all[log_pre_cols].max(axis=1)
        df_all['mean_log_pre'] = df_all[log_pre_cols].mean(axis=1)

    df_all['Birth_Era'] = pd.cut(
        df_all['Birth_Year'],
        bins=[-np.inf, 1957, 1968, 1977, 2009, np.inf],
        labels=['Pre-57', 'H2N2', 'H3N2-Era1', 'H1N1-Re', 'Pandemic']
    ).astype(object).fillna('Pandemic')
    df_all['Birth_Era_Code'] = LabelEncoder().fit_transform(df_all['Birth_Era'].astype(str))
    df_all['Group'] = df_all['Group'].fillna('Unknown')

    for s in STRAINS:
        if f"{s}_log_pre" not in df_all.columns:
            continue
        df_all[f"{s}_is_baseline_negative"] = (df_all[f"{s}_pre"] < THRESH_NEG).astype(int)
        df_all[f"{s}_log_pre_sq"] = df_all[f"{s}_log_pre"] ** 2
        df_all[f"{s}_inter_hist"] = df_all[f"{s}_log_pre"] * df_all['Inject_History_Proxy']
        df_all[f"{s}_neg_x_era"] = df_all[f"{s}_is_baseline_negative"] * df_all['Birth_Era_Code']
        try:
            df_all[f"{s}_pre_group"] = pd.cut(
                df_all[f"{s}_pre"], bins=[-1, 9, 39, 159, 999999], labels=['Neg', 'Low', 'Med', 'High']
            ).astype(object)
        except Exception:
            df_all[f"{s}_pre_group"] = 'Unknown'
        for o in [x for x in STRAINS if x != s]:
            if f"{o}_log_pre" in df_all.columns:
                df_all[f"{s}_cross_{o}"] = df_all[f"{o}_log_pre"]
            else:
                df_all[f"{s}_cross_{o}"] = 0.0

    df_all.fillna(0, inplace=True)
    return df_all


def get_feature_set(df, strain: str, input_mode: str = 'full') -> List[str]:
    """Select strain-specific predictors and optional cross-strain features."""
    base_full = [
        'Age_months', 'Age_years', 'Sex', 'age_group', 'BMI',
        'mean_log_pre', 'max_log_pre', 'Birth_Year', 'Birth_Era', 'Group', 'year'
    ]
    base_single = [
        'Age_months', 'Age_years', 'Sex', 'age_group', 'BMI',
        'Birth_Year', 'Birth_Era', 'Group', 'year'
    ]

    a3_col = f"{strain}_A3"
    strain_spec = [
        f"{strain}_log_pre",
        f"{strain}_is_baseline_negative",
        f"{strain}_neg_x_era",
        f"{strain}_log_pre_sq",
        f"{strain}_inter_hist",
        f"{strain}_pre_group",
    ]
    if f"{strain}_pre_lt10" in df.columns:
        strain_spec.append(f"{strain}_pre_lt10")

    viral_pca_cols = [c for c in df.columns if c.startswith(f"{strain}_Seq_PC")]
    cross = [f"{strain}_cross_{o}" for o in STRAINS if o != strain]

    if input_mode == 'full':
        feats = base_full + [a3_col] + strain_spec + cross + viral_pca_cols
    elif input_mode == 'single':
        feats = base_single + [a3_col] + strain_spec + viral_pca_cols
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    if strain in DROP_YEAR_WHEN_VIRAL_FOR_STRAIN and DROP_YEAR_WHEN_VIRAL_FOR_STRAIN[strain]:
        if len(viral_pca_cols) > 0:
            feats = [c for c in feats if c != 'year']

    feats = [c for c in list(dict.fromkeys(feats)) if c in df.columns]
    return feats


# Define the tabular neural model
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
                d_model=embed_dim,
                nhead=n_heads,
                dropout=dropout,
                batch_first=True,
                dim_feedforward=ff_dim,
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
        batch = x_leaf.shape[0]
        if len(self.cat_dims) > 0:
            embs = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1)
            ctx = self.transformer(embs)
            flat_cat = ctx.flatten(1)
        else:
            flat_cat = torch.zeros((batch, 0), device=x_leaf.device)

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


# Fit and apply feature preprocessing
def build_preprocessors(X_train, cat_cols, cont_cols):
    pre_nn = {"le": {}, "scaler": None}
    pre_gb = {"le": {}}
    cat_dims = []
    if cat_cols:
        for c in cat_cols:
            le = LabelEncoder().fit(X_train[c].astype(str))
            pre_nn['le'][c] = le
            pre_gb['le'][c] = le
            cat_dims.append(len(le.classes_) + 1)
    if cont_cols:
        Xc = X_train[cont_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        pre_nn['scaler'] = StandardScaler().fit(Xc)
    return pre_nn, pre_gb, cat_dims


def transform_cat(df, pre, cat_cols):
    if not cat_cols:
        return np.zeros((len(df), 0), dtype=np.int64)
    x_cat = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for i, c in enumerate(cat_cols):
        le = pre['le'][c]
        vals = df[c].astype(str).values
        x_cat[:, i] = [le.transform([v])[0] if v in le.classes_ else len(le.classes_) for v in vals]
    return x_cat


def transform_cont(df, scaler, cont_cols):
    if cont_cols:
        Xc = df[cont_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        return scaler.transform(Xc)
    return np.zeros((len(df), 0), dtype=np.float32)


# Evaluation metrics
def compute_fold_error(actual_linear, predicted_linear):
    actual = np.array(actual_linear, dtype=float)
    predicted = np.array(predicted_linear, dtype=float)
    eps = 1e-9
    actual = np.maximum(actual, eps)
    predicted = np.maximum(predicted, eps)
    fold = np.maximum(predicted / actual, actual / predicted)
    return float(np.median(fold))


def folderr_lancet_from_log_rmse(rmse_log, log_base='ln'):
    rmse_log = float(rmse_log)
    if log_base.lower() == 'log10':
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


def metrics_binary_full(y_true, p, thr=0.5, ece_bins=15):
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    out = {}
    if len(np.unique(y_true)) == 2:
        out['AUC'] = float(roc_auc_score(y_true, p))
        out['PRAUC'] = float(average_precision_score(y_true, p))
    else:
        out['AUC'] = np.nan
        out['PRAUC'] = np.nan
    out['Acc'] = float(accuracy_score(y_true, pred))
    out['BalAcc'] = float(balanced_accuracy_score(y_true, pred))
    out['Brier'] = float(brier_score_loss(y_true, p))
    try:
        out['LogLoss'] = float(log_loss(y_true, np.clip(p, 1e-7, 1 - 1e-7)))
    except Exception:
        out['LogLoss'] = np.nan
    out['ECE'] = float(expected_calibration_error(y_true, p, n_bins=ece_bins))
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        out['TPR'] = tp / max(1, tp + fn)
        out['TNR'] = tn / max(1, tn + fp)
    except Exception:
        out['TPR'] = np.nan
        out['TNR'] = np.nan
    return out


def metrics_regression_logpost(y_true_log_post, pred_mu_log_post):
    y_true = np.asarray(y_true_log_post, dtype=float)
    y_pred = np.asarray(pred_mu_log_post, dtype=float)
    r2 = float(r2_score(y_true, y_pred))
    rmse_ln = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    fold_err_median = compute_fold_error(np.exp(y_true), np.exp(y_pred))
    fold_err_lancet = folderr_lancet_from_log_rmse(rmse_ln, log_base='ln')
    return {
        'R2': r2,
        'RMSE': rmse_ln,
        'FoldErr': fold_err_median,
        'FoldErr_Lancet': fold_err_lancet,
    }


def choose_threshold(y_true, p, metric='acc', fine=True):
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    grid = np.linspace(0.01, 0.99, 197) if fine else np.linspace(0.05, 0.95, 19)
    best_thr, best_val = 0.5, -1e18
    for thr in grid:
        pred = (p >= thr).astype(int)
        val = balanced_accuracy_score(y_true, pred) if metric.lower() == 'balacc' else accuracy_score(y_true, pred)
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr, float(best_val)


# Shared prediction utilities
def infer_seroconv_from_fold(df, strain, mu_fold, sigma_fold, bias_logpost=0.0):
    log_pre = df[f"{strain}_log_pre"].values.astype(float)
    pre_titer = df[f"{strain}_pre"].values.astype(float)
    mu_log_post = log_pre + mu_fold - float(bias_logpost)
    sigma_log_post = sigma_fold

    mask_sus = pre_titer < THRESH_NEG
    p_ser = np.zeros(len(df), dtype=float)
    p_ser[mask_sus] = prob_geq(mu_log_post[mask_sus], sigma_log_post[mask_sus], LOG_40)
    p_ser[~mask_sus] = prob_geq(mu_fold[~mask_sus], sigma_fold[~mask_sus], LOG_4)
    return {
        'mu_log_post': mu_log_post,
        'p_ser_analytic': np.clip(p_ser, 0.0, 1.0),
    }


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


# LightGBM comparator routines
def fit_gbm_regressor(X_train, y_train, X_val, y_val, sample_weight, seed=42):
    best_cfg, best_val = None, 1e18
    if len(X_train) > 50:
        for cfg in GBM_PARAM_GRID:
            tmp = GradientBoostingRegressor(random_state=seed, loss='squared_error', **cfg)
            tmp.fit(X_train, y_train, sample_weight=sample_weight)
            pred = tmp.predict(X_val)
            mse = float(mean_squared_error(y_val, pred))
            if mse < best_val:
                best_val = mse
                best_cfg = cfg
    else:
        best_cfg = {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.03}
    model = GradientBoostingRegressor(random_state=seed, loss='squared_error', **best_cfg)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model


def run_lightgbm_ablation(df_all, strain, feats):
    df_train_pool = df_all[df_all['year'].isin([2012, 2014])].copy()
    df_test = df_all[(df_all['year'] == 2015) & (df_all['Group'] == '对照组')].copy()

    target_fold = f"{strain}_log_fold"
    post_col = f"{strain}_log_post"
    ser_label = f"{strain}_seroconv"

    X = df_train_pool[feats].reset_index(drop=True)
    y_fold = df_train_pool[target_fold].reset_index(drop=True)
    y_ser = df_train_pool[ser_label].astype(int).reset_index(drop=True)

    X_test = df_test[feats].reset_index(drop=True)
    y_test_ser = df_test[ser_label].astype(int).values

    # Encode categorical inputs for the tree model
    cat_cols = [c for c in X.columns if (X[c].dtype == 'object') or ('group' in c.lower()) or ('era' in c.lower())]
    X_enc = X.copy()
    X_test_enc = X_test.copy()
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder().fit(X[c].astype(str))
        encoders[c] = le
        X_enc[c] = X[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        X_test_enc[c] = X_test[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

    X_enc = X_enc.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_test_enc = X_test_enc.apply(pd.to_numeric, errors='coerce').fillna(0)

    base_w = df_train_pool['year'].apply(lambda yy: 3.0 if yy == 2014 else 1.0).reset_index(drop=True)
    neg_col = f"{strain}_is_baseline_negative"
    if neg_col in df_train_pool.columns:
        bw = df_train_pool[neg_col].apply(lambda z: 1.5 if z == 1 else 1.0).reset_index(drop=True)
    else:
        bw = pd.Series(1.0, index=df_train_pool.index).reset_index(drop=True)
    w = (base_w * bw).values.astype(float)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_mu_fold = np.zeros(len(X_enc), dtype=float)
    test_preds = []

    for tr_idx, va_idx in kf.split(X_enc):
        model = fit_gbm_regressor(
            X_enc.iloc[tr_idx], y_fold.iloc[tr_idx],
            X_enc.iloc[va_idx], y_fold.iloc[va_idx],
            sample_weight=w[tr_idx], seed=SEED,
        )
        oof_mu_fold[va_idx] = model.predict(X_enc.iloc[va_idx])
        test_preds.append(model.predict(X_test_enc))

    mu_ext = np.mean(np.vstack(test_preds), axis=0)
    sigma_oof = np.full(len(oof_mu_fold), NN_CONFIG['sigma_floor'], dtype=float)
    sigma_ext = np.full(len(mu_ext), NN_CONFIG['sigma_floor'], dtype=float)

    internal_inf = infer_seroconv_from_fold(df_train_pool.reset_index(drop=True), strain, oof_mu_fold, sigma_oof)
    ext_inf = infer_seroconv_from_fold(df_test.reset_index(drop=True), strain, mu_ext, sigma_ext)

    m_reg_int = metrics_regression_logpost(df_train_pool[post_col].values, internal_inf['mu_log_post'])
    m_reg_ext = metrics_regression_logpost(df_test[post_col].values, ext_inf['mu_log_post'])

    p_int = internal_inf['p_ser_analytic']
    best_thr, _ = choose_threshold(y_ser.values, p_int, metric='acc', fine=True)
    m_ser_int = metrics_binary_full(y_ser.values, p_int, thr=best_thr)
    m_ser_ext = metrics_binary_full(y_test_ser, ext_inf['p_ser_analytic'], thr=best_thr)

    return {
        'Strain': strain,
        'Model': 'LightGBM',
        'InputMode': 'full',
        'Features_n': len(feats),
        'Int_R2': m_reg_int['R2'],
        'Ext_R2': m_reg_ext['R2'],
        'Int_RMSE': m_reg_int['RMSE'],
        'Ext_RMSE': m_reg_ext['RMSE'],
        'Int_FoldErr': m_reg_int['FoldErr'],
        'Ext_FoldErr': m_reg_ext['FoldErr'],
        'Int_Ser_AUC': m_ser_int['AUC'],
        'Ext_Ser_AUC': m_ser_ext['AUC'],
        'Int_Ser_Acc': m_ser_int['Acc'],
        'Ext_Ser_Acc': m_ser_ext['Acc'],
        'Ext_Ser_BalAcc': m_ser_ext['BalAcc'],
        'Thr_oof': best_thr,
    }


# TabTransformer comparator routines
class TabTransformerOnly(nn.Module):
    def __init__(self, cat_dims, n_cont,
                 embed_dim=16, n_heads=4, n_layers=3, dropout=0.25,
                 ff_dim=128, mlp_hidden1=128, mlp_hidden2=64):
        super().__init__()
        self.cat_dims = cat_dims
        self.cat_embeds = nn.ModuleList([nn.Embedding(c, embed_dim) for c in cat_dims])
        self.cont_norm = nn.LayerNorm(n_cont) if n_cont > 0 else None

        if len(cat_dims) > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=n_heads,
                dropout=dropout,
                batch_first=True,
                dim_feedforward=ff_dim,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:
            self.transformer = None

        in_dim = len(cat_dims) * embed_dim + n_cont
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden1, mlp_hidden2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head_mu = nn.Linear(mlp_hidden2, 1)
        self.head_log_sigma = nn.Linear(mlp_hidden2, 1)
        self.head_ser_logit = nn.Linear(mlp_hidden2, 1)

    def forward(self, x_cat, x_cont):
        batch = x_cont.shape[0]
        if len(self.cat_dims) > 0:
            embs = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1)
            ctx = self.transformer(embs)
            flat_cat = ctx.flatten(1)
        else:
            flat_cat = torch.zeros((batch, 0), device=x_cont.device)
        if self.cont_norm is not None:
            x_cont = self.cont_norm(x_cont)
        x = torch.cat([flat_cat, x_cont], dim=1)
        h = self.backbone(x)
        mu = self.head_mu(h)
        log_sigma = self.head_log_sigma(h)
        ser_logit = self.head_ser_logit(h)
        return mu, log_sigma, ser_logit


def train_tabtransformer_only(X_train, y_train_fold, y_train_ser,
                              X_val, y_val_fold, y_val_ser,
                              weights_train, strain_name='UNKNOWN', seed=42):
    set_seed(seed)
    feature_cols = X_train.columns.tolist()
    cat_cols = [c for c in X_train.columns if (X_train[c].dtype == 'object') or ('group' in c.lower()) or ('era' in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]
    pre_nn, _, cat_dims = build_preprocessors(X_train, cat_cols, cont_cols)

    xtr_cat = transform_cat(X_train, pre_nn, cat_cols)
    xva_cat = transform_cat(X_val, pre_nn, cat_cols)
    xtr_cont = transform_cont(X_train, pre_nn['scaler'], cont_cols)
    xva_cont = transform_cont(X_val, pre_nn['scaler'], cont_cols)

    ytr = torch.FloatTensor(y_train_fold.values).view(-1, 1)
    yva = torch.FloatTensor(y_val_fold.values).view(-1, 1)
    ytr_ser = torch.FloatTensor(y_train_ser.values).view(-1, 1)
    yva_ser = torch.FloatTensor(y_val_ser.values).view(-1, 1)
    wtr = torch.FloatTensor(weights_train.values).view(-1, 1)

    train_ds = TensorDataset(torch.LongTensor(xtr_cat), torch.FloatTensor(xtr_cont), ytr, ytr_ser, wtr)
    val_ds = TensorDataset(torch.LongTensor(xva_cat), torch.FloatTensor(xva_cont), yva, yva_ser)
    train_loader = DataLoader(train_ds, batch_size=NN_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=NN_CONFIG['batch_size'] * 4, shuffle=False)

    model = TabTransformerOnly(
        cat_dims=cat_dims,
        n_cont=len(cont_cols),
        embed_dim=NN_CONFIG['embed_dim'],
        n_heads=NN_CONFIG['n_heads'],
        n_layers=NN_CONFIG['n_layers'],
        dropout=NN_CONFIG['dropout'],
        ff_dim=NN_CONFIG['ff_dim'],
        mlp_hidden1=NN_CONFIG['mlp_hidden1'],
        mlp_hidden2=NN_CONFIG['mlp_hidden2'],
    )

    opt = optim.AdamW(model.parameters(), lr=NN_CONFIG['lr'], weight_decay=NN_CONFIG['weight_decay'])
    crit_reg = GaussianNLL(sigma_floor=NN_CONFIG['sigma_floor'])

    pos_n = float(np.sum(y_train_ser.values == 1))
    neg_n = float(np.sum(y_train_ser.values == 0))
    pos_weight_value = float(np.clip(neg_n / max(pos_n, 1.0), 0.5, 5.0)) if pos_n > 0 and neg_n > 0 else 1.0
    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32)
    crit_cls = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight_tensor)
    lambda_cls_local = float(NN_CONFIG['lambda_cls_by_strain'].get(strain_name, 0.8))

    best_es_score = 1e18
    best_w = copy.deepcopy(model.state_dict())
    bad = 0

    for _ in range(NN_CONFIG['max_epochs']):
        model.train()
        for xc, xn, yy, yser, ww in train_loader:
            opt.zero_grad()
            mu, log_sigma, ser_logit = model(xc, xn)
            loss_reg = crit_reg(mu, log_sigma, yy, w=ww)
            bce = crit_cls(ser_logit, yser)
            loss_cls = (bce * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
            loss = loss_reg + lambda_cls_local * loss_cls
            loss.backward()
            opt.step()

        model.eval()
        vloss = 0.0
        val_prob_all = []
        val_y_all = []
        with torch.no_grad():
            for xc, xn, yy, yser in val_loader:
                mu, log_sigma, ser_logit = model(xc, xn)
                v_reg = crit_reg(mu, log_sigma, yy, w=None)
                v_cls = crit_cls(ser_logit, yser).mean()
                vloss += (v_reg + lambda_cls_local * v_cls).item()
                val_prob_all.append(torch.sigmoid(ser_logit).cpu().numpy().reshape(-1))
                val_y_all.append(yser.cpu().numpy().reshape(-1))
        vloss /= max(1, len(val_loader))
        val_prob_all = np.concatenate(val_prob_all)
        val_y_all = np.concatenate(val_y_all).astype(int)
        val_auc = float(roc_auc_score(val_y_all, val_prob_all)) if len(np.unique(val_y_all)) == 2 else 0.5
        es_score = vloss - NN_CONFIG['earlystop_auc_weight'] * val_auc
        if es_score < best_es_score - NN_CONFIG['min_delta']:
            best_es_score = es_score
            best_w = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= NN_CONFIG['patience']:
                break

    model.load_state_dict(best_w)
    pkg = {
        'model': model,
        'pre_nn': pre_nn,
        'cat_cols': cat_cols,
        'cont_cols': cont_cols,
        'feature_cols': feature_cols,
    }
    return pkg


def predict_tabtransformer_only(X_df, pkg):
    feat_cols = pkg['feature_cols']
    X_used = X_df.reindex(columns=feat_cols, fill_value=0).copy()
    xcat = transform_cat(X_used, pkg['pre_nn'], pkg['cat_cols'])
    xcont = transform_cont(X_used, pkg['pre_nn']['scaler'], pkg['cont_cols'])
    model = pkg['model']
    model.eval()
    with torch.no_grad():
        mu, log_sigma, ser_logit = model(torch.LongTensor(xcat), torch.FloatTensor(xcont))
        mu = mu.numpy().flatten()
        sigma = (torch.nn.functional.softplus(log_sigma) + NN_CONFIG['sigma_floor']).numpy().flatten()
        pdir = torch.sigmoid(ser_logit).numpy().flatten()
    return mu, sigma, pdir


def run_tabtransformer_ablation(df_all, strain, feats):
    df_train_pool = df_all[df_all['year'].isin([2012, 2014])].copy()
    df_test = df_all[(df_all['year'] == 2015) & (df_all['Group'] == '对照组')].copy()

    target_fold = f"{strain}_log_fold"
    post_col = f"{strain}_log_post"
    ser_label = f"{strain}_seroconv"

    X = df_train_pool[feats].reset_index(drop=True)
    y_fold = df_train_pool[target_fold].reset_index(drop=True)
    y_ser = df_train_pool[ser_label].astype(int).reset_index(drop=True)

    X_test = df_test[feats].reset_index(drop=True)
    y_test_ser = df_test[ser_label].astype(int).values

    base_w = df_train_pool['year'].apply(lambda yy: 3.0 if yy == 2014 else 1.0).reset_index(drop=True)
    neg_col = f"{strain}_is_baseline_negative"
    if neg_col in df_train_pool.columns:
        bw = df_train_pool[neg_col].apply(lambda z: 1.5 if z == 1 else 1.0).reset_index(drop=True)
    else:
        bw = pd.Series(1.0, index=df_train_pool.index).reset_index(drop=True)
    w = base_w * bw

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_mu = np.zeros(len(X), dtype=float)
    oof_sig = np.zeros(len(X), dtype=float)
    oof_pdir = np.zeros(len(X), dtype=float)
    test_mu_all, test_sig_all, test_p_all = [], [], []

    for tr_idx, va_idx in kf.split(X):
        pkg = train_tabtransformer_only(
            X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
            X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
            w.iloc[tr_idx].copy(), strain_name=strain, seed=SEED,
        )
        mu_va, sig_va, p_va = predict_tabtransformer_only(X.iloc[va_idx].copy(), pkg)
        oof_mu[va_idx] = mu_va
        oof_sig[va_idx] = sig_va
        oof_pdir[va_idx] = p_va

        mu_te, sig_te, p_te = predict_tabtransformer_only(X_test.copy(), pkg)
        test_mu_all.append(mu_te)
        test_sig_all.append(sig_te)
        test_p_all.append(p_te)

    mu_ext = np.mean(np.vstack(test_mu_all), axis=0)
    sig_ext = np.mean(np.vstack(test_sig_all), axis=0)
    pdir_ext = np.mean(np.vstack(test_p_all), axis=0)

    internal_inf = infer_seroconv_from_fold(df_train_pool.reset_index(drop=True), strain, oof_mu, oof_sig)
    ext_inf = infer_seroconv_from_fold(df_test.reset_index(drop=True), strain, mu_ext, sig_ext)

    m_reg_int = metrics_regression_logpost(df_train_pool[post_col].values, internal_inf['mu_log_post'])
    m_reg_ext = metrics_regression_logpost(df_test[post_col].values, ext_inf['mu_log_post'])

    best_beta = 0.5
    best_thr = 0.5
    best_score = -1e18
    y_ser_int = y_ser.values
    for beta in np.linspace(0.0, 1.0, 51):
        p_mix = beta * oof_pdir + (1.0 - beta) * internal_inf['p_ser_analytic']
        p_mix = np.clip(p_mix, 1e-6, 1 - 1e-6)
        try:
            auc = float(roc_auc_score(y_ser_int, p_mix))
        except Exception:
            auc = 0.5
        for thr in np.linspace(0.05, 0.95, 181):
            pred = (p_mix >= thr).astype(int)
            acc = float(accuracy_score(y_ser_int, pred))
            balacc = float(balanced_accuracy_score(y_ser_int, pred))
            score = 0.60 * auc + 0.30 * acc + 0.10 * balacc
            if score > best_score:
                best_score = score
                best_beta = float(beta)
                best_thr = float(thr)

    p_int = best_beta * oof_pdir + (1.0 - best_beta) * internal_inf['p_ser_analytic']
    p_ext = best_beta * pdir_ext + (1.0 - best_beta) * ext_inf['p_ser_analytic']
    m_ser_int = metrics_binary_full(y_ser_int, p_int, thr=best_thr)
    m_ser_ext = metrics_binary_full(y_test_ser, p_ext, thr=best_thr)

    return {
        'Strain': strain,
        'Model': 'TabTransformer',
        'InputMode': 'full',
        'Features_n': len(feats),
        'Int_R2': m_reg_int['R2'],
        'Ext_R2': m_reg_ext['R2'],
        'Int_RMSE': m_reg_int['RMSE'],
        'Ext_RMSE': m_reg_ext['RMSE'],
        'Int_FoldErr': m_reg_int['FoldErr'],
        'Ext_FoldErr': m_reg_ext['FoldErr'],
        'Int_Ser_AUC': m_ser_int['AUC'],
        'Ext_Ser_AUC': m_ser_ext['AUC'],
        'Int_Ser_Acc': m_ser_int['Acc'],
        'Ext_Ser_Acc': m_ser_ext['Acc'],
        'Ext_Ser_BalAcc': m_ser_ext['BalAcc'],
        'Beta_fusion': best_beta,
        'Thr_oof': best_thr,
    }


# Fit DMoE with full or single-strain inputs
def train_one_head_gaussian_multitask(
    X_train, y_train_fold, y_train_ser,
    X_val, y_val_fold, y_val_ser,
    weights_train,
    strain_name='UNKNOWN',
    viral_cols=None,
    viral_weight_nn=1.0,
    seed=42,
):
    set_seed(seed)
    feature_cols = X_train.columns.tolist()
    cat_cols = [c for c in X_train.columns if (X_train[c].dtype == 'object') or ('group' in c.lower()) or ('era' in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]

    pre_nn, pre_gb, cat_dims = build_preprocessors(X_train, cat_cols, cont_cols)

    X_tr_gb = X_train.copy()
    X_va_gb = X_val.copy()
    for c in cat_cols:
        le = pre_gb['le'][c]
        X_tr_gb[c] = X_tr_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        X_va_gb[c] = X_va_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    X_tr_gb = X_tr_gb.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_va_gb = X_va_gb.apply(pd.to_numeric, errors='coerce').fillna(0)

    model_gb = fit_gbm_regressor(
        X_tr_gb, y_train_fold, X_va_gb, y_val_fold,
        sample_weight=weights_train.values, seed=seed,
    )
    leaf_tr = model_gb.apply(X_tr_gb).astype(np.int64)
    leaf_va = model_gb.apply(X_va_gb).astype(np.int64)

    xtr_cat = transform_cat(X_train, pre_nn, cat_cols)
    xva_cat = transform_cat(X_val, pre_nn, cat_cols)
    xtr_cont = transform_cont(X_train, pre_nn['scaler'], cont_cols)
    xva_cont = transform_cont(X_val, pre_nn['scaler'], cont_cols)

    viral_cont_idx = []
    if viral_cols is not None and len(viral_cols) > 0:
        viral_cont_idx = [cont_cols.index(c) for c in viral_cols if c in cont_cols]
        if len(viral_cont_idx) > 0 and float(viral_weight_nn) != 1.0:
            xtr_cont[:, viral_cont_idx] = xtr_cont[:, viral_cont_idx] * float(viral_weight_nn)
            xva_cont[:, viral_cont_idx] = xva_cont[:, viral_cont_idx] * float(viral_weight_nn)

    age_idx = cont_cols.index('Age_years') if 'Age_years' in cont_cols else None

    ytr = torch.FloatTensor(y_train_fold.values).view(-1, 1)
    yva = torch.FloatTensor(y_val_fold.values).view(-1, 1)
    ytr_ser = torch.FloatTensor(y_train_ser.values).view(-1, 1)
    yva_ser = torch.FloatTensor(y_val_ser.values).view(-1, 1)
    wtr = torch.FloatTensor(weights_train.values).view(-1, 1)

    train_ds = TensorDataset(torch.LongTensor(xtr_cat), torch.FloatTensor(xtr_cont), torch.LongTensor(leaf_tr), ytr, ytr_ser, wtr)
    val_ds = TensorDataset(torch.LongTensor(xva_cat), torch.FloatTensor(xva_cont), torch.LongTensor(leaf_va), yva, yva_ser)
    train_loader = DataLoader(train_ds, batch_size=NN_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=NN_CONFIG['batch_size'] * 4, shuffle=False)

    model_nn = TabTransformerGaussianMulti(
        cat_dims=cat_dims,
        n_cont=len(cont_cols),
        embed_dim=NN_CONFIG['embed_dim'],
        n_heads=NN_CONFIG['n_heads'],
        n_layers=NN_CONFIG['n_layers'],
        dropout=NN_CONFIG['dropout'],
        max_leaves=5000,
        leaf_embed_dim=NN_CONFIG['leaf_embed_dim'],
        ff_dim=NN_CONFIG['ff_dim'],
        mlp_hidden1=NN_CONFIG['mlp_hidden1'],
        mlp_hidden2=NN_CONFIG['mlp_hidden2'],
    )

    opt = optim.AdamW(model_nn.parameters(), lr=NN_CONFIG['lr'], weight_decay=NN_CONFIG['weight_decay'])
    crit_reg = GaussianNLL(sigma_floor=NN_CONFIG['sigma_floor'])

    pos_n = float(np.sum(y_train_ser.values == 1))
    neg_n = float(np.sum(y_train_ser.values == 0))
    pos_weight_value = float(np.clip(neg_n / max(pos_n, 1.0), 0.5, 5.0)) if pos_n > 0 and neg_n > 0 else 1.0
    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32)
    crit_cls = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight_tensor)
    lambda_cls_local = float(NN_CONFIG['lambda_cls_by_strain'].get(strain_name, 0.8))

    best_es_score = 1e18
    best_w = copy.deepcopy(model_nn.state_dict())
    bad = 0

    drift_lambda = float(ROBUST_CFG['drift_lambda_by_strain'].get(strain_name, 0.0))
    age_lambda = float(ROBUST_CFG['age_lambda_by_strain'].get(strain_name, 0.0))

    for _ in range(NN_CONFIG['max_epochs']):
        model_nn.train()
        for xc, xn, xl, yy, yser, ww in train_loader:
            opt.zero_grad()
            mu, log_sigma, ser_logit = model_nn(xc, xn, xl)
            loss_reg = crit_reg(mu, log_sigma, yy, w=ww)
            bce = crit_cls(ser_logit, yser)
            loss_cls = (bce * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
            loss = loss_reg + lambda_cls_local * loss_cls

            if ROBUST_CFG['use_drift_monotonic'] and (drift_lambda > 0) and (len(viral_cont_idx) > 0):
                xn_up = xn.clone()
                scale = float(np.random.uniform(ROBUST_CFG['drift_scale_low'], ROBUST_CFG['drift_scale_high']))
                xn_up[:, viral_cont_idx] = xn_up[:, viral_cont_idx] * scale
                mu_up, _, _ = model_nn(xc, xn_up, xl)
                mono_pen = torch.relu(mu_up - mu + float(ROBUST_CFG['drift_margin']))
                loss_mono = (mono_pen * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
                loss = loss + drift_lambda * loss_mono

            if ROBUST_CFG['use_age_consistency'] and (age_lambda > 0) and (age_idx is not None) and (xn.size(1) > age_idx):
                xn_age = xn.clone()
                jitter = torch.randn_like(xn_age[:, age_idx:age_idx + 1]) * (ROBUST_CFG['age_jitter_std_years'] / 10.0)
                xn_age[:, age_idx:age_idx + 1] = xn_age[:, age_idx:age_idx + 1] + jitter
                mu_age, _, _ = model_nn(xc, xn_age, xl)
                loss_age = ((mu_age - mu) ** 2 * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
                loss = loss + age_lambda * loss_age

            loss.backward()
            opt.step()

        model_nn.eval()
        vloss = 0.0
        val_prob_all, val_y_all = [], []
        with torch.no_grad():
            for xc, xn, xl, yy, yser in val_loader:
                mu, log_sigma, ser_logit = model_nn(xc, xn, xl)
                v_reg = crit_reg(mu, log_sigma, yy, w=None)
                v_cls = crit_cls(ser_logit, yser).mean()
                vloss += (v_reg + lambda_cls_local * v_cls).item()
                val_prob_all.append(torch.sigmoid(ser_logit).cpu().numpy().reshape(-1))
                val_y_all.append(yser.cpu().numpy().reshape(-1))
        vloss /= max(1, len(val_loader))
        val_prob_all = np.concatenate(val_prob_all)
        val_y_all = np.concatenate(val_y_all).astype(int)
        val_auc = float(roc_auc_score(val_y_all, val_prob_all)) if len(np.unique(val_y_all)) == 2 else 0.5
        es_score = vloss - NN_CONFIG['earlystop_auc_weight'] * val_auc
        if es_score < best_es_score - NN_CONFIG['min_delta']:
            best_es_score = es_score
            best_w = copy.deepcopy(model_nn.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= NN_CONFIG['patience']:
                break

    model_nn.load_state_dict(best_w)
    model_nn.eval()
    with torch.no_grad():
        mu_va, _, _ = model_nn(torch.LongTensor(xva_cat), torch.FloatTensor(xva_cont), torch.LongTensor(leaf_va))
        mu_va = mu_va.numpy().flatten()
    mu_gb_va = model_gb.predict(X_va_gb)
    alpha_head = optimal_alpha_closed_form(mu_va, mu_gb_va, y_val_fold.values)

    return {
        'model_nn': model_nn,
        'model_gb': model_gb,
        'alpha': alpha_head,
        'pre_nn': pre_nn,
        'pre_gb': pre_gb,
        'cat_cols': cat_cols,
        'cont_cols': cont_cols,
        'viral_cont_idx': viral_cont_idx,
        'viral_weight_nn': float(viral_weight_nn),
        'feature_cols': feature_cols,
    }


def predict_ourmodel(X_df, pkg):
    feat_cols = pkg['feature_cols']
    X_used = X_df.reindex(columns=feat_cols, fill_value=0).copy()

    X_gb = X_used.copy()
    for c in pkg['cat_cols']:
        le = pkg['pre_gb']['le'][c]
        X_gb[c] = X_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    X_gb = X_gb.apply(pd.to_numeric, errors='coerce').fillna(0)

    leaf = pkg['model_gb'].apply(X_gb).astype(np.int64)
    mu_gb = pkg['model_gb'].predict(X_gb)

    xcat = transform_cat(X_used, pkg['pre_nn'], pkg['cat_cols'])
    xcont = transform_cont(X_used, pkg['pre_nn']['scaler'], pkg['cont_cols'])
    if len(pkg.get('viral_cont_idx', [])) > 0 and float(pkg.get('viral_weight_nn', 1.0)) != 1.0:
        xcont[:, pkg['viral_cont_idx']] = xcont[:, pkg['viral_cont_idx']] * float(pkg['viral_weight_nn'])

    with torch.no_grad():
        mu_nn, log_sigma, ser_logit = pkg['model_nn'](
            torch.LongTensor(xcat), torch.FloatTensor(xcont), torch.LongTensor(leaf)
        )
        mu_nn = mu_nn.numpy().flatten()
        sigma_nn = (torch.nn.functional.softplus(log_sigma) + NN_CONFIG['sigma_floor']).numpy().flatten()
        p_ser_direct = torch.sigmoid(ser_logit).numpy().flatten()
    mu_blend = pkg['alpha'] * mu_nn + (1.0 - pkg['alpha']) * mu_gb
    return mu_blend, sigma_nn, p_ser_direct


def run_ourmodel(df_all, strain, feats, input_mode='full'):
    df_train_pool = df_all[df_all['year'].isin([2012, 2014])].copy()
    df_test = df_all[(df_all['year'] == 2015) & (df_all['Group'] == '对照组')].copy()

    target_fold = f"{strain}_log_fold"
    post_col = f"{strain}_log_post"
    ser_label = f"{strain}_seroconv"

    X = df_train_pool[feats].reset_index(drop=True)
    y_fold = df_train_pool[target_fold].reset_index(drop=True)
    y_ser = df_train_pool[ser_label].astype(int).reset_index(drop=True)
    X_test = df_test[feats].reset_index(drop=True)
    y_test_ser = df_test[ser_label].astype(int).values

    log_pre_route = df_train_pool[f"{strain}_log_pre"].reset_index(drop=True)
    route_mask_all = (log_pre_route.values.astype(float) < ROUTE_LOG_CUT)

    base_w = df_train_pool['year'].apply(lambda yy: 3.0 if yy == 2014 else 1.0).reset_index(drop=True)
    neg_col = f"{strain}_is_baseline_negative"
    if neg_col in df_train_pool.columns:
        bw = df_train_pool[neg_col].apply(lambda z: 1.5 if z == 1 else 1.0).reset_index(drop=True)
    else:
        bw = pd.Series(1.0, index=df_train_pool.index).reset_index(drop=True)
    w = base_w * bw

    viral_cols = [c for c in feats if c.startswith(f"{strain}_Seq_PC")]
    viral_weight_this = float(VIRAL_WEIGHT_BY_STRAIN.get(strain, 1.0))
    viral_cols_for_weight = viral_cols if (strain in VIRAL_WEIGHT_BY_STRAIN and len(viral_cols) > 0) else None

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_pkgs = []
    oof_mu_fold = np.zeros(len(X), dtype=float)
    oof_sig_fold = np.zeros(len(X), dtype=float)
    oof_p_direct = np.zeros(len(X), dtype=float)

    for tr_idx, va_idx in kf.split(X):
        tr_neg = tr_idx[route_mask_all[tr_idx]]
        tr_pos = tr_idx[~route_mask_all[tr_idx]]
        va_neg = va_idx[route_mask_all[va_idx]]
        va_pos = va_idx[~route_mask_all[va_idx]]

        if (len(tr_neg) >= MIN_HEAD_N_TRAIN) and (len(va_neg) >= MIN_HEAD_N_VAL):
            pkg_neg = train_one_head_gaussian_multitask(
                X.iloc[tr_neg].copy(), y_fold.iloc[tr_neg].copy(), y_ser.iloc[tr_neg].copy(),
                X.iloc[va_neg].copy(), y_fold.iloc[va_neg].copy(), y_ser.iloc[va_neg].copy(),
                w.iloc[tr_neg].copy(), strain_name=strain,
                viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED,
            )
        else:
            pkg_neg = train_one_head_gaussian_multitask(
                X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                w.iloc[tr_idx].copy(), strain_name=strain,
                viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED,
            )

        if (len(tr_pos) >= MIN_HEAD_N_TRAIN) and (len(va_pos) >= MIN_HEAD_N_VAL):
            pkg_pos = train_one_head_gaussian_multitask(
                X.iloc[tr_pos].copy(), y_fold.iloc[tr_pos].copy(), y_ser.iloc[tr_pos].copy(),
                X.iloc[va_pos].copy(), y_fold.iloc[va_pos].copy(), y_ser.iloc[va_pos].copy(),
                w.iloc[tr_pos].copy(), strain_name=strain,
                viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED,
            )
        else:
            pkg_pos = train_one_head_gaussian_multitask(
                X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                w.iloc[tr_idx].copy(), strain_name=strain,
                viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED,
            )

        mu_blend_va = np.zeros(len(va_idx), dtype=float)
        sig_va = np.zeros(len(va_idx), dtype=float)
        pdir_va = np.zeros(len(va_idx), dtype=float)
        idx_map = {idx: k for k, idx in enumerate(va_idx)}

        if len(va_neg) > 0:
            mu_bl, sig, pdir = predict_ourmodel(X.iloc[va_neg].copy(), pkg_neg)
            for j, real_idx in enumerate(va_neg):
                k = idx_map[real_idx]
                mu_blend_va[k] = mu_bl[j]
                sig_va[k] = sig[j]
                pdir_va[k] = pdir[j]

        if len(va_pos) > 0:
            mu_bl, sig, pdir = predict_ourmodel(X.iloc[va_pos].copy(), pkg_pos)
            for j, real_idx in enumerate(va_pos):
                k = idx_map[real_idx]
                mu_blend_va[k] = mu_bl[j]
                sig_va[k] = sig[j]
                pdir_va[k] = pdir[j]

        oof_mu_fold[va_idx] = mu_blend_va
        oof_sig_fold[va_idx] = sig_va
        oof_p_direct[va_idx] = pdir_va
        fold_pkgs.append({'neg': pkg_neg, 'pos': pkg_pos})

    internal_inf = infer_seroconv_from_fold(df_train_pool.reset_index(drop=True), strain, oof_mu_fold, oof_sig_fold)
    m_reg_int = metrics_regression_logpost(df_train_pool[post_col].values, internal_inf['mu_log_post'])

    best_beta = 0.5
    best_thr = 0.5
    best_score = -1e18
    y_ser_int = y_ser.values
    for beta in np.linspace(0.0, 1.0, 51):
        p_mix = beta * oof_p_direct + (1.0 - beta) * internal_inf['p_ser_analytic']
        p_mix = np.clip(p_mix, 1e-6, 1 - 1e-6)
        try:
            auc = float(roc_auc_score(y_ser_int, p_mix))
        except Exception:
            auc = 0.5
        for thr in np.linspace(0.05, 0.95, 181):
            pred = (p_mix >= thr).astype(int)
            acc = float(accuracy_score(y_ser_int, pred))
            balacc = float(balanced_accuracy_score(y_ser_int, pred))
            score = 0.60 * auc + 0.30 * acc + 0.10 * balacc
            if score > best_score:
                best_score = score
                best_beta = float(beta)
                best_thr = float(thr)

    p_mix_int = best_beta * oof_p_direct + (1.0 - best_beta) * internal_inf['p_ser_analytic']
    m_ser_int = metrics_binary_full(y_ser_int, p_mix_int, thr=best_thr)

    logpre_ext = df_test[f"{strain}_log_pre"].values.astype(float)
    route_ext = (logpre_ext < ROUTE_LOG_CUT)
    mu_list, sig_list, pdir_list = [], [], []

    for pk in fold_pkgs:
        pkg_neg, pkg_pos = pk['neg'], pk['pos']
        mu_ext_fold = np.zeros(len(X_test), dtype=float)
        sig_ext_fold = np.zeros(len(X_test), dtype=float)
        pdir_ext_fold = np.zeros(len(X_test), dtype=float)

        idx_neg = np.where(route_ext)[0]
        idx_pos = np.where(~route_ext)[0]

        if len(idx_neg) > 0:
            mu_bl, sig, pdir = predict_ourmodel(X_test.iloc[idx_neg].copy(), pkg_neg)
            mu_ext_fold[idx_neg] = mu_bl
            sig_ext_fold[idx_neg] = sig
            pdir_ext_fold[idx_neg] = pdir
        if len(idx_pos) > 0:
            mu_bl, sig, pdir = predict_ourmodel(X_test.iloc[idx_pos].copy(), pkg_pos)
            mu_ext_fold[idx_pos] = mu_bl
            sig_ext_fold[idx_pos] = sig
            pdir_ext_fold[idx_pos] = pdir

        mu_list.append(mu_ext_fold)
        sig_list.append(sig_ext_fold)
        pdir_list.append(pdir_ext_fold)

    mu_ext = np.mean(np.vstack(mu_list), axis=0)
    sig_ext = np.mean(np.vstack(sig_list), axis=0)
    pdir_ext = np.mean(np.vstack(pdir_list), axis=0)

    ext_inf = infer_seroconv_from_fold(df_test.reset_index(drop=True), strain, mu_ext, sig_ext)
    m_reg_ext = metrics_regression_logpost(df_test[post_col].values, ext_inf['mu_log_post'])
    p_mix_ext = best_beta * pdir_ext + (1.0 - best_beta) * ext_inf['p_ser_analytic']
    m_ser_ext = metrics_binary_full(y_test_ser, p_mix_ext, thr=best_thr)

    return {
        'Strain': strain,
        'Model': 'OurModel',
        'InputMode': input_mode,
        'Features_n': len(feats),
        'Int_R2': m_reg_int['R2'],
        'Ext_R2': m_reg_ext['R2'],
        'Int_RMSE': m_reg_int['RMSE'],
        'Ext_RMSE': m_reg_ext['RMSE'],
        'Int_FoldErr': m_reg_int['FoldErr'],
        'Ext_FoldErr': m_reg_ext['FoldErr'],
        'Int_Ser_AUC': m_ser_int['AUC'],
        'Ext_Ser_AUC': m_ser_ext['AUC'],
        'Int_Ser_Acc': m_ser_int['Acc'],
        'Ext_Ser_Acc': m_ser_ext['Acc'],
        'Ext_Ser_BalAcc': m_ser_ext['BalAcc'],
        'Beta_fusion': best_beta,
        'Thr_oof': best_thr,
    }


# Summarize results and differences
def add_delta_vs_baseline(df_ablation: pd.DataFrame, df_baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df_ablation.iterrows():
        base = df_baseline[df_baseline['Strain'] == row['Strain']].iloc[0]
        out = row.to_dict()
        out['Delta_Ext_R2_vs_FullOurModel'] = row['Ext_R2'] - base['Ext_R2']
        out['Delta_Ext_RMSE_vs_FullOurModel'] = row['Ext_RMSE'] - base['Ext_RMSE']
        out['Delta_Ext_FoldErr_vs_FullOurModel'] = row['Ext_FoldErr'] - base['Ext_FoldErr']
        out['Delta_Ext_AUC_vs_FullOurModel'] = row['Ext_Ser_AUC'] - base['Ext_Ser_AUC']
        out['Delta_Ext_Acc_vs_FullOurModel'] = row['Ext_Ser_Acc'] - base['Ext_Ser_Acc']
        out['Delta_Ext_BalAcc_vs_FullOurModel'] = row['Ext_Ser_BalAcc'] - base['Ext_Ser_BalAcc']
        rows.append(out)
    return pd.DataFrame(rows)


# Format the analysis report
def fmt_signed(x, nd=4):
    return f"{x:+.{nd}f}"


def build_model_ablation_text(df_model_only: pd.DataFrame, baseline: pd.DataFrame) -> str:
    lines = []
    lines.append("3.2 消融验证：性能增益源于模型协同\n")
    lines.append("为排除性能提升仅源于某个单一组件更强的混淆，本节在保持输入特征一致（full features）的前提下，将 OurModel 与其两个独立组件模型——LightGBM 与 TabTransformer——进行对比。下述结果均以 OurModel(full) 为内部参照，但正文表格仅呈现消融模型及其相对差值。\n")

    lines.append("在连续回归任务中，三个毒株上单组件模型相对于 OurModel(full) 的外部性能差值如下：")
    for strain in STRAINS:
        sub = df_model_only[df_model_only['Strain'] == strain]
        pieces = []
        for model in ['LightGBM', 'TabTransformer']:
            r = sub[sub['Model'] == model].iloc[0]
            pieces.append(
                f"{model} 的 ΔR²={fmt_signed(r['Delta_Ext_R2_vs_FullOurModel'])}，"
                f"ΔRMSE={fmt_signed(r['Delta_Ext_RMSE_vs_FullOurModel'])}"
            )
        lines.append(f"- {strain}：" + "；".join(pieces) + "。")

    lines.append("\n在二元分类任务中，单组件模型相对于 OurModel(full) 的外部分类差值如下：")
    for strain in STRAINS:
        sub = df_model_only[df_model_only['Strain'] == strain]
        pieces = []
        for model in ['LightGBM', 'TabTransformer']:
            r = sub[sub['Model'] == model].iloc[0]
            pieces.append(
                f"{model} 的 ΔAUC={fmt_signed(r['Delta_Ext_AUC_vs_FullOurModel'])}，"
                f"ΔAccuracy={fmt_signed(r['Delta_Ext_Acc_vs_FullOurModel'])}"
            )
        lines.append(f"- {strain}：" + "；".join(pieces) + "。")

    lines.append("\n若三个毒株上大多数 ΔR²/ΔAUC 为负、而 ΔRMSE 为正，则说明单独组件均难以达到联合框架的性能，支持“性能增益来源于 LightGBM 与 Transformer 的协同建模”这一解释。")
    return "\n".join(lines)


def build_input_ablation_text(df_input_only: pd.DataFrame, baseline: pd.DataFrame) -> str:
    lines = []
    lines.append("3.3 消融实验：多毒株联合特征的贡献验证\n")
    lines.append("本节在保持模型结构不变的条件下，仅改变输入特征范围，将 OurModel(full) 与 OurModel(single) 进行比较，以检验性能提升是否确实来源于跨毒株联合信息。\n")

    lines.append("在连续回归任务中，OurModel(single) 相对于 OurModel(full) 的外部差值如下：")
    for strain in STRAINS:
        r = df_input_only[df_input_only['Strain'] == strain].iloc[0]
        lines.append(
            f"- {strain}：ΔR²={fmt_signed(r['Delta_Ext_R2_vs_FullOurModel'])}，"
            f"ΔRMSE={fmt_signed(r['Delta_Ext_RMSE_vs_FullOurModel'])}，"
            f"ΔFold-error={fmt_signed(r['Delta_Ext_FoldErr_vs_FullOurModel'])}。"
        )

    lines.append("\n在二元分类任务中，OurModel(single) 相对于 OurModel(full) 的外部差值如下：")
    for strain in STRAINS:
        r = df_input_only[df_input_only['Strain'] == strain].iloc[0]
        lines.append(
            f"- {strain}：ΔAUC={fmt_signed(r['Delta_Ext_AUC_vs_FullOurModel'])}，"
            f"ΔAccuracy={fmt_signed(r['Delta_Ext_Acc_vs_FullOurModel'])}，"
            f"ΔBalanced Accuracy={fmt_signed(r['Delta_Ext_BalAcc_vs_FullOurModel'])}。"
        )

    lines.append("\n若三个毒株上 OurModel(single) 普遍表现为 ΔR²<0、ΔRMSE>0 且 ΔAUC<0，则可直接支持“完整模型的优势并非来自模型结构本身的偶然波动，而是来自多毒株联合输入所提供的额外信息”。")
    return "\n".join(lines)


# Run comparative analyses
def run_all_ablation(paths, age_filter='all'):
    df_viral = generate_viral_features()
    df_all = load_and_prepare_data(paths, df_viral, age_filter=age_filter)
    if df_all is None or df_all.empty:
        raise RuntimeError('No data loaded.')

    baseline_rows = []
    model_ablation_rows = []
    input_ablation_rows = []

    for strain in STRAINS:
        print(f"\n========== {strain} ==========")
        feats_full = get_feature_set(df_all, strain, input_mode='full')
        feats_single = get_feature_set(df_all, strain, input_mode='single')

        # Fit the full-feature reference
        print(f"[BASELINE] OurModel(full) | {strain}")
        baseline = run_ourmodel(df_all, strain, feats_full, input_mode='full')
        baseline_rows.append(baseline)

        # Evaluate standalone models
        print(f"[ABL-MODEL] LightGBM(full) | {strain}")
        model_ablation_rows.append(run_lightgbm_ablation(df_all, strain, feats_full))

        print(f"[ABL-MODEL] TabTransformer(full) | {strain}")
        model_ablation_rows.append(run_tabtransformer_ablation(df_all, strain, feats_full))

        # Evaluate the single-strain inputs
        print(f"[ABL-INPUT] OurModel(single) | {strain}")
        input_ablation_rows.append(run_ourmodel(df_all, strain, feats_single, input_mode='single'))

    df_baseline = pd.DataFrame(baseline_rows)
    df_model = pd.DataFrame(model_ablation_rows)
    df_input = pd.DataFrame(input_ablation_rows)

    df_model_out = add_delta_vs_baseline(df_model, df_baseline)
    df_input_out = add_delta_vs_baseline(df_input, df_baseline)

    return df_baseline, df_model_out, df_input_out


def save_outputs(df_baseline, df_model_out, df_input_out, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    baseline_path = os.path.join(out_dir, 'baseline_full_metrics.csv')
    model_path = os.path.join(out_dir, 'ablation_model_metrics.csv')
    input_path = os.path.join(out_dir, 'ablation_input_metrics.csv')
    txt_path = os.path.join(out_dir, 'ablation_analysis_cn.txt')
    log_path = os.path.join(out_dir, 'ablation_runtime_log.txt')

    df_baseline.to_csv(baseline_path, index=False, encoding='utf-8-sig')
    df_model_out.to_csv(model_path, index=False, encoding='utf-8-sig')
    df_input_out.to_csv(input_path, index=False, encoding='utf-8-sig')

    txt = []
    txt.append(build_model_ablation_text(df_model_out, df_baseline))
    txt.append("\n\n")
    txt.append(build_input_ablation_text(df_input_out, df_baseline))
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(''.join(txt))

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(logger.get_content())

    return {
        'baseline': baseline_path,
        'model_ablation': model_path,
        'input_ablation': input_path,
        'analysis_text': txt_path,
        'runtime_log': log_path,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('--- V131_ABLATION_SUITE ---')
    print('内部基线：OurModel(full)；最终只输出消融项与相对差值。')

    df_baseline, df_model_out, df_input_out = run_all_ablation(PATHS, age_filter='all')

    print('\n=== baseline_full_metrics (internal only) ===')
    print(df_baseline[['Strain', 'Model', 'InputMode', 'Ext_R2', 'Ext_RMSE', 'Ext_Ser_AUC', 'Ext_Ser_Acc']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n=== ablation_model_metrics (for paper 3.2) ===')
    print(df_model_out[['Strain', 'Model', 'Ext_R2', 'Ext_RMSE', 'Ext_Ser_AUC', 'Ext_Ser_Acc',
                        'Delta_Ext_R2_vs_FullOurModel', 'Delta_Ext_RMSE_vs_FullOurModel',
                        'Delta_Ext_AUC_vs_FullOurModel', 'Delta_Ext_Acc_vs_FullOurModel']]
          .to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n=== ablation_input_metrics (for paper 3.3) ===')
    print(df_input_out[['Strain', 'Model', 'InputMode', 'Ext_R2', 'Ext_RMSE', 'Ext_FoldErr', 'Ext_Ser_AUC', 'Ext_Ser_Acc',
                        'Delta_Ext_R2_vs_FullOurModel', 'Delta_Ext_RMSE_vs_FullOurModel', 'Delta_Ext_FoldErr_vs_FullOurModel',
                        'Delta_Ext_AUC_vs_FullOurModel', 'Delta_Ext_Acc_vs_FullOurModel']]
          .to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    saved = save_outputs(df_baseline, df_model_out, df_input_out, OUTPUT_DIR)
    print('\nSaved files:')
    for k, v in saved.items():
        print(f'  - {k}: {v}')




# Run and save the input ablation
def save_outputs_input_only(df_baseline, df_input_out, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    baseline_path = os.path.join(out_dir, 'baseline_full_metrics.csv')
    input_path = os.path.join(out_dir, 'ablation_input_metrics.csv')
    txt_path = os.path.join(out_dir, 'ablation_analysis_cn.txt')
    log_path = os.path.join(out_dir, 'ablation_runtime_log.txt')

    df_baseline.to_csv(baseline_path, index=False, encoding='utf-8-sig')
    df_input_out.to_csv(input_path, index=False, encoding='utf-8-sig')

    txt = build_input_ablation_text(df_input_out, df_baseline)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(txt)

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(logger.get_content())

    return {
        'baseline': baseline_path,
        'input_ablation': input_path,
        'analysis_text': txt_path,
        'runtime_log': log_path,
    }


def generate_word_report_input_only(output_dir, log_text, df_baseline, df_input_out, script_text):
    try:
        from docx import Document
        from docx.shared import Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except Exception:
        print('[WARN] python-docx not installed, skip report.')
        return None

    ts = time.strftime('%Y%m%d_%H%M%S')
    path = os.path.join(output_dir, f'V131_ABLATION_INPUT_ONLY_FROM_SUITE_Report_{ts}.docx')
    doc = Document()
    title = doc.add_heading('V131 3.3 输入消融（From Suite）', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f'Generated at: {ts}')

    doc.add_heading('1. baseline_full_metrics', level=1)
    if not df_baseline.empty:
        table = doc.add_table(rows=1, cols=len(df_baseline.columns))
        table.style = 'Table Grid'
        for i, c in enumerate(df_baseline.columns):
            table.rows[0].cells[i].text = str(c)
        for _, row in df_baseline.iterrows():
            cells = table.add_row().cells
            for i, v in enumerate(row.values):
                cells[i].text = f'{v:.4f}' if isinstance(v, float) else str(v)

    doc.add_heading('2. ablation_input_metrics', level=1)
    if not df_input_out.empty:
        table = doc.add_table(rows=1, cols=len(df_input_out.columns))
        table.style = 'Table Grid'
        for i, c in enumerate(df_input_out.columns):
            table.rows[0].cells[i].text = str(c)
        for _, row in df_input_out.iterrows():
            cells = table.add_row().cells
            for i, v in enumerate(row.values):
                cells[i].text = f'{v:.4f}' if isinstance(v, float) else str(v)

    doc.add_heading('3. 自动分析草稿', level=1)
    doc.add_paragraph(build_input_ablation_text(df_input_out, df_baseline))

    doc.add_heading('4. Runtime log', level=1)
    p = doc.add_paragraph()
    run = p.add_run(log_text)
    run.font.name = 'Courier New'
    run.font.size = Pt(8)

    doc.add_page_break()
    doc.add_heading('5. Full code', level=1)
    p2 = doc.add_paragraph()
    run2 = p2.add_run(script_text)
    run2.font.name = 'Courier New'
    run2.font.size = Pt(7)

    doc.save(path)
    return path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('--- V131_ABLATION_INPUT_ONLY_FROM_SUITE ---')
    print('严格复用 suite：仅输出 OurModel(full) 与 OurModel(single)。')

    df_viral = generate_viral_features()
    df_all = load_and_prepare_data(PATHS, df_viral, age_filter='all')
    if df_all is None or df_all.empty:
        raise RuntimeError('No data loaded.')

    baseline_rows = []
    input_ablation_rows = []

    for strain in STRAINS:
        print(f"\n========== {strain} ==========")
        feats_full = get_feature_set(df_all, strain, input_mode='full')
        feats_single = get_feature_set(df_all, strain, input_mode='single')

        print(f"[BASELINE] OurModel(full) | {strain}")
        baseline_rows.append(run_ourmodel(df_all, strain, feats_full, input_mode='full'))

        print(f"[ABL-INPUT] OurModel(single) | {strain}")
        input_ablation_rows.append(run_ourmodel(df_all, strain, feats_single, input_mode='single'))

    df_baseline = pd.DataFrame(baseline_rows)
    df_input = pd.DataFrame(input_ablation_rows)
    df_input_out = add_delta_vs_baseline(df_input, df_baseline)

    print('\n=== baseline_full_metrics (same as suite) ===')
    print(df_baseline[['Strain', 'Model', 'InputMode', 'Ext_R2', 'Ext_RMSE', 'Ext_FoldErr', 'Ext_Ser_AUC', 'Ext_Ser_Acc', 'Ext_Ser_BalAcc']]
          .to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\n=== ablation_input_metrics (same as suite 3.3) ===')
    print(df_input_out[['Strain', 'Model', 'InputMode', 'Ext_R2', 'Ext_RMSE', 'Ext_FoldErr', 'Ext_Ser_AUC', 'Ext_Ser_Acc',
                        'Delta_Ext_R2_vs_FullOurModel', 'Delta_Ext_RMSE_vs_FullOurModel', 'Delta_Ext_FoldErr_vs_FullOurModel',
                        'Delta_Ext_AUC_vs_FullOurModel', 'Delta_Ext_Acc_vs_FullOurModel']]
          .to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    saved = save_outputs_input_only(df_baseline, df_input_out, OUTPUT_DIR)

    try:
        with open(__file__, 'r', encoding='utf-8') as f:
            script_text = f.read()
    except Exception:
        script_text = '[WARN] Cannot read __file__.'

    report_path = generate_word_report_input_only(OUTPUT_DIR, logger.get_content(), df_baseline, df_input_out, script_text)
    saved['word_report'] = report_path if report_path else ''

    print('\nSaved files:')
    for k, v in saved.items():
        print(f'  - {k}: {v}')


if __name__ == '__main__':
    start = time.time()
    try:
        set_seed(SEED)
        main()
    except Exception as e:
        import traceback
        print(f'\n[Critical Error] {e}')
        traceback.print_exc()
        raise SystemExit(1) from e
    finally:
        sys.stdout = logger.terminal
        print(f'\nTotal Time: {(time.time() - start) / 60:.1f} min')
