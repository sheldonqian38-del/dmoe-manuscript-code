# -*- coding: utf-8 -*-
"""Summarize the DMoE tree regressors with SHAP by strain and routing head."""

import os
import io
import sys
import time
import copy
import warnings
import itertools
from textwrap import shorten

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

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

try:
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    HAS_DOCX = True
except Exception:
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

# Feature labels for the report
def build_feature_description_map():
    desc = {
        "Sex": "性别。",
        "Age_months": "年龄（月）。",
        "Age_years": "年龄（岁）。",
        "BMI": "身体质量指数。",
        "mean_log_pre": "所有毒株基线对数滴度的均值，反映整体免疫背景。",
        "max_log_pre": "所有毒株基线对数滴度的最大值，反映最强预存免疫。",
        "Birth_Year": "出生年份。",
        "Birth_Era": "基于出生年份划分的免疫印迹时代。",
        "Birth_Era_Code": "免疫印迹时代编码。",
        "Group": "试验分组（如对照组/试验组）。",
        "year": "试验年份。",
        "age_group": "年龄分层（婴幼儿/成人）。",
        "Inject_History_Proxy": "接种史代理变量（log1p(年龄)）。",
    }
    for s in STRAINS:
        desc[f"{s}_pre"] = f"{s}免前滴度。"
        desc[f"{s}_post"] = f"{s}免后滴度。"
        desc[f"{s}_log_pre"] = f"{s}基线对数滴度。"
        desc[f"{s}_log_post"] = f"{s}免后对数滴度。"
        desc[f"{s}_log_fold"] = f"{s}对数倍数变化 ln(Fold)。"
        desc[f"{s}_pre_lt10"] = f"{s}免前滴度是否低于检测下限（<10）的指示变量。"
        desc[f"{s}_post_lt10"] = f"{s}免后滴度是否低于检测下限（<10）的指示变量。"
        desc[f"{s}_is_baseline_negative"] = f"{s}基线滴度是否为阴性（<10）。"
        desc[f"{s}_log_pre_sq"] = f"{s}基线对数滴度的平方项，用于刻画非线性关系。"
        desc[f"{s}_inter_hist"] = f"{s}基线对数滴度与接种史代理变量的交互项。"
        desc[f"{s}_neg_x_era"] = f"{s}基线阴性状态与免疫印迹时代编码的交互项。"
        desc[f"{s}_pre_group"] = f"{s}基线滴度分组（Neg/Low/Med/High）。"
        desc[f"{s}_A3"] = f"{s}毒株HA序列前三个主成分模长，表征综合抗原漂移。"
        for pc in range(1, 11):
            desc[f"{s}_Seq_PC{pc}"] = f"{s}毒株HA序列的第{pc}主成分，表征抗原变异。"
        for o in STRAINS:
            if o != s:
                desc[f"{s}_cross_{o}"] = f"{o}毒株的基线对数滴度（在{s}模型中作为交叉特征）。"
    return desc

FEATURE_DESC_MAP = build_feature_description_map()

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

# Load trial data and build features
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
        if 'Age_years' in df.columns:
            df['age_group'] = np.where(df['Age_years'] < 3, 'Infant', 'Adult')
        else:
            df['age_group'] = 'Unknown'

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

        for o in [x for x in STRAINS if x != s]:
            if f"{o}_log_pre" in df_all.columns:
                df_all[f"{s}_cross_{o}"] = df_all[f"{o}_log_pre"]
            else:
                df_all[f"{s}_cross_{o}"] = 0.0

    df_all.fillna(0, inplace=True)
    return df_all

# Define the TabTransformer and tree leaf embeddings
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
            pre_nn["le"][c] = le
            pre_gb["le"][c] = le
            cat_dims.append(len(le.classes_) + 1)
    if cont_cols:
        Xc = X_train[cont_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        pre_nn["scaler"] = StandardScaler().fit(Xc)
    return pre_nn, pre_gb, cat_dims


def transform_cat(df, pre, cat_cols):
    if not cat_cols:
        return np.zeros((len(df), 0), dtype=np.int64)
    x_cat = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for i, c in enumerate(cat_cols):
        le = pre["le"][c]
        vals = df[c].astype(str).values
        x_cat[:, i] = [le.transform([v])[0] if v in le.classes_ else len(le.classes_) for v in vals]
    return x_cat


def transform_cont(df, scaler, cont_cols):
    if cont_cols:
        Xc = df[cont_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        return scaler.transform(Xc)
    return np.zeros((len(df), 0), dtype=np.float32)


def transform_gbm_input(df, pre_gb, cat_cols, feature_cols):
    X_gb = df.reindex(columns=feature_cols, fill_value=0).copy()
    for c in cat_cols:
        le = pre_gb["le"][c]
        X_gb[c] = X_gb[c].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    X_gb = X_gb.apply(pd.to_numeric, errors="coerce").fillna(0)
    return X_gb


def assert_no_post_feature_leakage(feature_cols, context=""):
    forbidden_keywords = ["_post", "log_post", "post_lt10"]
    bad_cols = [c for c in feature_cols if any(k in c for k in forbidden_keywords)]
    if bad_cols:
        prefix = f"[{context}] " if context else ""
        raise ValueError(f"{prefix}SHAP feature leakage detected: {bad_cols}")

# Calculate SHAP values for the tree regressor
def compute_gbm_shap_summary(model_gb, X_gb_df, feature_desc_map=None):
    if not HAS_SHAP:
        raise ImportError("当前环境未安装 shap。请先运行: pip install shap")
    if X_gb_df is None or len(X_gb_df) == 0:
        return pd.DataFrame(columns=["Feature", "MeanAbsSHAP", "SampleN", "特征说明"])

    explainer = shap.TreeExplainer(model_gb)
    shap_values = explainer.shap_values(X_gb_df)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected shap_values shape: {shap_values.shape}")

    mean_abs = np.abs(shap_values).mean(axis=0)
    out = pd.DataFrame({
        "Feature": X_gb_df.columns.tolist(),
        "MeanAbsSHAP": mean_abs,
        "SampleN": int(X_gb_df.shape[0]),
    })
    if feature_desc_map is None:
        out["特征说明"] = ""
    else:
        out["特征说明"] = out["Feature"].map(feature_desc_map).fillna("特征说明待补充。")
    out = out.sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
    return out




def compute_gbm_shap_raw(model_gb, X_gb_df):
    """Return per-sample SHAP values in feature order."""
    if not HAS_SHAP:
        raise ImportError("当前环境未安装 shap。请先运行: pip install shap")
    if X_gb_df is None or len(X_gb_df) == 0:
        return None

    explainer = shap.TreeExplainer(model_gb)
    shap_values = explainer.shap_values(X_gb_df)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected shap_values shape: {shap_values.shape}")
    return shap_values

def aggregate_shap_across_folds(shap_records, top_k=10):
    if not shap_records:
        empty_full = pd.DataFrame(columns=[
            "Strain", "Head", "Feature", "MeanAbsSHAP", "SD_AbsSHAP", "FoldN", "SampleN", "特征说明"
        ])
        empty_top = pd.DataFrame(columns=[
            "Strain", "Head", "Feature", "MeanAbsSHAP", "Rank", "特征说明"
        ])
        return empty_full, empty_top

    df = pd.DataFrame(shap_records)
    g = df.groupby(["Strain", "Head", "Feature", "特征说明"], dropna=False)
    full = g.agg(
        MeanAbsSHAP=("MeanAbsSHAP", "mean"),
        SD_AbsSHAP=("MeanAbsSHAP", "std"),
        FoldN=("Fold", "nunique"),
        SampleN=("SampleN", "sum")
    ).reset_index()
    full["SD_AbsSHAP"] = full["SD_AbsSHAP"].fillna(0.0)
    full = full.sort_values(["Strain", "Head", "MeanAbsSHAP"], ascending=[True, True, False]).reset_index(drop=True)

    top_rows = []
    for (strain, head), sub in full.groupby(["Strain", "Head"]):
        sub = sub.sort_values("MeanAbsSHAP", ascending=False).head(top_k).copy()
        sub["Rank"] = np.arange(1, len(sub) + 1)
        top_rows.append(sub[["Strain", "Head", "Feature", "MeanAbsSHAP", "Rank", "特征说明"]])
    top10 = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame(columns=[
        "Strain", "Head", "Feature", "MeanAbsSHAP", "Rank", "特征说明"
    ])
    return full, top10

# Render SHAP plots
def _safe_short_label(x, width=26):
    return shorten(str(x), width=width, placeholder="…")


def plot_shap_top10_bar_single(df_top10, out_dir, prefix="V131_SHAP"):
    """Plot the ten highest-ranked features for one strain and routing head."""
    os.makedirs(out_dir, exist_ok=True)
    if not HAS_MPL or df_top10 is None or df_top10.empty:
        return []

    paths = []
    order = [("H1N1", "Neg"), ("H1N1", "Pos"), ("H3N2", "Neg"), ("H3N2", "Pos"), ("B", "Neg"), ("B", "Pos")]
    for strain, head in order:
        sub = df_top10[(df_top10["Strain"] == strain) & (df_top10["Head"] == head)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("MeanAbsSHAP", ascending=True)

        fig, ax = plt.subplots(figsize=(8.2, 5.8), constrained_layout=True)
        labels = [_safe_short_label(v, width=30) for v in sub["Feature"]]
        ax.barh(labels, sub["MeanAbsSHAP"].values)
        ax.set_title(f"{strain} - {head} Top10 SHAP")
        ax.set_xlabel("Mean |SHAP|")
        ax.set_ylabel("Feature")
        ax.tick_params(axis='y', labelsize=10)

        path = os.path.join(out_dir, f"{prefix}_{strain}_{head}_Top10.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_shap_top10_panel(df_top10, out_dir, prefix="V131_SHAP"):
    """Arrange the SHAP feature rankings in a three-by-two panel."""
    os.makedirs(out_dir, exist_ok=True)
    if not HAS_MPL or df_top10 is None or df_top10.empty:
        return None

    order = [("H1N1", "Neg"), ("H1N1", "Pos"), ("H3N2", "Neg"), ("H3N2", "Pos"), ("B", "Neg"), ("B", "Pos")]
    fig, axes = plt.subplots(3, 2, figsize=(14, 18), constrained_layout=True)
    axes = axes.flatten()

    for ax, (strain, head) in zip(axes, order):
        sub = df_top10[(df_top10["Strain"] == strain) & (df_top10["Head"] == head)].copy()
        if sub.empty:
            ax.axis("off")
            continue
        sub = sub.sort_values("MeanAbsSHAP", ascending=True)
        labels = [_safe_short_label(v, width=22) for v in sub["Feature"]]
        ax.barh(labels, sub["MeanAbsSHAP"].values)
        ax.set_title(f"{strain} - {head}")
        ax.set_xlabel("Mean |SHAP|")
        ax.tick_params(axis='y', labelsize=9)

    fig.suptitle("Top 10 SHAP Features by Strain and Routing Head", fontsize=16)
    panel_path = os.path.join(out_dir, f"{prefix}_Top10_Panel.png")
    fig.savefig(panel_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return panel_path



def plot_shap_beeswarm_all(shap_raw_records, out_dir, prefix="V131_SHAP", top_k=10):
    """Plot per-sample SHAP values for each strain and routing head."""
    os.makedirs(out_dir, exist_ok=True)
    if not HAS_MPL or not HAS_SHAP or not shap_raw_records:
        return []

    paths = []
    order = [("H1N1", "Neg"), ("H1N1", "Pos"), ("H3N2", "Neg"), ("H3N2", "Pos"), ("B", "Neg"), ("B", "Pos")]
    grouped = {}
    for strain, head in order:
        grouped[(strain, head)] = [x for x in shap_raw_records if x["Strain"] == strain and x["Head"] == head]

    for strain, head in order:
        items = grouped.get((strain, head), [])
        if not items:
            continue

        X_all = pd.concat([it["X"] for it in items], axis=0, ignore_index=True)
        shap_all = np.vstack([it["SHAP"] for it in items])

        fig = plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_all,
            X_all,
            plot_type="dot",
            max_display=top_k,
            show=False
        )
        plt.title(f"{strain} - {head} SHAP Beeswarm")
        plt.tight_layout()
        path = os.path.join(out_dir, f"{prefix}_{strain}_{head}_Beeswarm.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_shap_beeswarm_panel(shap_raw_records, out_dir, prefix="V131_SHAP", top_k=10):
    """Combine six beeswarm plots into a three-by-two panel."""
    if not HAS_MPL or not HAS_SHAP:
        return None

    single_paths = plot_shap_beeswarm_all(shap_raw_records, out_dir, prefix=prefix, top_k=top_k)
    if not single_paths:
        return None

    order = [("H1N1", "Neg"), ("H1N1", "Pos"), ("H3N2", "Neg"), ("H3N2", "Pos"), ("B", "Neg"), ("B", "Pos")]
    ordered_paths = []
    for strain, head in order:
        path = os.path.join(out_dir, f"{prefix}_{strain}_{head}_Beeswarm.png")
        if os.path.exists(path):
            ordered_paths.append((f"{strain} - {head}", path))
        else:
            ordered_paths.append((f"{strain} - {head}", None))

    fig, axes = plt.subplots(3, 2, figsize=(14, 18), constrained_layout=True)
    axes = axes.flatten()

    for ax, (title, path) in zip(axes, ordered_paths):
        if path is None:
            ax.axis("off")
            continue
        img = plt.imread(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    panel_path = os.path.join(out_dir, f"{prefix}_Beeswarm_Panel.png")
    fig.savefig(panel_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return panel_path

# Train and evaluate each routing head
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
    strain_name="UNKNOWN",
    viral_cols=None,
    viral_weight_nn=1.0,
    seed=42
):
    set_seed(seed)

    feature_cols = X_train.columns.tolist()

    cat_cols = [c for c in X_train.columns
                if (X_train[c].dtype == "object") or ("group" in c.lower()) or ("era" in c.lower())]
    cont_cols = [c for c in X_train.columns if c not in cat_cols]

    pre_nn, pre_gb, cat_dims = build_preprocessors(X_train, cat_cols, cont_cols)

    X_tr_gb = transform_gbm_input(X_train, pre_gb, cat_cols, feature_cols)
    X_va_gb = transform_gbm_input(X_val, pre_gb, cat_cols, feature_cols)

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

    xtr_cat = transform_cat(X_train, pre_nn, cat_cols)
    xva_cat = transform_cat(X_val, pre_nn, cat_cols)
    xtr_cont = transform_cont(X_train, pre_nn["scaler"], cont_cols)
    xva_cont = transform_cont(X_val, pre_nn["scaler"], cont_cols)

    viral_cont_idx = []
    if viral_cols is not None and len(viral_cols) > 0:
        viral_cont_idx = [cont_cols.index(c) for c in viral_cols if c in cont_cols]
        if len(viral_cont_idx) > 0 and float(viral_weight_nn) != 1.0:
            xtr_cont[:, viral_cont_idx] = xtr_cont[:, viral_cont_idx] * float(viral_weight_nn)
            xva_cont[:, viral_cont_idx] = xva_cont[:, viral_cont_idx] * float(viral_weight_nn)

    age_idx = cont_cols.index("Age_years") if "Age_years" in cont_cols else None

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

    pos_n = float(np.sum(y_train_ser.values == 1))
    neg_n = float(np.sum(y_train_ser.values == 0))
    if pos_n > 0 and neg_n > 0:
        pos_weight_value = float(np.clip(neg_n / max(pos_n, 1.0), 0.5, 5.0))
    else:
        pos_weight_value = 1.0

    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32)
    crit_cls = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_tensor)

    lambda_cls_local = float(NN_CONFIG["lambda_cls_by_strain"].get(strain_name, 0.8))

    best_es_score = 1e18
    best_w = copy.deepcopy(model_nn.state_dict())
    bad = 0

    drift_lambda = float(ROBUST_CFG["drift_lambda_by_strain"].get(strain_name, 0.0))
    age_lambda = float(ROBUST_CFG["age_lambda_by_strain"].get(strain_name, 0.0))

    for _ in range(NN_CONFIG["max_epochs"]):
        model_nn.train()
        for xc, xn, xl, yy, yser, ww in train_loader:
            opt.zero_grad()
            mu, log_sigma, ser_logit = model_nn(xc, xn, xl)

            loss_reg = crit_reg(mu, log_sigma, yy, w=ww)
            bce = crit_cls(ser_logit, yser)
            loss_cls = (bce * ww).sum() / torch.clamp(ww.sum(), min=1e-8)

            loss = loss_reg + lambda_cls_local * loss_cls

            if ROBUST_CFG["use_drift_monotonic"] and (drift_lambda > 0) and (len(viral_cont_idx) > 0):
                xn_up = xn.clone()
                scale = float(np.random.uniform(ROBUST_CFG["drift_scale_low"], ROBUST_CFG["drift_scale_high"]))
                xn_up[:, viral_cont_idx] = xn_up[:, viral_cont_idx] * scale
                mu_up, _, _ = model_nn(xc, xn_up, xl)
                margin = float(ROBUST_CFG["drift_margin"])
                mono_pen = torch.relu(mu_up - mu + margin)
                loss_mono = (mono_pen * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
                loss = loss + drift_lambda * loss_mono

            if ROBUST_CFG["use_age_consistency"] and (age_lambda > 0) and (age_idx is not None) and (xn.size(1) > age_idx):
                xn_age = xn.clone()
                jitter = torch.randn_like(xn_age[:, age_idx:age_idx + 1]) * (ROBUST_CFG["age_jitter_std_years"] / 10.0)
                xn_age[:, age_idx:age_idx + 1] = xn_age[:, age_idx:age_idx + 1] + jitter
                mu_age, _, _ = model_nn(xc, xn_age, xl)
                loss_age = ((mu_age - mu) ** 2 * ww).sum() / torch.clamp(ww.sum(), min=1e-8)
                loss = loss + age_lambda * loss_age

            loss.backward()
            opt.step()

        model_nn.eval()
        vloss = 0.0
        val_prob_all = []
        val_y_all = []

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

        if len(np.unique(val_y_all)) == 2:
            val_auc = float(roc_auc_score(val_y_all, val_prob_all))
        else:
            val_auc = 0.5

        earlystop_score = vloss - NN_CONFIG["earlystop_auc_weight"] * val_auc

        if earlystop_score < best_es_score - NN_CONFIG["min_delta"]:
            best_es_score = earlystop_score
            best_w = copy.deepcopy(model_nn.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= NN_CONFIG["patience"]:
                break

    model_nn.load_state_dict(best_w)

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
        "feature_cols": feature_cols,
        "lambda_cls_local": lambda_cls_local,
        "pos_weight_value": pos_weight_value,
    }
    return pkg


def predict_fold_distribution_and_directprob(X_df, pkg):
    model_nn = pkg["model_nn"]
    model_gb = pkg["model_gb"]
    pre_nn = pkg["pre_nn"]
    pre_gb = pkg["pre_gb"]
    cat_cols = pkg["cat_cols"]
    cont_cols = pkg["cont_cols"]
    viral_cont_idx = pkg.get("viral_cont_idx", [])
    viral_weight_nn = pkg.get("viral_weight_nn", 1.0)
    feat_cols = pkg["feature_cols"]

    X_used = X_df.reindex(columns=feat_cols, fill_value=0).copy()
    X_gb = transform_gbm_input(X_used, pre_gb, cat_cols, feat_cols)

    leaf = model_gb.apply(X_gb).astype(np.int64)
    mu_gb = model_gb.predict(X_gb)

    xcat = transform_cat(X_used, pre_nn, cat_cols)
    xcont = transform_cont(X_used, pre_nn["scaler"], cont_cols)

    if len(viral_cont_idx) > 0 and float(viral_weight_nn) != 1.0:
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

# Predict titers and derive seroconversion probabilities
def infer_seroconv_from_fold(df, strain, mu_fold, sigma_fold, bias_logpost=0.0):
    log_pre = df[f"{strain}_log_pre"].values.astype(float)
    pre_titer = df[f"{strain}_pre"].values.astype(float)

    mu_log_post = log_pre + mu_fold - float(bias_logpost)
    sigma_log_post = sigma_fold

    mask_sus = pre_titer < THRESH_NEG
    p_ser = np.zeros(len(df), dtype=float)

    p_ser[mask_sus] = prob_geq(mu_log_post[mask_sus], sigma_log_post[mask_sus], LOG_40)
    p_ser[~mask_sus] = prob_geq(mu_fold[~mask_sus], sigma_fold[~mask_sus], LOG_4)

    return {"mu_log_post": mu_log_post, "p_ser_analytic": np.clip(p_ser, 0.0, 1.0)}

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
    out["Brier"] = float(brier_score_loss(y_true, p))
    try:
        out["LogLoss"] = float(log_loss(y_true, np.clip(p, 1e-7, 1 - 1e-7)))
    except Exception:
        out["LogLoss"] = np.nan
    out["ECE"] = float(expected_calibration_error(y_true, p, n_bins=ece_bins))

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        out["TPR"] = tp / max(1, tp + fn)
        out["TNR"] = tn / max(1, tn + fp)
    except Exception:
        out["TPR"] = np.nan
        out["TNR"] = np.nan

    return out


def metrics_regression_logpost(y_true_log_post, pred_mu_log_post):
    y_true = np.asarray(y_true_log_post, dtype=float)
    y_pred = np.asarray(pred_mu_log_post, dtype=float)

    r2 = float(r2_score(y_true, y_pred))
    rmse_ln = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    fold_err_median = compute_fold_error(np.exp(y_true), np.exp(y_pred))
    fold_err_lancet = folderr_lancet_from_log_rmse(rmse_ln, log_base="ln")

    return {"R2": r2, "RMSE": rmse_ln, "FoldErr": fold_err_median, "FoldErr_Lancet": fold_err_lancet}

# Format the SHAP report
def _contains_any(features, patterns):
    for f in features:
        for p in patterns:
            if p in f:
                return True
    return False


def build_shap_interpretation_text(df_top10):
    if df_top10 is None or df_top10.empty:
        return "SHAP 结果为空，无法生成解释文本。"

    lines = []
    lines.append(
        "为解释模型（Scheme C）在不同毒株及不同路由头（Neg-head 与 Pos-head）下的决策逻辑，"
        "我们对内部梯度提升树（GBM）层进行了 SHAP 分析，并分别统计了各头部的十大关键特征。"
        "需要说明的是，此处的 SHAP 值解释针对模型的连续预测中间目标——对数倍数变化（ln(Fold)）。"
        "该贡献通过关系式 ln(Post) = ln(Pre) + ln(Fold) 传递至最终连续输出；"
        "同时，二元结局（血清阳转）的解析概率依赖于预测分布参数（μ, σ）与判定阈值，"
        "因此这些对 ln(Fold) 起主导作用的特征，同样是构成二元结局性能差异的关键来源。"
    )

    all_feats = df_top10["Feature"].tolist()
    neg_feats = df_top10[df_top10["Head"] == "Neg"]["Feature"].tolist()
    pos_feats = df_top10[df_top10["Head"] == "Pos"]["Feature"].tolist()

    baseline_flag = _contains_any(all_feats, ["_log_pre", "_pre_lt10", "_log_pre_sq"])
    neg_seq_flag = _contains_any(neg_feats, ["_Seq_PC"])
    neg_summary_flag = _contains_any(neg_feats, ["mean_log_pre", "max_log_pre"])
    pos_cross_flag = _contains_any(pos_feats, ["_cross_"])

    if baseline_flag:
        lines.append(
            "从 SHAP 分析呈现的一致模式可以看出，基线滴度相关特征（如 log_pre、pre_lt10、log_pre_sq）"
            "在所有毒株及两个路由头中均占据核心地位，这与免疫原性预测的生物学机制直觉相符，"
            "表明模型并未依赖难以解释的“黑箱”捷径。"
        )

    if neg_seq_flag or neg_summary_flag or pos_cross_flag:
        segs = []
        if neg_seq_flag or neg_summary_flag:
            seg = "在低基线（Neg-head）人群中"
            parts = []
            if neg_seq_flag:
                parts.append("病毒序列主成分（Seq_PC）")
            if neg_summary_flag:
                parts.append("反映整体免疫背景的汇总特征（如 mean_log_pre、max_log_pre）")
            seg += "，" + "以及".join(parts) + "频繁出现在关键特征中"
            segs.append(seg)
        if pos_cross_flag:
            segs.append("在高基线（Pos-head）人群中，交叉特征（如 H1N1_cross_H3N2、B_cross_H3N2）则显示出重要性")

        lines.append(
            "更深入地，分析揭示了跨毒株信息利用的模式：" + "；".join(segs) + "。"
            "这一发现为“完整特征（full）相较于单毒株特征（single）能带来稳定性能增益”提供了直接的机制解释："
            "跨毒株信息并非简单的噪声叠加，而是在不同的免疫背景亚群中，作为额外的“免疫暴露与背景”代理变量，"
            "帮助模型更稳定地刻画对数倍数变化（ln(Fold)）的规律，进而通过影响连续预测分布，"
            "改善血清阳转判别的准确性。"
        )

    return "\n\n".join(lines)

# Run cross-validation and compute SHAP values
def run_cv_ser_only_with_shap(paths, df_viral_features, age_filter="all", shap_eval_on="val"):
    print("\n--- V131_SER_ROBUST + SHAP (Scheme C) ---")
    print(f"[Routing] log_pre < ln(40) => Neg-head; log_pre >= ln(40) => Pos-head")
    print(f"[Seroconv rule] pre<10 post>=40 else fold>=4")
    print(f"[SHAP] Explain internal GBM against target ln(Fold), aggregated across CV folds")

    df_all = load_and_prepare_data(paths, df_viral_features, age_filter=age_filter)
    if df_all is None or df_all.empty:
        print("[ERROR] no data")
        return [], pd.DataFrame(), pd.DataFrame(), ""

    df_train_pool = df_all[df_all["year"].isin([2012, 2014])].copy()
    df_2015 = df_all[df_all["year"] == 2015].copy()
    df_test = df_2015[df_2015["Group"] == "对照组"].copy()

    print(f"[Data] Train pool: {len(df_train_pool)} (2012+2014)")
    print(f"[Data] External test: {len(df_test)} (2015 control)")

    results = []
    shap_records = []
    shap_raw_records = []
    viral_pca_cols = [c for c in df_train_pool.columns if "Seq_PC" in c]

    for strain in STRAINS:
        target_fold = f"{strain}_log_fold"
        post_col = f"{strain}_log_post"
        ser_label = f"{strain}_seroconv"

        if target_fold not in df_train_pool.columns:
            print(f"[SKIP] {strain}: missing {target_fold}")
            continue

        base = ["Age_months", "Sex", "age_group", "BMI", "mean_log_pre", "max_log_pre",
                "Birth_Year", "Birth_Era", "Group", "year"]

        a3_col = f"{strain}_A3"
        strain_spec = [f"{strain}_{f}" for f in
                       ["log_pre", "is_baseline_negative", "neg_x_era", "log_pre_sq", "inter_hist", "pre_group"]]
        if f"{strain}_pre_lt10" in df_train_pool.columns:
            strain_spec.append(f"{strain}_pre_lt10")

        cross = [f"{strain}_cross_{o}" for o in STRAINS if o != strain]
        viral_cols = [c for c in viral_pca_cols if c.startswith(f"{strain}_Seq_PC")]

        if strain in DROP_YEAR_WHEN_VIRAL_FOR_STRAIN and DROP_YEAR_WHEN_VIRAL_FOR_STRAIN[strain]:
            if len(viral_cols) > 0:
                base = [c for c in base if c != "year"]

        feats = base + [a3_col] + strain_spec + cross + viral_cols
        feats = [c for c in list(dict.fromkeys(feats)) if c in df_train_pool.columns]
        assert_no_post_feature_leakage(feats, context=f"{strain} feature assembly")

        X = df_train_pool[feats].reset_index(drop=True)
        y_fold = df_train_pool[target_fold].reset_index(drop=True)
        y_ser = df_train_pool[ser_label].astype(int).reset_index(drop=True)

        log_pre_route = df_train_pool[f"{strain}_log_pre"].reset_index(drop=True)
        route_mask_all = (log_pre_route.values.astype(float) < ROUTE_LOG_CUT)

        base_w = df_train_pool["year"].apply(lambda yy: 3.0 if yy == 2014 else 1.0).reset_index(drop=True)
        neg_col = f"{strain}_is_baseline_negative"
        if neg_col in df_train_pool.columns:
            bw = df_train_pool[neg_col].apply(lambda z: 1.5 if z == 1 else 1.0).reset_index(drop=True)
        else:
            bw = pd.Series(1.0, index=df_train_pool.index).reset_index(drop=True)
        w = base_w * bw

        viral_weight_this = float(VIRAL_WEIGHT_BY_STRAIN.get(strain, 1.0))
        viral_cols_for_weight = viral_cols if (strain in VIRAL_WEIGHT_BY_STRAIN and len(viral_cols) > 0) else None

        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

        fold_pkgs = []
        oof_mu_fold = np.zeros(len(X), dtype=float)
        oof_sig_fold = np.zeros(len(X), dtype=float)
        oof_p_direct = np.zeros(len(X), dtype=float)

        for f, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
            tr_neg = tr_idx[route_mask_all[tr_idx]]
            tr_pos = tr_idx[~route_mask_all[tr_idx]]
            va_neg = va_idx[route_mask_all[va_idx]]
            va_pos = va_idx[~route_mask_all[va_idx]]

            if (len(tr_neg) >= MIN_HEAD_N_TRAIN) and (len(va_neg) >= MIN_HEAD_N_VAL):
                pkg_neg = train_one_head_gaussian_multitask(
                    X.iloc[tr_neg].copy(), y_fold.iloc[tr_neg].copy(), y_ser.iloc[tr_neg].copy(),
                    X.iloc[va_neg].copy(), y_fold.iloc[va_neg].copy(), y_ser.iloc[va_neg].copy(),
                    w.iloc[tr_neg].copy(),
                    strain_name=strain, viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED
                )
                shap_neg_idx = va_neg if shap_eval_on == "val" else tr_neg
            else:
                pkg_neg = train_one_head_gaussian_multitask(
                    X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                    X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                    w.iloc[tr_idx].copy(),
                    strain_name=strain, viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED
                )
                shap_neg_idx = va_neg if (shap_eval_on == "val" and len(va_neg) > 0) else tr_neg

            if (len(tr_pos) >= MIN_HEAD_N_TRAIN) and (len(va_pos) >= MIN_HEAD_N_VAL):
                pkg_pos = train_one_head_gaussian_multitask(
                    X.iloc[tr_pos].copy(), y_fold.iloc[tr_pos].copy(), y_ser.iloc[tr_pos].copy(),
                    X.iloc[va_pos].copy(), y_fold.iloc[va_pos].copy(), y_ser.iloc[va_pos].copy(),
                    w.iloc[tr_pos].copy(),
                    strain_name=strain, viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED
                )
                shap_pos_idx = va_pos if shap_eval_on == "val" else tr_pos
            else:
                pkg_pos = train_one_head_gaussian_multitask(
                    X.iloc[tr_idx].copy(), y_fold.iloc[tr_idx].copy(), y_ser.iloc[tr_idx].copy(),
                    X.iloc[va_idx].copy(), y_fold.iloc[va_idx].copy(), y_ser.iloc[va_idx].copy(),
                    w.iloc[tr_idx].copy(),
                    strain_name=strain, viral_cols=viral_cols_for_weight, viral_weight_nn=viral_weight_this, seed=SEED
                )
                shap_pos_idx = va_pos if (shap_eval_on == "val" and len(va_pos) > 0) else tr_pos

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

            for head_name, pkg_head, eval_idx in [
                ("Neg", pkg_neg, shap_neg_idx),
                ("Pos", pkg_pos, shap_pos_idx),
            ]:
                if eval_idx is None or len(eval_idx) == 0:
                    continue
                X_eval = X.iloc[eval_idx].reindex(columns=feats, fill_value=0).copy()
                assert_no_post_feature_leakage(X_eval.columns.tolist(), context=f"{strain}-{head_name} SHAP input")
                X_eval_gb = transform_gbm_input(X_eval, pkg_head["pre_gb"], pkg_head["cat_cols"], pkg_head["feature_cols"])
                shap_df_one = compute_gbm_shap_summary(
                    model_gb=pkg_head["model_gb"],
                    X_gb_df=X_eval_gb,
                    feature_desc_map=FEATURE_DESC_MAP
                )
                shap_df_one["Strain"] = strain
                shap_df_one["Head"] = head_name
                shap_df_one["Fold"] = f
                shap_records.extend(shap_df_one[[
                    "Strain", "Head", "Fold", "Feature", "MeanAbsSHAP", "SampleN", "特征说明"
                ]].to_dict("records"))

                shap_raw = compute_gbm_shap_raw(pkg_head["model_gb"], X_eval_gb)
                if shap_raw is not None:
                    shap_raw_records.append({
                        "Strain": strain,
                        "Head": head_name,
                        "Fold": f,
                        "X": X_eval_gb.copy(),
                        "SHAP": shap_raw.copy(),
                    })

            fold_pkgs.append({"neg": pkg_neg, "pos": pkg_pos})

            print(
                f"  [{strain}] Fold {f}/5 done. "
                f"alpha_neg={pkg_neg['alpha']:.2f}, alpha_pos={pkg_pos['alpha']:.2f}, "
                f"SHAP_neg_n={len(shap_neg_idx)}, SHAP_pos_n={len(shap_pos_idx)}",
                end="\r"
            )

        print(f"\n  [{strain}] CV complete.")

        internal_inf = infer_seroconv_from_fold(df_train_pool.reset_index(drop=True), strain, oof_mu_fold, oof_sig_fold, bias_logpost=0.0)
        m_reg_int = metrics_regression_logpost(df_train_pool[post_col].values, internal_inf["mu_log_post"])

        y_ser_int = y_ser.values
        p_ser_analytic_int = internal_inf["p_ser_analytic"]

        best_beta = 0.5
        best_thr = 0.5
        best_score = -1e18

        for beta in np.linspace(0.0, 1.0, 51):
            p_mix = beta * oof_p_direct + (1.0 - beta) * p_ser_analytic_int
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

        p_ser_mix_int = best_beta * oof_p_direct + (1.0 - best_beta) * p_ser_analytic_int
        m_ser_int = metrics_binary_full(y_ser_int, p_ser_mix_int, thr=best_thr)

        X_ext = df_test.reindex(columns=feats, fill_value=0).copy()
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

        ext_inf = infer_seroconv_from_fold(df_test, strain, mu_ext, sig_ext, bias_logpost=0.0)
        m_reg_ext = metrics_regression_logpost(df_test[post_col].values, ext_inf["mu_log_post"])

        p_ser_analytic_ext = ext_inf["p_ser_analytic"]
        p_ser_mix_ext = best_beta * p_dir_ext + (1.0 - best_beta) * p_ser_analytic_ext

        y_ser_ext = df_test[ser_label].astype(int).values
        m_ser_ext = metrics_binary_full(y_ser_ext, p_ser_mix_ext, thr=best_thr)

        print(f"  [{strain}] Internal Reg: R2={m_reg_int['R2']:.3f}, RMSE={m_reg_int['RMSE']:.3f}, FoldErr={m_reg_int['FoldErr']:.2f}x")
        print(f"  [{strain}] External Reg: R2={m_reg_ext['R2']:.3f}, RMSE={m_reg_ext['RMSE']:.3f}, FoldErr={m_reg_ext['FoldErr']:.2f}x")
        print(
            f"  [{strain}] Seroconv: beta={best_beta:.2f}, thr={best_thr:.3f} | "
            f"Int AUC={m_ser_int['AUC']:.3f}, Ext AUC={m_ser_ext['AUC']:.3f}, "
            f"Ext Acc={m_ser_ext['Acc']:.3f}, Ext BalAcc={m_ser_ext['BalAcc']:.3f}"
        )

        results.append({
            "Strain": strain,
            "Features_n": len(feats),
            "Train_n": int(len(df_train_pool)),
            "Test_n": int(len(df_test)),
            "Bias_logpost": 0.0,
            "Beta_fusion": best_beta,
            "Thr_oof": best_thr,
            "Alpha_neg_mean": float(np.mean([pk["neg"]["alpha"] for pk in fold_pkgs])),
            "Alpha_pos_mean": float(np.mean([pk["pos"]["alpha"] for pk in fold_pkgs])),
            "ViralWeight_NN": viral_weight_this,
            "Robust_DriftLambda": float(ROBUST_CFG["drift_lambda_by_strain"].get(strain, 0.0)),
            "Robust_AgeLambda": float(ROBUST_CFG["age_lambda_by_strain"].get(strain, 0.0)),
            "LambdaCls": float(NN_CONFIG["lambda_cls_by_strain"].get(strain, 0.8)),
            "Int_R2": m_reg_int["R2"],
            "Ext_R2": m_reg_ext["R2"],
            "Int_RMSE": m_reg_int["RMSE"],
            "Ext_RMSE": m_reg_ext["RMSE"],
            "Int_FoldErr": m_reg_int["FoldErr"],
            "Ext_FoldErr": m_reg_ext["FoldErr"],
            "Int_Ser_AUC": m_ser_int["AUC"],
            "Ext_Ser_AUC": m_ser_ext["AUC"],
            "Int_Ser_Acc": m_ser_int["Acc"],
            "Ext_Ser_Acc": m_ser_ext["Acc"],
            "Ext_Ser_BalAcc": m_ser_ext["BalAcc"],
            "Ext_Ser_TPR": m_ser_ext["TPR"],
            "Ext_Ser_TNR": m_ser_ext["TNR"],
            "Ext_Ser_ECE": m_ser_ext["ECE"],
            "Ext_Ser_LogLoss": m_ser_ext["LogLoss"],
        })

    df_shap_full, df_shap_top10 = aggregate_shap_across_folds(shap_records, top_k=10)
    interpretation_text = build_shap_interpretation_text(df_shap_top10)
    return results, df_shap_full, df_shap_top10, interpretation_text, shap_raw_records

# Write metrics, plots, and the Word report
def save_outputs(output_dir, df_metrics, df_shap_full, df_shap_top10, interpretation_text):
    os.makedirs(output_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    metrics_path = os.path.join(output_dir, f"V131_metrics_{ts}.csv")
    shap_full_path = os.path.join(output_dir, f"V131_SHAP_full_{ts}.csv")
    shap_top10_path = os.path.join(output_dir, f"V131_SHAP_top10_{ts}.csv")
    text_path = os.path.join(output_dir, f"V131_SHAP_interpretation_{ts}.txt")

    if df_metrics is not None and not df_metrics.empty:
        df_metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    if df_shap_full is not None and not df_shap_full.empty:
        df_shap_full.to_csv(shap_full_path, index=False, encoding="utf-8-sig")
    if df_shap_top10 is not None and not df_shap_top10.empty:
        df_shap_top10.to_csv(shap_top10_path, index=False, encoding="utf-8-sig")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(interpretation_text or "")

    return {
        "metrics_csv": metrics_path,
        "shap_full_csv": shap_full_path,
        "shap_top10_csv": shap_top10_path,
        "interpretation_txt": text_path,
        "timestamp": ts,
    }


def generate_word_report(output_dir, log_text, df_res, df_shap_top10, interpretation_text,
                         script_text, shap_panel_path=None, shap_single_paths=None,
                         beeswarm_panel_path=None, beeswarm_single_paths=None):
    if not HAS_DOCX:
        print("[WARN] python-docx not installed, skip report.")
        return None

    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"V131_SER_ROBUST_SHAP_Report_{ts}.docx")
    doc = Document()

    title = doc.add_heading(
        "V131 Scheme C + SHAP Report: Dual-Head MoE + GBM Inner-Layer SHAP for ln(Fold)", 0
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Generated at: {ts}")

    doc.add_heading("1. Method summary", level=1)
    doc.add_paragraph("Training pool = 2012 + 2014; external test = 2015 control; 5-fold OOF ensemble.")
    doc.add_paragraph("Core continuous target: ln(Fold)=ln(Post)-ln(Pre).")
    doc.add_paragraph("Scheme C routing: log_pre < ln(40) -> Neg-head; otherwise -> Pos-head.")
    doc.add_paragraph("Each head uses GBM for ln(Fold), then fuses GBM leaf embeddings with TabTransformer.")
    doc.add_paragraph("SHAP is computed on the inner GBM layer, so the explanation target is ln(Fold), not the binary endpoint directly.")

    doc.add_heading("2. SHAP interpretation text", level=1)
    for para in (interpretation_text or "").split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    doc.add_heading("3. Summary metrics", level=1)
    if df_res is not None and not df_res.empty:
        table = doc.add_table(rows=1, cols=len(df_res.columns))
        table.style = "Table Grid"
        for i, c in enumerate(df_res.columns):
            table.rows[0].cells[i].text = str(c)
        for _, row in df_res.iterrows():
            cells = table.add_row().cells
            for i, v in enumerate(row.values):
                cells[i].text = f"{v:.4f}" if isinstance(v, float) else str(v)

    doc.add_heading("4. SHAP Top10", level=1)
    if df_shap_top10 is not None and not df_shap_top10.empty:
        show_cols = ["Strain", "Head", "Feature", "MeanAbsSHAP", "Rank", "特征说明"]
        table = doc.add_table(rows=1, cols=len(show_cols))
        table.style = "Table Grid"
        for i, c in enumerate(show_cols):
            table.rows[0].cells[i].text = str(c)
        for _, row in df_shap_top10[show_cols].iterrows():
            cells = table.add_row().cells
            for i, v in enumerate(row.values):
                cells[i].text = f"{v:.6f}" if isinstance(v, float) else str(v)

    doc.add_heading("5. SHAP Figures", level=1)
    if shap_panel_path is not None and os.path.exists(shap_panel_path):
        doc.add_paragraph("5.1 Top10 SHAP 总图（3x2 panel）")
        doc.add_picture(shap_panel_path, width=Inches(6.5))
    if shap_single_paths:
        doc.add_paragraph("5.2 各毒株/路由头 Top10 单图")
        for p in shap_single_paths:
            if os.path.exists(p):
                doc.add_paragraph(os.path.basename(p))
                doc.add_picture(p, width=Inches(5.8))

    if beeswarm_panel_path is not None and os.path.exists(beeswarm_panel_path):
        doc.add_paragraph("5.3 SHAP beeswarm 总图（3x2 panel）")
        doc.add_picture(beeswarm_panel_path, width=Inches(6.5))
    if beeswarm_single_paths:
        doc.add_paragraph("5.4 各毒株/路由头 beeswarm 单图")
        for p in beeswarm_single_paths:
            if os.path.exists(p):
                doc.add_paragraph(os.path.basename(p))
                doc.add_picture(p, width=Inches(5.8))

    doc.add_heading("6. Runtime log", level=1)
    p = doc.add_paragraph()
    run = p.add_run(log_text)
    run.font.name = "Courier New"
    run.font.size = Pt(8)

    doc.add_page_break()
    doc.add_heading("7. Full code", level=1)
    p2 = doc.add_paragraph()
    run2 = p2.add_run(script_text)
    run2.font.name = "Courier New"
    run2.font.size = Pt(7)

    doc.save(path)
    print(f"\n[Word Report] generated: {path}")
    return path

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("--- V131_SER_ROBUST + SHAP (Enhanced Scheme C + Plots) ---")

    if not HAS_SHAP:
        raise ImportError("shap 未安装，请先 pip install shap")
    if not HAS_MPL:
        raise ImportError("matplotlib 未安装，请先 pip install matplotlib")

    df_viral_features = generate_viral_features()
    results, df_shap_full, df_shap_top10, interpretation_text, shap_raw_records = run_cv_ser_only_with_shap(
        PATHS, df_viral_features, age_filter="all", shap_eval_on="val"
    )

    df_res = pd.DataFrame(results)

    print("\n=== Summary Metrics ===")
    if not df_res.empty:
        with pd.option_context("display.width", 300):
            print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== SHAP Top10 ===")
    if df_shap_top10 is not None and not df_shap_top10.empty:
        with pd.option_context("display.width", 400):
            print(df_shap_top10.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== SHAP Interpretation Text ===")
    print(interpretation_text)

    paths_out = save_outputs(OUTPUT_DIR, df_res, df_shap_full, df_shap_top10, interpretation_text)

    shap_panel_path = plot_shap_top10_panel(df_shap_top10, OUTPUT_DIR, prefix="V131_SHAP")
    shap_single_paths = plot_shap_top10_bar_single(df_shap_top10, OUTPUT_DIR, prefix="V131_SHAP")
    beeswarm_panel_path = plot_shap_beeswarm_panel(shap_raw_records, OUTPUT_DIR, prefix="V131_SHAP", top_k=10)
    beeswarm_single_paths = [os.path.join(OUTPUT_DIR, f"V131_SHAP_{s}_{h}_Beeswarm.png") for s, h in [("H1N1","Neg"),("H1N1","Pos"),("H3N2","Neg"),("H3N2","Pos"),("B","Neg"),("B","Pos")] if os.path.exists(os.path.join(OUTPUT_DIR, f"V131_SHAP_{s}_{h}_Beeswarm.png"))]

    try:
        script_path = os.path.abspath(__file__)
        with open(script_path, "r", encoding="utf-8") as f:
            script_text = f.read()
    except Exception:
        script_text = "[WARN] Cannot read __file__."

    report_path = generate_word_report(
        OUTPUT_DIR,
        logger.get_content(),
        df_res,
        df_shap_top10,
        interpretation_text,
        script_text,
        shap_panel_path=shap_panel_path,
        shap_single_paths=shap_single_paths,
        beeswarm_panel_path=beeswarm_panel_path,
        beeswarm_single_paths=beeswarm_single_paths,
    )

    print("\n=== Output files ===")
    for k, v in paths_out.items():
        if k != "timestamp":
            print(f"{k}: {v}")
    if shap_panel_path is not None:
        print(f"shap_panel_png: {shap_panel_path}")
    for i, p in enumerate(shap_single_paths, start=1):
        print(f"shap_single_{i}: {p}")
    if beeswarm_panel_path is not None:
        print(f"beeswarm_panel_png: {beeswarm_panel_path}")
    for i, p in enumerate(beeswarm_single_paths, start=1):
        print(f"beeswarm_single_{i}: {p}")
    if report_path is not None:
        print(f"word_report: {report_path}")

    return {
        "metrics": df_res,
        "shap_full": df_shap_full,
        "shap_top10": df_shap_top10,
        "interpretation_text": interpretation_text,
        "output_paths": paths_out,
        "shap_panel_path": shap_panel_path,
        "shap_single_paths": shap_single_paths,
        "beeswarm_panel_path": beeswarm_panel_path,
        "beeswarm_single_paths": beeswarm_single_paths,
        "report_path": report_path,
    }


if __name__ == "__main__":
    start = time.time()
    try:
        set_seed(SEED)
        main()
    except Exception as e:
        import traceback
        print(f"\n[Critical Error] {e}")
        traceback.print_exc()
        raise SystemExit(1) from e
    finally:
        sys.stdout = logger.terminal
        print(f"\nTotal Time: {(time.time() - start) / 60:.1f} min")
