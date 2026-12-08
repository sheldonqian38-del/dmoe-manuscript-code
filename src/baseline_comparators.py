# -*- coding: utf-8 -*-
"""Fit and evaluate Lasso, Random Forest, and LightGBM reference models."""

import os
import io
import sys
import time
import warnings
import traceback
import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    average_precision_score, brier_score_loss, log_loss,
    confusion_matrix, f1_score, matthews_corrcoef
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

warnings.simplefilter("ignore")

# Configuration
STRAINS = ["H1N1", "H3N2", "B"]
SHEET_NAME = os.environ.get("DMOE_SHEET", '免疫原性数据 (2)')

SEED = 42
N_SPLITS = 5
FIXED_THRESHOLD = 0.5

OUTPUT_DIR = os.environ.get("DMOE_OUTPUT_DIR", "outputs")
DATA_DIR = os.environ.get("DMOE_DATA_DIR", "inputs")
PATHS = {year: os.path.join(DATA_DIR, f"{year}.xlsx") for year in (2012, 2014, 2015)}

REPORT_MAIN_COLS = [
    "Strain", "Model", "Train_n", "Test_n", "Thr_oof",
    "Int_R2", "Ext_R2",
    "Int_RMSE", "Ext_RMSE",
    "Int_FoldErr", "Ext_FoldErr",
    "Int_MAE", "Ext_MAE",
    "Int_Spearman", "Ext_Spearman",
    "Int_Ser_AUC", "Ext_Ser_AUC",
    "Int_Ser_PRAUC", "Ext_Ser_PRAUC",
    "Ext_Ser_Acc", "Ext_Ser_BalAcc",
    "Ext_Ser_F1", "Ext_Ser_MCC",
    "Ext_Ser_PPV", "Ext_Ser_NPV",
    "Ext_Ser_Brier", "Ext_Ser_LogLoss",
    "Ext_Ser_TPR", "Ext_Ser_TNR"
]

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

np.random.seed(SEED)

# Load trial workbooks
df_list = []

for year, path in PATHS.items():
    if not os.path.exists(path):
        print(f"[WARN] missing: {path}")
        continue

    df = pd.read_excel(path, sheet_name=SHEET_NAME)

    rename_dict = {
        "性别": "Sex",
        "年龄（月）": "Age_months",
        "年龄（岁）": "Age_years",
        "试验分组": "Group",
        "BMI (kg/m^2)": "BMI"
    }
    for s in STRAINS:
        rename_dict[f"{s}1"] = f"{s}_pre"
        rename_dict[f"{s}2"] = f"{s}_post"
        rename_dict[f"{s}11"] = f"{s}_pre"
        rename_dict[f"{s}12"] = f"{s}_post"

    df.rename(columns={k: v for k, v in rename_dict.items() if k in df.columns}, inplace=True)
    df["year"] = year

    for s in STRAINS:
        for t in ["pre", "post"]:
            col = f"{s}_{t}"
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].replace("<10", 5.0), errors="coerce")

    keep_cols = ["Age_months", "Age_years", "Sex", "BMI", "Group", "year"]
    for s in STRAINS:
        keep_cols.extend([f"{s}_pre", f"{s}_post"])

    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    for s in STRAINS:
        pre_col = f"{s}_pre"
        post_col = f"{s}_post"

        if pre_col in df.columns and post_col in df.columns:
            df[f"{s}_log_post"] = np.log(df[post_col].where(df[post_col] > 0))

            df[f"{s}_seroconv"] = np.where(
                df[pre_col] < 10,
                np.where(df[post_col] >= 40, 1, 0),
                np.where(df[post_col] >= 4 * df[pre_col], 1, 0)
            )

    df_list.append(df)

if len(df_list) == 0:
    print("[ERROR] no data loaded.")
    sys.stdout = logger.terminal
    raise SystemExit()

df_all = pd.concat(df_list, ignore_index=True)

# Define development and external cohorts
df_train_pool = df_all[df_all["year"].isin([2012, 2014])].copy()
df_2015 = df_all[df_all["year"] == 2015].copy()
df_test = df_2015[df_2015["Group"] == "对照组"].copy()

print("=== BASELINE ONLY: Lasso + RandomForest + LightGBM ===")
print(f"[Data] Train pool: {len(df_train_pool)} (2012+2014)")
print(f"[Data] External test: {len(df_test)} (2015 control)")

# Fit and evaluate reference models
results = []
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
model_names = ["Lasso", "RandomForest", "LightGBM"]

for strain in STRAINS:
    pre_col = f"{strain}_pre"
    post_col = f"{strain}_post"
    log_post_col = f"{strain}_log_post"
    ser_col = f"{strain}_seroconv"

    need_cols = ["Age_months", "Age_years", "Sex", "BMI", "Group", "year", pre_col, post_col, log_post_col, ser_col]
    need_cols = [c for c in need_cols if c in df_train_pool.columns and c in df_test.columns]

    df_tr = df_train_pool[need_cols].dropna().copy()
    df_te = df_test[need_cols].dropna().copy()

    if df_tr.empty or df_te.empty:
        print(f"[SKIP] {strain}: empty after dropna")
        continue

    feature_cols = ["Age_months", "Age_years", "Sex", "BMI", "Group", "year", pre_col]
    feature_cols = [c for c in feature_cols if c in df_tr.columns]

    X = df_tr[feature_cols].reset_index(drop=True)
    y_reg = df_tr[log_post_col].reset_index(drop=True)
    y_cls = df_tr[ser_col].astype(int).reset_index(drop=True)

    X_ext = df_te[feature_cols].reset_index(drop=True)
    y_ext_reg = df_te[log_post_col].values
    y_ext_cls = df_te[ser_col].astype(int).values

    cat_cols = [c for c in feature_cols if c in ["Sex", "Group"]]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    for model_name in model_names:
        if model_name == "LightGBM" and not HAS_LGBM:
            print(f"  - {strain} | {model_name} skipped (lightgbm not installed)")
            continue

        print(f"  - {strain} | {model_name}")

        if model_name == "Lasso":
            reg_model = Lasso(alpha=0.01, random_state=SEED)
            clf_model = LogisticRegression(max_iter=2000, solver="lbfgs")
        elif model_name == "RandomForest":
            reg_model = RandomForestRegressor(
                n_estimators=500, max_depth=14, n_jobs=-1, random_state=SEED
            )
            clf_model = RandomForestClassifier(
                n_estimators=500, max_depth=14, n_jobs=-1, random_state=SEED
            )
        elif model_name == "LightGBM":
            reg_model = LGBMRegressor(
                n_estimators=800,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=SEED,
                verbose=-1
            )
            clf_model = LGBMClassifier(
                n_estimators=800,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=SEED,
                verbose=-1
            )

        reg_pipe = Pipeline([
            ("pre", preprocessor),
            ("model", reg_model)
        ])
        clf_pipe = Pipeline([
            ("pre", preprocessor),
            ("model", clf_model)
        ])

        oof_pred_reg = np.zeros(len(X), dtype=float)
        oof_pred_prob = np.zeros(len(X), dtype=float)

        for tr_idx, va_idx in kf.split(X):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr_reg, y_va_reg = y_reg.iloc[tr_idx], y_reg.iloc[va_idx]
            y_tr_cls, y_va_cls = y_cls.iloc[tr_idx], y_cls.iloc[va_idx]

            reg_pipe.fit(X_tr, y_tr_reg)
            clf_pipe.fit(X_tr, y_tr_cls)

            oof_pred_reg[va_idx] = reg_pipe.predict(X_va)
            oof_pred_prob[va_idx] = clf_pipe.predict_proba(X_va)[:, 1]

        thr_oof = FIXED_THRESHOLD
        oof_pred_cls = (oof_pred_prob >= thr_oof).astype(int)

        # Summarize out-of-fold regression
        int_r2 = r2_score(y_reg, oof_pred_reg)
        int_rmse = np.sqrt(mean_squared_error(y_reg, oof_pred_reg))
        int_mae = mean_absolute_error(y_reg, oof_pred_reg)
        int_spearman = spearmanr(y_reg, oof_pred_reg).correlation

        int_fold = np.median(
            np.maximum(
                np.exp(oof_pred_reg) / np.exp(y_reg),
                np.exp(y_reg) / np.exp(oof_pred_reg)
            )
        )

        # Summarize out-of-fold classification
        if len(np.unique(y_cls)) == 2:
            int_auc = roc_auc_score(y_cls, oof_pred_prob)
            int_prauc = average_precision_score(y_cls, oof_pred_prob)
        else:
            int_auc = np.nan
            int_prauc = np.nan

        # Refit on the development cohort
        reg_pipe.fit(X, y_reg)
        clf_pipe.fit(X, y_cls)

        ext_pred_reg = reg_pipe.predict(X_ext)
        ext_pred_prob = clf_pipe.predict_proba(X_ext)[:, 1]
        ext_pred_cls = (ext_pred_prob >= thr_oof).astype(int)

        # Evaluate external regression
        ext_r2 = r2_score(y_ext_reg, ext_pred_reg)
        ext_rmse = np.sqrt(mean_squared_error(y_ext_reg, ext_pred_reg))
        ext_mae = mean_absolute_error(y_ext_reg, ext_pred_reg)
        ext_spearman = spearmanr(y_ext_reg, ext_pred_reg).correlation

        ext_fold = np.median(
            np.maximum(
                np.exp(ext_pred_reg) / np.exp(y_ext_reg),
                np.exp(y_ext_reg) / np.exp(ext_pred_reg)
            )
        )

        # Evaluate external classification
        if len(np.unique(y_ext_cls)) == 2:
            ext_auc = roc_auc_score(y_ext_cls, ext_pred_prob)
            ext_prauc = average_precision_score(y_ext_cls, ext_pred_prob)
        else:
            ext_auc = np.nan
            ext_prauc = np.nan

        ext_acc = accuracy_score(y_ext_cls, ext_pred_cls)
        ext_balacc = balanced_accuracy_score(y_ext_cls, ext_pred_cls)
        ext_f1 = f1_score(y_ext_cls, ext_pred_cls)
        ext_mcc = matthews_corrcoef(y_ext_cls, ext_pred_cls)
        ext_brier = brier_score_loss(y_ext_cls, ext_pred_prob)
        ext_logloss = log_loss(y_ext_cls, np.clip(ext_pred_prob, 1e-7, 1 - 1e-7))

        tn, fp, fn, tp = confusion_matrix(y_ext_cls, ext_pred_cls, labels=[0, 1]).ravel()
        ext_tpr = tp / max(1, tp + fn)
        ext_tnr = tn / max(1, tn + fp)
        ext_ppv = tp / max(1, tp + fp)
        ext_npv = tn / max(1, tn + fn)

        results.append({
            "Strain": strain,
            "Model": model_name,
            "Train_n": int(len(X)),
            "Test_n": int(len(X_ext)),
            "Thr_oof": float(thr_oof),

            "Int_R2": float(int_r2),
            "Ext_R2": float(ext_r2),
            "Int_RMSE": float(int_rmse),
            "Ext_RMSE": float(ext_rmse),
            "Int_FoldErr": float(int_fold),
            "Ext_FoldErr": float(ext_fold),
            "Int_MAE": float(int_mae),
            "Ext_MAE": float(ext_mae),
            "Int_Spearman": float(int_spearman),
            "Ext_Spearman": float(ext_spearman),

            "Int_Ser_AUC": float(int_auc) if pd.notna(int_auc) else np.nan,
            "Ext_Ser_AUC": float(ext_auc) if pd.notna(ext_auc) else np.nan,
            "Int_Ser_PRAUC": float(int_prauc) if pd.notna(int_prauc) else np.nan,
            "Ext_Ser_PRAUC": float(ext_prauc) if pd.notna(ext_prauc) else np.nan,
            "Ext_Ser_Acc": float(ext_acc),
            "Ext_Ser_BalAcc": float(ext_balacc),
            "Ext_Ser_F1": float(ext_f1),
            "Ext_Ser_MCC": float(ext_mcc),
            "Ext_Ser_PPV": float(ext_ppv),
            "Ext_Ser_NPV": float(ext_npv),
            "Ext_Ser_Brier": float(ext_brier),
            "Ext_Ser_LogLoss": float(ext_logloss),
            "Ext_Ser_TPR": float(ext_tpr),
            "Ext_Ser_TNR": float(ext_tnr)
        })

df_result = pd.DataFrame(results)

# Write the metrics report
if df_result.empty:
    print("[WARN] empty result table.")
else:
    main_cols = [c for c in REPORT_MAIN_COLS if c in df_result.columns]
    df_main = df_result[main_cols].copy()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    result_csv = os.path.join(OUTPUT_DIR, "baseline_3models_main_results.csv")
    df_main.to_csv(result_csv, index=False, encoding="utf-8-sig")
    print(f"[Saved] result table: {result_csv}")

    log_path = os.path.join(OUTPUT_DIR, "baseline_3models_run_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(logger.get_content())
    print(f"[Saved] run log: {log_path}")

    if HAS_DOCX:
        ts = time.strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(OUTPUT_DIR, f"Baseline_3Models_Main_Report_{ts}.docx")
        doc = Document()

        title = doc.add_heading("Influenza Vaccine Immunogenicity Prediction: Baseline Model Main Report", 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph(f"Generated at: {ts}")

        doc.add_heading("1. Baseline model setting", level=1)
        doc.add_paragraph("Lasso、Random Forest 和 LightGBM 被用作基线方法。")

        doc.add_heading("2. Experiment protocol", level=1)
        doc.add_paragraph("Training pool = 2012 + 2014; External test = 2015 control group.")
        doc.add_paragraph("Strain-specific modeling: H1N1 / H3N2 / B are trained independently.")
        doc.add_paragraph("Task-specific modeling: continuous prediction and seroconversion classification are modeled separately.")
        doc.add_paragraph("5-fold OOF evaluation is used on the training pool; fixed classification threshold = 0.5.")
        doc.add_paragraph("Input variables are restricted to raw baseline variables only.")

        doc.add_heading("3. Main performance summary", level=1)
        table = doc.add_table(rows=1, cols=len(df_main.columns))
        table.style = "Table Grid"

        for i, col in enumerate(df_main.columns):
            table.rows[0].cells[i].text = str(col)

        for _, row in df_main.iterrows():
            cells = table.add_row().cells
            for i, v in enumerate(row.values):
                if isinstance(v, float):
                    cells[i].text = f"{v:.4f}"
                else:
                    cells[i].text = str(v)

        try:
            with open(os.path.abspath(__file__), "r", encoding="utf-8") as f:
                script_text = f.read()
        except Exception:
            script_text = "[WARN] Cannot read __file__."

        doc.add_heading("4. Run log", level=1)
        p = doc.add_paragraph()
        run = p.add_run(logger.get_content())
        run.font.name = "Courier New"
        run.font.size = Pt(8)

        doc.add_page_break()
        doc.add_heading("5. Full code", level=1)
        p2 = doc.add_paragraph()
        run2 = p2.add_run(script_text)
        run2.font.name = "Courier New"
        run2.font.size = Pt(7)

        doc.save(report_path)
        print(f"[Word Report] saved: {report_path}")

sys.stdout = logger.terminal
print("\n=== DONE ===")
