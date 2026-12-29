"""
Section 10 (Analysis Approaches), Step 9 -- Interpretable ML & Forecasting (RQ6)
TAPR Teacher Turnover Panel, school years 2013-14 through 2023-24 (YEAR 2014-2024)

Approach:
  Two supervised targets, both predicted from features known as of year t
  (a genuine next-year forecast, not a same-year correlation):
    1. Regression: DPSTURNR at t+1 (the district's own next-year turnover).
    2. Classification: a binary "spike" flag -- did the district's turnover
       jump by more than a threshold from t to t+1? The threshold is the
       85th percentile of year-over-year changes in the TRAINING split only
       (not the full panel, to avoid leaking test-period information into
       the label definition), so "spike" means roughly the top 15% of
       year-over-year increases as seen in the training era.

  Two model families per the plan: Random Forest (scikit-learn) and a
  gradient-boosted-tree model. The plan names "XGBoost/LightGBM" as either
  option; XGBoost is used here as the single boosting model (both installed
  and importable in this environment, but running near-duplicate boosting
  libraries would not add real value for an interpretability-focused step,
  so one was chosen rather than both -- disclosed here per project
  convention for substitutions).

  Train/test split is TIME-BASED, not random: training rows are those whose
  CURRENT year is 2014-2021 (predicting 2015-2022), and the held-out test
  rows are those whose current year is 2022-2023 (predicting 2023-2024) --
  the panel's two most recent transitions. A random split would let the
  model see districts' later years during training and "predict" earlier
  years, which is not how a real forecasting deployment would ever work and
  would overstate accuracy.

  A naive persistence baseline (predict next year's turnover = this year's
  turnover, i.e. no change) is reported alongside both models for the
  regression task, since "beats last year's value" is the real bar a
  forecasting model needs to clear, not an R² of zero.

  Interpretability: SHAP (TreeExplainer, exact for tree ensembles) for
  global feature importance and two illustrative local (single-district)
  explanations; scikit-learn's partial dependence / ICE for the two or
  three top features, to look for the plan's named "thresholds" -- a kink
  or plateau in a feature's effect rather than a smooth linear relationship.

  IMPORTANT SCOPE NOTE, consistent with Step 4's finding: only features
  genuinely available as of year t are used (current-year staffing
  composition + static covariates). District-level "turnover dynamics"
  summary features built in Section 9/Feature Engineering (e.g., a
  district's whole-panel volatility or CAGR) are deliberately EXCLUDED here
  even though they exist, because those summaries are computed over the
  district's ENTIRE 2014-2024 history and would leak future information
  into a year-t forecast -- the same leakage risk Step 4 flagged for
  contemporaneous vs. lagged predictors, one level up.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix)
from sklearn.inspection import PartialDependenceDisplay
import xgboost as xgb
import shap

RANDOM_STATE = 42

plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["axes.grid"] = False
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["text.color"] = "black"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"

BLUE = "#4C72B0"
RED = "#C0392B"
GREEN = "#4C9A6A"
GRAY = "#888888"


def style_axes(ax):
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("black")
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(axis="both", colors="black")
    ax.grid(False)


# ==================================================================
# 1. Load, merge lookups, build current -> next-year modeling frame
# ==================================================================
panel = pd.read_csv("tapr_teacher_turnover_panel_2014_2024_CLEANED.csv", low_memory=False)
clean = panel.loc[~panel["is_closure_final_year"]].copy()

askted = pd.read_csv("askted_region_lookup.csv")[["DISTRICT", "District Type"]].drop_duplicates(subset="DISTRICT")
askted["DISTRICT"] = askted["DISTRICT"].astype(int)
saipe = pd.read_csv("saipe_2022_texas_districts.csv")
saipe["poverty_rate"] = 100 * saipe["school_age_in_poverty"] / saipe["school_age_population_5_17"]
saipe = saipe[["DISTRICT", "poverty_rate"]]
locale = pd.read_csv("nces_locale_lookup_2022.csv")[["DISTRICT", "NCES_LOCALE_BUCKET"]].drop_duplicates(subset="DISTRICT")
exposure = pd.read_csv("exposure_features.csv")[["DISTRICT", "E_d_primary_z"]]
exposure["DISTRICT"] = exposure["DISTRICT"].astype(int)  # stored as zero-padded text in the CSV

clean["log_teacher_fte"] = np.log(clean["DPSTTOFC"].clip(lower=1))

cur_cols = ["DISTRICT", "YEAR", "DPSTURNR", "beginning_teacher_share", "DPSTKIDR",
            "DPSTEXPA", "DPSTTENA", "log_teacher_fte"]
cur = clean[cur_cols].rename(columns={"YEAR": "cur_year", "DPSTURNR": "cur_turnover"})
tgt = clean[["DISTRICT", "YEAR", "DPSTURNR"]].rename(columns={"YEAR": "tgt_year", "DPSTURNR": "tgt_turnover"})
cur["tgt_year"] = cur["cur_year"] + 1

frame = cur.merge(tgt, on=["DISTRICT", "tgt_year"], how="inner")
frame = frame.merge(askted, on="DISTRICT", how="left")
frame = frame.merge(saipe, on="DISTRICT", how="left")
frame = frame.merge(locale, on="DISTRICT", how="left")
frame = frame.merge(exposure, on="DISTRICT", how="left")
frame["charter_flag"] = (frame["District Type"] == "CHARTER").astype(float)
frame = pd.get_dummies(frame, columns=["NCES_LOCALE_BUCKET"], prefix="locale", dtype=float)
for col in ["locale_Suburban", "locale_Town", "locale_Rural"]:
    if col not in frame.columns:
        frame[col] = 0.0
# Urban is the reference (omitted) category, matching Step 7's convention

FEATURES = ["cur_turnover", "beginning_teacher_share", "DPSTKIDR", "DPSTEXPA", "DPSTTENA",
            "log_teacher_fte", "cur_year", "charter_flag", "poverty_rate",
            "locale_Suburban", "locale_Town", "locale_Rural", "E_d_primary_z"]

model_df = frame.dropna(subset=FEATURES + ["tgt_turnover"]).copy()
model_df[FEATURES] = model_df[FEATURES].astype(float)  # newer scikit-learn rejects integer columns in partial dependence
print(f"Modeling frame: {model_df.shape[0]} district-year-transitions (of {frame.shape[0]} candidate rows before dropna), "
      f"{model_df['DISTRICT'].nunique()} districts")

train = model_df.loc[model_df["cur_year"] <= 2021].copy()
test = model_df.loc[model_df["cur_year"] >= 2022].copy()
print(f"Train (current year 2014-2021, predicting 2015-2022): {train.shape[0]} rows")
print(f"Test (current year 2022-2023, predicting 2023-2024): {test.shape[0]} rows")

X_train, y_train = train[FEATURES], train["tgt_turnover"]
X_test, y_test = test[FEATURES], test["tgt_turnover"]

# ==================================================================
# 2. Spike label (85th percentile of TRAIN-only year-over-year change)
# ==================================================================
train_delta = train["tgt_turnover"] - train["cur_turnover"]
spike_threshold = train_delta.quantile(0.85)
print(f"\nSpike threshold (85th pct of TRAIN yoy delta): {spike_threshold:.2f} points")

model_df["yoy_delta"] = model_df["tgt_turnover"] - model_df["cur_turnover"]
model_df["spike"] = (model_df["yoy_delta"] > spike_threshold).astype(int)
train["spike"] = (train_delta > spike_threshold).astype(int)
test_delta = test["tgt_turnover"] - test["cur_turnover"]
test["spike"] = (test_delta > spike_threshold).astype(int)
print(f"Train spike rate: {train['spike'].mean():.1%} ({train['spike'].sum()}/{len(train)})")
print(f"Test spike rate: {test['spike'].mean():.1%} ({test['spike'].sum()}/{len(test)})")

y_train_cls, y_test_cls = train["spike"], test["spike"]

# ==================================================================
# 3. Regression models: Random Forest, XGBoost, persistence baseline
# ==================================================================
baseline_pred = X_test["cur_turnover"].values  # "no change" forecast

rf_reg = RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=10,
                                random_state=RANDOM_STATE, n_jobs=-1)
rf_reg.fit(X_train, y_train)
rf_pred = rf_reg.predict(X_test)

xgb_reg = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE)
xgb_reg.fit(X_train, y_train)
xgb_pred = xgb_reg.predict(X_test)

reg_results = []
for name, pred in [("Persistence baseline (no change)", baseline_pred),
                    ("Random Forest", rf_pred), ("XGBoost", xgb_pred)]:
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    reg_results.append({"model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.4f}")
reg_results_df = pd.DataFrame(reg_results)
reg_results_df.to_csv("regression_model_results.csv", index=False)

# ==================================================================
# 4. Classification models: Random Forest, XGBoost, majority-class baseline
# ==================================================================
maj_pred = np.zeros(len(y_test_cls), dtype=int)  # majority class is always "no spike"

rf_clf = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=10,
                                 class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
rf_clf.fit(X_train, y_train_cls)
rf_clf_pred = rf_clf.predict(X_test)
rf_clf_proba = rf_clf.predict_proba(X_test)[:, 1]

n_pos = y_train_cls.sum()
n_neg = len(y_train_cls) - n_pos
xgb_clf = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=n_neg / n_pos, random_state=RANDOM_STATE,
                             eval_metric="logloss")
xgb_clf.fit(X_train, y_train_cls)
xgb_clf_pred = xgb_clf.predict(X_test)
xgb_clf_proba = xgb_clf.predict_proba(X_test)[:, 1]

clf_results = []
for name, pred, proba in [("Majority-class baseline (never spike)", maj_pred, np.zeros(len(y_test_cls))),
                           ("Random Forest", rf_clf_pred, rf_clf_proba),
                           ("XGBoost", xgb_clf_pred, xgb_clf_proba)]:
    acc = accuracy_score(y_test_cls, pred)
    prec = precision_score(y_test_cls, pred, zero_division=0)
    rec = recall_score(y_test_cls, pred, zero_division=0)
    f1 = f1_score(y_test_cls, pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test_cls, proba) if proba.sum() > 0 else np.nan
    except ValueError:
        auc = np.nan
    clf_results.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec,
                         "f1": f1, "roc_auc": auc})
    print(f"{name}: acc={acc:.3f}, precision={prec:.3f}, recall={rec:.3f}, f1={f1:.3f}, AUC={auc:.3f}")
clf_results_df = pd.DataFrame(clf_results)
clf_results_df.to_csv("classification_model_results.csv", index=False)

cm_rf = confusion_matrix(y_test_cls, rf_clf_pred)
cm_xgb = confusion_matrix(y_test_cls, xgb_clf_pred)
print("\nRF confusion matrix (rows=actual, cols=predicted, [no-spike, spike]):")
print(cm_rf)
print("XGB confusion matrix:")
print(cm_xgb)
pd.DataFrame(cm_rf, index=["actual_no_spike", "actual_spike"],
             columns=["pred_no_spike", "pred_spike"]).to_csv("confusion_matrix_rf.csv")
pd.DataFrame(cm_xgb, index=["actual_no_spike", "actual_spike"],
             columns=["pred_no_spike", "pred_spike"]).to_csv("confusion_matrix_xgb.csv")

# ==================================================================
# 5. SHAP: global (summary) + local (2 example districts), on XGBoost models
# ==================================================================
explainer_reg = shap.TreeExplainer(xgb_reg)
shap_values_reg = explainer_reg(X_test)

explainer_clf = shap.TreeExplainer(xgb_clf)
shap_values_clf = explainer_clf(X_test)

# global importance (regression)
mean_abs_shap = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap_reg": np.abs(shap_values_reg.values).mean(axis=0),
    "mean_abs_shap_clf": np.abs(shap_values_clf.values).mean(axis=0),
}).sort_values("mean_abs_shap_reg", ascending=False)
mean_abs_shap.to_csv("shap_global_importance.csv", index=False)
print("\nSHAP global importance (regression model), sorted:")
print(mean_abs_shap)

fig = plt.figure(figsize=(8, 6))
shap.summary_plot(shap_values_reg.values, X_test, feature_names=FEATURES, show=False, plot_size=None)
plt.title("SHAP Summary: Next-Year Turnover Regression (XGBoost)", fontsize=12, fontname="Liberation Serif")
plt.tight_layout()
plt.savefig("step9_shap_summary_regression.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Wrote step9_shap_summary_regression.png")

fig = plt.figure(figsize=(8, 6))
shap.summary_plot(shap_values_clf.values, X_test, feature_names=FEATURES, show=False, plot_size=None)
plt.title("SHAP Summary: Turnover-Spike Classifier (XGBoost)", fontsize=12, fontname="Liberation Serif")
plt.tight_layout()
plt.savefig("step9_shap_summary_classification.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Wrote step9_shap_summary_classification.png")

# local explanations: pick the test-set district-year with the largest positive
# prediction error avoided (a correctly-flagged spike) and one clear non-spike,
# for two concrete, contrasting local examples
test_reset = test.reset_index(drop=True)
spike_idx_candidates = np.where((y_test_cls.reset_index(drop=True) == 1) & (xgb_clf_proba > 0.5))[0]
nonspike_idx_candidates = np.where((y_test_cls.reset_index(drop=True) == 0) & (xgb_clf_proba < 0.2))[0]
local_idx = []
if len(spike_idx_candidates) > 0:
    local_idx.append(("correctly_flagged_spike", int(spike_idx_candidates[0])))
if len(nonspike_idx_candidates) > 0:
    local_idx.append(("correctly_flagged_nonspike", int(nonspike_idx_candidates[0])))

for label, idx in local_idx:
    fig = plt.figure(figsize=(8, 4.5))
    shap.plots.waterfall(shap_values_clf[idx], show=False, max_display=10)
    plt.title(f"SHAP Local Explanation ({label.replace('_', ' ')}), Spike Classifier",
              fontsize=11, fontname="Liberation Serif")
    plt.tight_layout()
    plt.savefig(f"step9_shap_local_{label}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote step9_shap_local_{label}.png "
          f"(DISTRICT={test_reset.loc[idx, 'DISTRICT']}, cur_year={test_reset.loc[idx, 'cur_year']}, "
          f"actual_spike={y_test_cls.reset_index(drop=True)[idx]}, "
          f"predicted_proba={xgb_clf_proba[idx]:.3f})")

# ==================================================================
# 6. PDP / ICE for top features (threshold detection)
# ==================================================================
top_features = mean_abs_shap["feature"].head(4).tolist()
print(f"\nTop 4 features for PDP/ICE: {top_features}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
PartialDependenceDisplay.from_estimator(
    xgb_reg, X_train, top_features, kind="both", ax=axes.ravel()[:len(top_features)],
    subsample=200, random_state=RANDOM_STATE, ice_lines_kw={"color": GRAY, "alpha": 0.15},
    pd_line_kw={"color": RED, "linewidth": 2.5},
)
for ax in axes.ravel():
    style_axes(ax)
fig.suptitle("PDP + ICE: Next-Year Turnover Regression (XGBoost), Top 4 Features", fontsize=13, fontname="Liberation Serif")
fig.tight_layout()
fig.savefig("step9_pdp_ice_regression.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Wrote step9_pdp_ice_regression.png")

# ==================================================================
# 7. District-year-level test predictions, for delivery
# ==================================================================
predictions_out = test[["DISTRICT", "cur_year", "tgt_year", "cur_turnover", "tgt_turnover"]].copy()
predictions_out["yoy_delta_actual"] = test_delta.values
predictions_out["pred_next_turnover_rf"] = rf_pred
predictions_out["pred_next_turnover_xgb"] = xgb_pred
predictions_out["actual_spike"] = y_test_cls.values
predictions_out["pred_spike_proba_rf"] = rf_clf_proba
predictions_out["pred_spike_proba_xgb"] = xgb_clf_proba
predictions_out["pred_spike_rf"] = rf_clf_pred
predictions_out["pred_spike_xgb"] = xgb_clf_pred
predictions_out.to_csv("test_predictions.csv", index=False)
print(f"Wrote test_predictions.csv ({predictions_out.shape[0]} rows)")

print("\nDone.")
