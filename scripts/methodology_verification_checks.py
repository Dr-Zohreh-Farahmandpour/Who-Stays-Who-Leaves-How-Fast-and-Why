"""
Methodology verification and sensitivity checks
Who Stays, Who Leaves -- Texas district teacher turnover panel, 2014-2024

Reproduces every new number reported in the Methodology sections on
Exploratory Data Analysis (poverty x size follow-up), Missing Data,
Outlier Screening, and Validity Checks / Sensitivity Analyses.

Inputs (set the paths below):
  PANEL = tapr_teacher_turnover_panel_2014_2024_CLEANED.csv  (13,267 x 170)
  SAIPE = saipe_2022_texas_districts.csv                      (1,018 rows)

Run:  python methodology_verification_checks.py
Requires: pandas, numpy, scipy, statsmodels, linearmodels
Original run: Python 3.13, pandas 3.0, numpy 2.5, statsmodels 0.15, linearmodels 7.1
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from linearmodels.panel import PanelOLS

PANEL = "tapr_teacher_turnover_panel_2014_2024_CLEANED.csv"
SAIPE = "saipe_2022_texas_districts.csv"

p = pd.read_csv(PANEL, low_memory=False)
c = p[~p["is_closure_final_year"]].copy()          # closing districts' final years excluded
print(f"Panel {p.shape}; after closure exclusion: {c.DISTRICT.nunique()} districts")

# =====================================================================
# 1. EDA: statewide means and the poverty x size follow-up test
# =====================================================================
print("\n[1] Statewide unweighted mean turnover by year")
print(c.groupby("YEAR").DPSTURNR.mean().round(2).to_dict())

s = pd.read_csv(SAIPE)
s["pov"] = 100 * s.school_age_in_poverty / s.school_age_population_5_17
d = (c.groupby("DISTRICT").DPSTTOFC.mean().rename("size").to_frame()
       .join(s.set_index("DISTRICT")["pov"]).dropna())
d["st"] = pd.qcut(d["size"], 3, labels=["Small", "Medium", "Large"])
d["pq"] = pd.qcut(d.pov, 4, labels=["Q1", "Q2", "Q3", "Q4"])
d["pov_z"] = (d.pov - d.pov.mean()) / d.pov.std()
ls = np.log(d["size"]); d["ls_z"] = (ls - ls.mean()) / ls.std()
d["county"] = d.index.astype(int) // 1000
print("Size tertile cuts:", d["size"].quantile([1/3, 2/3]).round(1).tolist(),
      "| poverty quartile cuts:", d.pov.quantile([.25, .5, .75]).round(2).tolist())
print(pd.crosstab(d.pq, d.st))

m = c.merge(d.reset_index()[["DISTRICT", "st", "pq", "pov_z", "ls_z", "county"]],
            on="DISTRICT").dropna(subset=["DPSTURNR"])
m["pq"] = m.pq.astype(str); m["st"] = m.st.astype(str)
BORDER = {24, 31, 108, 124, 131, 214, 240, 245, 253, 71, 115}  # RGV, Laredo, El Paso-area counties


def cluster_ols(formula, data, weights=None):
    if weights is None:
        mod = smf.ols(formula, data=data)
    else:
        mod = smf.wls(formula, data=data, weights=weights)
    return mod.fit(cov_type="cluster", cov_kwds={"groups": data["DISTRICT"]})


def categorical_test(data, label):
    r = cluster_ols("DPSTURNR ~ C(pq, Treatment('Q1'))*C(st, Treatment('Small')) + C(YEAR)", data)
    names = [n for n in r.params.index if ":" in n]
    R = np.zeros((len(names), len(r.params)))
    for i, n in enumerate(names):
        R[i, list(r.params.index).index(n)] = 1
    w = r.wald_test(R, scalar=True, use_f=True)
    print(f"  {label}: categorical interaction F({int(w.df_num)},{int(w.df_denom)}) = "
          f"{float(w.statistic):.2f}, p = {float(w.pvalue):.4g}; n = {int(r.nobs)}")


def continuous_test(data, label, weights=None):
    r = cluster_ols("DPSTURNR ~ pov_z*ls_z + C(YEAR)", data, weights)
    out = {t: (round(r.params[t], 3), round(r.bse[t], 3), round(r.pvalues[t], 4))
           for t in ["pov_z", "ls_z", "pov_z:ls_z"]}
    print(f"  {label}: {out}")
    return r


print("\n[1b] Poverty x size tests")
for label, data in [("All years", m), ("2014-2019", m[m.YEAR <= 2019]),
                    ("Excluding border counties", m[~m.county.isin(BORDER)])]:
    categorical_test(data, label)
    r = continuous_test(data, label)
    if label == "All years":
        V = r.cov_params()
        for lv in (-1, 0, 1):
            b = r.params["pov_z"] + lv * r.params["pov_z:ls_z"]
            se = np.sqrt(V.loc["pov_z", "pov_z"] + lv**2 * V.loc["pov_z:ls_z", "pov_z:ls_z"]
                         + 2 * lv * V.loc["pov_z", "pov_z:ls_z"])
            print(f"    poverty slope at log size {lv:+d} SD: {b:.3f} (SE {se:.3f}, p = {2*norm.sf(abs(b/se)):.4g})")
continuous_test(m, "Weighted by teacher FTEs", weights=m.DPSTTOFC)
print("Group means (all years):")
print(m.groupby(["pq", "st"]).DPSTURNR.mean().round(2).unstack())
print("Group means excluding border counties:")
print(m[~m.county.isin(BORDER)].groupby(["pq", "st"]).DPSTURNR.mean().round(2).unstack())

# =====================================================================
# 2. Missing data
# =====================================================================
print("\n[2] Missing data")
print("Missing DPSTURNR:", int(p.DPSTURNR.isna().sum()),
      "| by year:", p[p.DPSTURNR.isna()].YEAR.value_counts().sort_index().to_dict())
first = p.groupby("DISTRICT").YEAR.transform("min") == p.YEAR
print("First-observed rows:", int(first.sum()),
      "| missing outcome in first year:", int((p.DPSTURNR.isna() & first).sum()),
      "| median FTE of missing-outcome rows:", p.loc[p.DPSTURNR.isna(), "DPSTTOFC"].median())
cov = p.drop(columns=["YEAR"]).notna().groupby(p["YEAR"]).any()
partial = [col for col in cov.columns if (~cov[col]).any() and cov[col].any()]
print("Variables unobserved in >= 1 year:", len(partial))
for col in ["beginning_teacher_share", "z_turnover_inv", "z_veteran_share", "z_beginning_share_inv",
            "stability_composite", "program_bilingual_share", "program_r_share",
            "program_p_share_computed", "program_x_share_computed", "z_tenure"]:
    imp = p[col].fillna(p.groupby("YEAR")[col].transform("median"))
    print(f"  {col}: before {p[col].isna().sum()}, after within-year median {imp.isna().sum()}")

# =====================================================================
# 3. Outlier screening (IQR rule)
# =====================================================================
print("\n[3] IQR outlier screen")
INDEX = ["DISTRICT", "YEAR", "event_time", "pre_period", "post_period", "pandemic_acute",
         "pandemic_effects", "hb3_first_year", "post_hb3", "n_components_available",
         "DPSTURNR_PERIOD_START_YEAR", "DPSTURNR_PERIOD_END_YEAR"]
rows = []
for col in [k for k in p.select_dtypes("number").columns if k not in INDEX]:
    x = p[col].dropna()
    q1, q3 = x.quantile(.25), x.quantile(.75); iqr = q3 - q1
    lo, hi = (x < q1 - 1.5 * iqr).sum(), (x > q3 + 1.5 * iqr).sum()
    rows.append(dict(var=col, n=len(x), iqr=iqr, lo=lo, hi=hi, pct=100 * (lo + hi) / len(x)))
scr = pd.DataFrame(rows)
print(f"Screened {len(scr)}; zero flagged {(scr.pct == 0).sum()}; >10% {(scr.pct > 10).sum()}; "
      f"zero IQR {(scr.iqr == 0).sum()}")
x = p.DPSTURNR; q1, q3 = x.quantile([.25, .75]); fence = q3 + 1.5 * (q3 - q1)
f = p[x > fence]
print(f"DPSTURNR: Q1 {q1}, Q3 {q3}, fence {fence:.1f}; flagged {len(f)} in {f.DISTRICT.nunique()} districts; "
      f"closure rows {int(f.is_closure_final_year.sum())}; median FTE flagged {f.DPSTTOFC.median()}")

# =====================================================================
# 4. Event study (Step 5) replication and sensitivity analyses
# =====================================================================
def event_study(df, y="DPSTURNR", w=None, label=""):
    dd = df.dropna(subset=[y]).copy()
    cols = []
    for k in range(-6, 5):
        if k == -1:
            continue
        dd[f"ev{k+6}"] = (dd.event_time == k).astype(float); cols.append(f"ev{k+6}")
    dd = dd.set_index(["DISTRICT", "YEAR"])
    r = PanelOLS(dd[y], dd[cols], entity_effects=True,
                 weights=(dd[w] if w else None)).fit(cov_type="clustered", cluster_entity=True)
    R = np.zeros((5, len(cols)))
    for i, k in enumerate(range(-6, -1)):
        R[i, cols.index(f"ev{k+6}")] = 1
    wt = r.wald_test(R, np.zeros(5))
    print(f"\n  {label}: n={r.nobs}, districts={dd.index.get_level_values(0).nunique()}, "
          f"pre-period chi2(5)={wt.stat:.2f}, p={wt.pval:.3f}")
    for k in range(-6, 5):
        if k != -1:
            nm = f"ev{k+6}"
            print(f"    {2020+k}: {r.params[nm]:.3f} ({r.std_errors[nm]:.3f}) p={r.pvalues[nm]:.3f}")


print("\n[4] Event study")
MERGED = [84904, 225905, 139908, 148903, 174910, 117907, 167903]
SUCCESSORS = [84906, 225902, 139905, 106901, 174906, 117901, 167901]
nyr = c.dropna(subset=["DPSTURNR"]).groupby("DISTRICT").YEAR.nunique()
event_study(c, label="Primary (replication)")
event_study(c[~c.DISTRICT.isin(MERGED + SUCCESSORS)], label="Excluding consolidations")
event_study(c, y="DPSTURNR_winsorized", label="Winsorized outcome")
event_study(c, y="DPSTURNR_logit", label="Logit outcome")
event_study(c[c.DISTRICT.isin(nyr[nyr == 11].index)], label="Balanced panel")
event_study(c[c.DPSTTOFC > 0], w="DPSTTOFC", label="Weighted by teacher FTEs")

# =====================================================================
# 5. Era model (Step 8) replication and sensitivity
# =====================================================================
def era(df, y="DPSTURNR", w=None, label=""):
    dd = df.dropna(subset=[y]).copy()
    dd["Acute"] = dd.YEAR.isin([2020, 2021]).astype(float)
    dd["Peak"] = (dd.YEAR == 2022).astype(float)
    dd["Recovery"] = dd.YEAR.isin([2023, 2024]).astype(float)
    dd = dd.set_index(["DISTRICT", "YEAR"])
    r = PanelOLS(dd[y], dd[["Acute", "Peak", "Recovery"]], entity_effects=True,
                 weights=(dd[w] if w else None)).fit(cov_type="clustered", cluster_entity=True)
    w1 = r.wald_test(np.array([[0, 0, 1.]]), np.zeros(1))
    w2 = r.wald_test(np.array([[0, -1, 1.]]), np.zeros(1))
    faded = 100 * (r.params.Peak - r.params.Recovery) / r.params.Peak
    print(f"  {label}: {r.params.round(3).to_dict()}; Recovery=0 chi2={w1.stat:.2f}; "
          f"Recovery=Peak chi2={w2.stat:.2f}; faded {faded:.1f}%")


print("\n[5] Era model")
era(c, label="Primary (replication)")
era(c, y="DPSTURNR_logit", label="Logit outcome")
era(c[c.DPSTTOFC > 0], w="DPSTTOFC", label="Weighted by teacher FTEs")
b = c[c.YEAR <= 2019].groupby("DISTRICT").DPSTURNR.mean()
a = c[c.YEAR >= 2023].groupby("DISTRICT").DPSTURNR.mean()
dlt = (a - b).dropna()
print(f"  District persistence: {len(dlt)} districts, {100*(dlt > 0).mean():.1f}% above own baseline")

# =====================================================================
# 6. Within-district drivers (Step 4) replication and salary sensitivity
# =====================================================================
c["log_fte"] = np.log(c.DPSTTOFC.where(c.DPSTTOFC > 0))
c["log_salary"] = np.log(c.DPSTTOSA.where(c.DPSTTOSA > 0))
c = c.sort_values(["DISTRICT", "YEAR"])
consecutive = c.groupby("DISTRICT").YEAR.diff() == 1
X = ["beginning_teacher_share", "DPSTKIDR", "log_fte", "DPSTEXPA", "DPSTTENA"]
for v in X + ["log_salary", "DPSTURNR"]:
    c[v + "_L1"] = c.groupby("DISTRICT")[v].shift(1).where(consecutive)


def two_way_fe(df, cols, label):
    dd = df.dropna(subset=["DPSTURNR"] + cols).set_index(["DISTRICT", "YEAR"])
    r = PanelOLS(dd.DPSTURNR, dd[cols], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)
    print(f"\n  {label}: n={r.nobs}, districts={dd.index.get_level_values(0).nunique()}")
    for k in cols:
        print(f"    {k}: {r.params[k]:.3f} ({r.std_errors[k]:.3f}) p={r.pvalues[k]:.3f}")


print("\n[6] Within-district models")
L1 = [v + "_L1" for v in X]
two_way_fe(c, X, "Contemporaneous (replication)")
two_way_fe(c, L1, "Lagged (replication)")
two_way_fe(c, L1 + ["log_salary_L1"], "Lagged + salary")
two_way_fe(c, L1 + ["log_salary_L1", "DPSTURNR_L1"], "Lagged + salary + prior turnover")
two_way_fe(c[c.YEAR <= 2019], L1 + ["log_salary_L1"], "Lagged + salary, 2015-2019")

# =====================================================================
# 7. Region 19 (El Paso-area counties) 2015 spike
# =====================================================================
print("\n[7] El Paso-area districts (county codes 071, 115)")
r19 = c[(c.DISTRICT // 1000).isin([71, 115])].dropna(subset=["DPSTURNR"])
print("  Unweighted:", r19.groupby("YEAR").DPSTURNR.mean().round(1).to_dict())
print("  FTE-weighted:", r19.dropna(subset=["DPSTTOFC"]).groupby("YEAR")
      .apply(lambda g: np.average(g.DPSTURNR, weights=g.DPSTTOFC)).round(1).to_dict())
print("\nDone.")
