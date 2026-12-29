"""
Rebuild exits_vs_moves_FTE_weighted.csv: the statewide exit-versus-move (non-exit) decomposition.

For each year:
  fte_weighted_district_turnover_pct = teacher-FTE-weighted mean of district turnover (DPSTURNR),
                                       using all district-years in the panel and weights DPSTTOFC
                                       (same-year teacher FTEs), matching how TEA's statewide rate is
                                       teacher-weighted
  statewide_exit_pct                 = TEA statewide teacher attrition rate (leaving Texas public-school
                                       teaching), taken from exits_vs_moves_bound.csv, which carries it
                                       from TEA's Attrition_New_Hires_2020_T0_2025.xlsx
  estimated_nonexit_share            = 1 - statewide_exit_pct / fte_weighted_district_turnover_pct

The non-exit share is the part of district turnover that is not exit from the profession: moves between
districts plus moves out of the classroom within education. It is statewide only and is comparable for
co-movement over time, not exact levels, because TEA's attrition population (PEIMS classroom teachers)
differs slightly from TAPR's teacher-FTE base.

Run from the repository root:  python scripts/build_exits_vs_moves_FTE_weighted.py
"""
import numpy as np
import pandas as pd

panel = pd.read_csv("data/tapr_teacher_turnover_panel_2014_2024_CLEANED.csv", low_memory=False)
bound = pd.read_csv("data/exits_vs_moves_bound.csv")

exit_rate = bound.groupby("file_year")["statewide_exit_pct"].first()   # one statewide value per year

d = panel.dropna(subset=["DPSTURNR", "DPSTTOFC"])
d = d[d["DPSTTOFC"] > 0]
d = d[d["YEAR"].isin(exit_rate.index)]

out = (d.groupby("YEAR")
         .apply(lambda g: pd.Series({
             "n_districts": g["DISTRICT"].nunique(),
             "total_teacher_fte": g["DPSTTOFC"].sum(),
             "fte_weighted_district_turnover_pct": np.average(g["DPSTURNR"], weights=g["DPSTTOFC"]),
         }))
         .reset_index().rename(columns={"YEAR": "year"}))
out["n_districts"] = out["n_districts"].astype(int)
out["statewide_exit_pct"] = out["year"].map(exit_rate)
out["estimated_nonexit_share"] = 1 - out["statewide_exit_pct"] / out["fte_weighted_district_turnover_pct"]

out = out.round({"total_teacher_fte": 1, "fte_weighted_district_turnover_pct": 2,
                 "statewide_exit_pct": 2, "estimated_nonexit_share": 4})
out.to_csv("data/exits_vs_moves_FTE_weighted.csv", index=False)
print(out.to_string(index=False))
