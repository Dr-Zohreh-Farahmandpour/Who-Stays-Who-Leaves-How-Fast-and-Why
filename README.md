# Who Stays, Who Leaves, How Fast, and Why

Replication materials for a district-level study of teacher turnover in Texas. The data are Texas Education Agency TAPR files for school years 2013–14 through 2023–24, covering 1,261 districts and 13,267 district-years.

## Contents

| Path | What it is |
|---|---|
| `Who_Stays_Who_Leaves_Analysis_RQ1_to_RQ6.ipynb` | The main notebook. It contains the code for all six research questions in the Methodology's Table 1, in order from RQ1 to RQ6. |
| `data/` | Input datasets (see below). |
| `outputs/` | Tables and figures that the notebook writes. |
| `scripts/methodology_verification_checks.py` | EDA follow-ups, missing-data and outlier checks, and the validity and sensitivity analyses. |
| `scripts/build_exits_vs_moves_FTE_weighted.py` | Rebuilds the statewide exit-versus-move file from the panel. |
| `scripts/build_ml_forecasting_step9.py` | The original stand-alone RQ6 forecasting script. |
| `requirements.txt` | The Python packages the code needs. |

## Data

| File | Source | Used in |
|---|---|---|
| `tapr_teacher_turnover_panel_2014_2024_CLEANED.csv` | TEA TAPR District Staff and Profile files, 2014–2024, cleaned and feature-engineered (13,267 × 170) | all |
| `saipe_2022_texas_districts.csv` | U.S. Census SAIPE 2022 school-district poverty estimates (1,018 districts) | RQ1, RQ3, RQ6 |
| `nces_locale_lookup_2022.csv` | NCES locale codes from the TAPR 2022 report | RQ1, RQ3, RQ6 |
| `askted_region_lookup.csv` | TEA AskTED district type and ESC region | RQ1, RQ3, RQ6 |
| `exposure_features.csv` | Pandemic exposure: Fall 2019 to Fall 2020 enrollment loss and remote-instruction share, standardized | RQ5, RQ6 |
| `exits_vs_moves_bound.csv` | District turnover with TEA's statewide teacher exit rate (from TEA's attrition report) | input to the file below |
| `exits_vs_moves_FTE_weighted.csv` | Statewide teacher-FTE-weighted turnover, exit rate and non-exit share by year, built by `scripts/build_exits_vs_moves_FTE_weighted.py` | RQ3 |

`YEAR = Y` refers to the school year that ends in spring Y. No 2024–25 outcome is available. Every analysis excludes the final year of each district that closed (`is_closure_final_year`).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Who_Stays_Who_Leaves_Analysis_RQ1_to_RQ6.ipynb
```

Run all cells from top to bottom; the full run takes about two minutes. A cell that needs a lookup file which is missing prints a message and skips, so the rest of the notebook still runs. Every model uses random seed 42. The value expected from the Methodology tables is written as a comment next to each result.
