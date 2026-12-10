# cfb-recruiting-eda
 
How much do recruiting, returning production, and the transfer portal
explain FBS football teams' regular-season win percentage (2014–2025)?
 
**Authors:** Eshaan Kumar & Monte Horwitz
**Course:** CSE 163 Final Project, Autumn 2026
 
## Research questions
 
| | Question | Main model (OLS, team-clustered standard errors) |
|---|---|---|
| RQ1 | How much of win percentage does four-year recruiting rating explain, and does it improve out-of-sample prediction (train 2014–2022, test 2023–2025)? | `win_pct ~ prior_win_pct + talent_4yr` |
| RQ2 | Do teams that return more production improve more year over year? | `delta_win ~ ret_ppa + prior_win_pct + talent_4yr` |
| RQ3 | In 2021–2025, do teams that gain more rated transfer talent than they lose improve more? | `delta_win ~ net_portal_talent + ret_ppa + talent_4yr + prior_win_pct` |
 
## Requirements
 
- Python 3.10 or newer (developed and tested on 3.13 and 3.14).
- Libraries in `requirements.txt`:
 
```bash
pip install -r requirements.txt
```
 
## Data
 
The downloaded data are **already included** in `data/` (CSV files, plus the
raw JSON cache in `data/raw/`). You do not need an API key to reproduce the
results. The data come from the
[College Football Data API](https://collegefootballdata.com):
 
| File | Endpoint | Seasons |
|---|---|---|
| `data/games.csv` | `/games` (regular season) | 2013–2025 |
| `data/recruiting.csv` | `/recruiting/teams` | 2011–2025 |
| `data/returning.csv` | `/player/returning` | 2014–2025 |
| `data/portal.csv` | `/player/portal` | 2021–2025 |
| `data/fbs_teams.csv` | `/teams/fbs` | 2013–2025 |
 
To re-download instead (optional), get a free key at
<https://collegefootballdata.com/key> and run:
 
```bash
export CFBD_API_KEY="your-key"     # Windows PowerShell: $env:CFBD_API_KEY="your-key"
python collect_data.py             # reuses cached files in data/raw/
```
 
## Files
 
| File | Purpose |
|---|---|
| `collect_data.py` | Downloads each endpoint season by season, caches raw JSON in `data/raw/`, and writes the flattened CSVs to `data/`. Optional. |
| `data_prep.py` | Cleaning and feature building: team-name normalization, win percentage (8-game minimum), previous-season win percentage, four-year recruiting talent, returning production, net portal talent, and the merged team-season table. |
| `eda.py` | Exploratory data analysis. Builds the merged table, writes dataset summaries and EDA figures, and checks the regression assumptions (`output/validity.txt`). |
| `analysis.py` | **Final analysis** that answers RQ1–RQ3: variance explained, out-of-sample prediction, top-quartile portal comparison, robustness checks, before/after-portal comparison, and over/under-performing programs. Writes every number in the report to `output/results/analysis_results.txt`. |
| `test_eda.py` | Tests for `data_prep.py` and the `eda.py` helpers. |
| `test_analysis.py` | Tests for `analysis.py`, on small hand-built and simulated tables. |
| `requirements.txt` | Python dependencies. |
 
## Reproducing the results
 
Run these from the repository root, in this order:
 
```bash
python eda.py          # EDA tables and figures -> output/
python analysis.py     # final analysis         -> output/results/, output/figures/final_*.png
```
 
Both scripts read `data/` by default and accept `--data-dir`; both accept
`--out-dir` (default `output/`). Each takes under a minute.
 
### Where each result appears
 
- `output/merged_team_seasons.csv`: the cleaned team-season table (1,643 rows).
- `output/tables/*_summary.txt`: dataset sizes, missing data, and summary
  statistics (EDA section).
- `output/figures/`: EDA figures (histograms, box plots, scatterplots) and,
  with the `final_` prefix, the final-analysis figures: effect sizes,
  robustness, out-of-sample error, before/after portal, top-quartile
  comparison, and over/under-performing programs.
- `output/validity.txt`: assumption checks for the three models.
- `output/results/analysis_results.txt`: main coefficients, out-of-sample
  errors, top-quartile test, robustness table, and program rankings.
- `output/results/robustness_table.csv` and `program_residuals.csv`: the
  same tables in CSV form.
 
## Tests and code quality
 
```bash
pytest                 # runs test_eda.py and test_analysis.py
flake8 .
```
 
You can also run each test file directly: `python test_eda.py` and
`python test_analysis.py`.
 
## Notes
 
- `analysis.py` imports `eda.py` and `data_prep.py`, so run it from the
  repository root (or with that folder on the Python path).
- Random choices (the team bootstrap in RQ1) use a fixed seed, so reruns
  give identical numbers.
- The data in this repository are a snapshot downloaded in fall 2026;
  re-downloading later may change counts slightly if CFBD updates its data.
