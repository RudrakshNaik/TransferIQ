# TransferIQ

**Football valuation intelligence for the Premier League: a historical research prototype.**

TransferIQ estimates player market values from performance data, explains each estimate with SHAP, and offers scouting, comparison, transfer-fee and contract views on top of a retrospective archive of predictions. It is built with Python (scikit-learn, XGBoost, SHAP), a FastAPI + MySQL backend and a React + TypeScript frontend.

> \\\*\\\*Historical research only.\\\*\\\* TransferIQ does not provide live valuations, squad availability or transfer advice, and its models have not been tested on fresh, independent data. See \\\[Limitations](#limitations).

## Features

|Area|What it does|
|-|-|
|**Overview**|Archive size, model metrics and data coverage|
|**Player explorer**|Search the archive; each profile shows published value, V1 and V2 estimates, annual performance, advanced-statistics data quality, valuation history, contract audit and SHAP explanation|
|**Player comparison**|Compare up to four players in a table and a radar chart (scaled to the selected players)|
|**Scouting centre**|Filter by position, budget, snapshot age and Opta availability; rank by model gap, fee or value|
|**Shortlist**|Star players, add notes, compare shortlisted players, export and import as CSV (stored in the browser only)|
|**Transfer centre**|Conditional fee scenario for any archived player, plus the frozen fee model's historical test results|
|**Contract centre**|Browse the dated contract audit by listed expiry and status|
|**Evaluation lab**|Frozen retrospective comparison of the V1 and V2 models|

## Models

* **V1 performance model:** chronological comparison of valuation models trained on Premier League performance data.
* **V2C hybrid model:** the previous published value is used as an anchor, and a gradient-boosted model predicts the residual change over a 90-day window. Variants V2A to V2H test position-relative form, Understat xG/xA, club achievements, peer valuation changes and bounded hyperparameter search. Candidates were frozen before the held-out era was examined.
* **Transfer fee model:** a median fee-to-value ratio applied to the published valuation, evaluated on historical positive reported fees.
* **Explainability:** saved SHAP contributions in euro millions for each V2C prediction. These describe the model, not causes.

### Transfer fee model results (120 historical transfers)

|Model|MAE (€M)|RMSE (€M)|R²|
|-|-|-|-|
|Median fee-to-value ratio (selected)|8.15|12.18|0.739|
|Prior market value baseline|8.39|12.36|0.732|
|Median fee baseline|18.71|26.52|−0.235|

The selected model improves only slightly on simply using the prior market value. Valuation-model metrics are shown on the Evaluation lab page of the app.

## Architecture

```
React + TypeScript (Vite)  ──▶  FastAPI (backend/)  ──▶  MySQL (read-only user)
        frontend/                    │                        archive of valuations
                                     └──▶ local result files (SHAP, contracts, fee evaluation)
```

The API starts only if the database and the local result files pass integrity checks (row counts, file hashes, prediction reconstruction).

Main endpoints (`/api/v1`): `/overview`, `/players`, `/players/{id}`, `/players/{id}/history`, `/players/{id}/valuations`, `/players/{id}/performance`, `/players/{id}/advanced`, `/players/{id}/fee`, `/players/{id}/contract`, `/players/{id}/explanation`, `/fees/evaluation`, `/contracts`, `/explanations/global`, `/evaluation`. Interactive docs are at http://127.0.0.1:8000/docs while the server runs.

## Project layout

```
backend/     FastAPI application (services\\\_api.py is the full app)
frontend/    React + TypeScript interface
database/    MySQL schemas and population scripts
src/         Data preparation, modelling, evaluation and explainability scripts
plots/       Figures produced by the analysis scripts
results/     Aggregate evaluation outputs (player-level files are not published)
models/      Trained models (not published; regenerate with src/)
data/        Source data (not published; see docs/DATA.md)
app.py, app\\\_v2.py   Earlier Streamlit prototypes
```

## Running it locally

The data and trained models are not in this repository, so the full application cannot run from a fresh clone. This section describes the setup once you have rebuilt them (see [docs/DATA.md](docs/DATA.md)).

**Requirements:** Python 3.14, Node.js 20.19+ or 22.12+, MySQL 8.

```bash
# 1. Python environment
python -m venv venv
venv\\\\Scripts\\\\activate            # Windows (use source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt  # add requirements-research.txt to run the src/ scripts

# 2. Database: create a database named "transferiq" and two MySQL users:

\\#    "transferiq\\\_loader" (write access, used by database/populate\\\_\\\*.py) and

\\#    "transferiq\\\_reader" (read-only, used by the API). Apply database/\\\*.sql,

\\#    then run the populate scripts.

# 3. Start the API (prompts for the MySQL password; it is never stored)
python -m backend.services\\\_api

# 4. Start the interface in a second terminal
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173.

## Limitations

* Retrospective archive only. There are no live valuations, squad availability, wages or transfer-market status.
* The V2 candidates were frozen on earlier data; there is no fresh independent test set yet.
* The transfer fee estimate is a conditional scenario (a fee is assumed to be paid), not a forecast that a transfer will happen. It uses no contract or wage information.
* Contract data is a separate dated audit. Listed expiry alone does not prove free agency, and many profile snapshots are old.
* Understat expected-goals data ends before the latest snapshots, so xG/xA is withheld when coverage is too low.
* Some players appear only in the contract audit and have no archived valuation.
* Model gaps are not evidence that a player is undervalued.

## Data sources

Valuation, contract and transfer data come from Transfermarkt; event statistics come from Opta; expected-goals data comes from Understat. The raw data is not included in this repository. Aggregate evaluation results and figures derived from it are included for documentation. Check each source's terms before reusing any data.

## Author

Rudraksh Naik, Computer Science and Engineering, NIT Goa.

## Licence

Source code is released under the [MIT Licence](LICENSE). Third-party data is not covered by it.

