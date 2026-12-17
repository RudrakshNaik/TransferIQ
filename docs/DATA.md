# Data and reproducibility

The repository contains code only. Source data, trained models and player-level result files are excluded (see `.gitignore`) because they are large and derive from third-party data with its own terms.

## Expected local layout

```
data/raw/                  Transfermarkt-style tables (players, player\_valuations, appearances, transfers, ...)
data/processed/            Cleaned and enriched tables built by src/ (market values, contract status, transfer-fee candidates, mappings)
data/supplementary/opta/   Opta match and player statistics (Parquet)
data/supplementary/understat/   Archived Understat data
models/                    Trained .joblib models
results/                   Evaluation outputs; results/market\_value\_v2/frozen\_candidate holds the frozen predictions the API verifies at start-up
```

## Scripts in src/ (by project phase)

|Script|Purpose|
|-|-|
|`exploratory\_data\_analysis.py`|Explore training-period valuations without opening the test set|
|`data\_preprocessing.py`|Build the first historical Premier League market-value dataset|
|`inspect\_opta\_data.py`, `audit\_opta\_quality.py`|Phase 5: inspect and audit Opta data|
|`player\_identity\_matching.py`|Phase 6: conservative entity resolution|
|`advanced\_data\_preprocessing.py`|Phase 7: enrich valuations with Opta statistics|
|`market\_value\_model.py`|Phase 8: chronological model comparison|
|`evaluate\_market\_value.py`|Phase 9: evaluate frozen validation-selected models|
|`transfer\_fee\_preprocessing.py`, `transfer\_fee\_model.py`, `evaluate\_transfer\_fee.py`|Phase 10: reported-fee audit, model and frozen test evaluation|
|`contract\_analyzer.py`|Phase 11: contract snapshot audit and status rules|
|`explain\_market\_value.py`|Phase 12: SHAP for the frozen V1 models|
|`inspect\_understat\_data.py`, `understat\_alignment.py`|Understat cleaning and alignment (V2D/E)|
|`market\_value\_v2.py`, `\_v2b`, `\_v2c`, `\_v2de`, `\_v2f`, `\_v2g`, `\_v2h`|V2A to V2H feature experiments and search|
|`inspect\_achievement\_data.py`|Club competition and achievement audit (V2F)|
|`finalize\_market\_value\_v2.py`|Freeze V2 candidates|
|`explain\_market\_value\_v2.py`|Retrospective V2C explanations and dashboard policy|

The scripts run in phase order. Confirm the exact order and arguments against your own notes before documenting a full rebuild.

## Database

`database/` holds the MySQL schemas and population scripts. The populate scripts connect as `transferiq\_loader`; the API connects as the read-only user `transferiq\_reader`. Both use `127.0.0.1:3306`, the database `transferiq`, and ask for the password when they start.

