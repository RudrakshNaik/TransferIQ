"""Build a first historical Premier League market-value training dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
START = pd.Timestamp("2017-07-01")
END = pd.Timestamp("2026-07-01")
STATS = ["minutes_played", "goals", "assists", "yellow_cards", "red_cards"]


def build(raw=RAW, out=OUT):
    raw, out = Path(raw), Path(out)
    players = pd.read_csv(raw / "players.csv", usecols=[
        "player_id", "name", "date_of_birth", "position", "height_in_cm", "foot"])
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    clubs = pd.read_csv(raw / "clubs.csv", usecols=["club_id", "name"])
    games = pd.read_csv(raw / "games.csv", usecols=[
        "competition_id", "season", "home_club_id", "away_club_id"])
    games = games[games["competition_id"] == "GB1"]
    # Season membership is used only to define the cohort, not as a model feature.
    membership = {int(s): set(g.home_club_id) | set(g.away_club_id)
                  for s, g in games.groupby("season")}
    appearances = pd.read_csv(raw / "appearances.csv", usecols=[
        "player_id", "game_id", "player_club_id", "date", "competition_id", *STATS])
    appearances = appearances[appearances["competition_id"] == "GB1"].copy()
    appearances["date"] = pd.to_datetime(appearances["date"], errors="coerce")
    appearances = appearances.dropna(subset=["date", "player_id", "player_club_id", *STATS])
    appearances = appearances.drop_duplicates(["player_id", "game_id"])
    appearances = appearances.sort_values(["player_id", "date"])
    values = pd.read_csv(raw / "player_valuations.csv", usecols=[
        "player_id", "date", "market_value_in_eur", "current_club_name"])
    values["date"] = pd.to_datetime(values["date"], errors="coerce")
    values = values[(values.date >= START) & (values.date < END)
                    & (values.market_value_in_eur > 0)].copy()
    # The valuation's club ID/league field can disagree with its historical club name.
    # Match the historical name to a known club, then confirm recent PL participation.
    aliases = clubs.groupby("name").filter(lambda g: g.club_id.nunique() == 1)
    club_map = aliases.drop_duplicates("name").set_index("name")["club_id"]
    values["historical_club_id"] = values["current_club_name"].map(club_map)
    values = values.dropna(subset=["historical_club_id"])
    values["season_start"] = values.date.dt.year - (values.date.dt.month < 7).astype(int)
    values = values[[
        int(cid) in membership.get(int(s), set())
        for cid, s in zip(values.historical_club_id, values.season_start)
    ]]
    values = values.drop_duplicates(["player_id", "date"]).sort_values(["player_id", "date"])

    groups = {pid: group for pid, group in appearances.groupby("player_id")}
    rows = []
    for pid, group in values.groupby("player_id"):
        matches = groups.get(pid)
        if matches is None:
            continue
        dates = matches.date.to_numpy(dtype="datetime64[ns]")
        match_clubs = matches.player_club_id.to_numpy()
        totals = np.vstack([np.zeros(len(STATS)),
                            matches[STATS].to_numpy(dtype=float).cumsum(axis=0)])
        for val in group.itertuples(index=False):
            # Strictly earlier matches; no match on or after the valuation date.
            day = val.date.to_datetime64()
            lo = dates.searchsorted(day - np.timedelta64(365, "D"), side="left")
            hi = dates.searchsorted(day, side="left")
            if hi == lo or match_clubs[hi - 1] != val.historical_club_id:
                continue
            stats = totals[hi] - totals[lo]
            row = {"player_id": pid, "valuation_date": val.date,
                   "club": val.current_club_name, "season_start": val.season_start,
                   "appearances_365d": hi - lo, "market_value_in_eur": val.market_value_in_eur}
            row.update({f"{key}_365d": int(n) for key, n in zip(STATS, stats)})
            minutes = row["minutes_played_365d"]
            for key in ["goals", "assists", "yellow_cards", "red_cards"]:
                row[f"{key}_per90"] = row[f"{key}_365d"] * 90 / minutes if minutes > 0 else np.nan
            rows.append(row)
    dataset = pd.DataFrame(rows).merge(players, on="player_id", how="left", validate="many_to_one")
    dataset["age"] = (dataset.valuation_date - dataset.date_of_birth).dt.days / 365.2425
    dataset = dataset.dropna(subset=["age"])
    dataset = dataset.drop(columns=["date_of_birth"]).sort_values(["valuation_date", "player_id"])
    dataset["split"] = np.select(
        [dataset.season_start <= 2022, dataset.season_start == 2023],
        ["train", "validation"], default="test")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pl_market_value.csv"
    dataset.to_csv(path, index=False)
    print("Dataset created:", path)
    print("Rows:", len(dataset))
    print("Unique players:", dataset.player_id.nunique())
    print("Date range:", dataset.valuation_date.min().date(), "to", dataset.valuation_date.max().date())
    print("Rows by split:")
    print(dataset.split.value_counts().to_string())
    print("Missing values:")
    print(dataset.isna().sum().to_string())
    return dataset


if __name__ == "__main__":
    build()
