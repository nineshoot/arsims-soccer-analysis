"""
The calibration ledger — the single most important file in the system.

Every pre-match prediction is appended here BEFORE the match is played.
Later, when results are known, you can score the model honestly:
'do the games I called 70% actually win ~70% of the time?'

Rows are keyed on (date, home, away) so re-running the pipeline before
kickoff updates in place instead of duplicating. A settled row is final:
no later prediction for the same fixture may replace it.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

KEY = ["date", "team_home", "team_away"]

COLUMNS = [
    "date", "kickoff_utc", "league", "team_home", "team_away",
    "p_home", "p_draw", "p_away", "over_2_5", "btts",
    "mkt_home", "mkt_draw", "mkt_away", "odds_source",
    "logged_at", "post_match",
    # filled in later, after the match:
    "goals_home", "goals_away", "result",
]


def post_match(df: pd.DataFrame) -> pd.Series:
    """True where a prediction was logged at or after kickoff.

    Such a row is not a forecast, and scoring it would flatter the model.
    The pipeline no longer writes them, but early runs predicted matches
    that fixtures.csv still listed after they were played; those rows stay
    in the ledger, flagged rather than deleted, and are left out of scoring.

    Judged by kickoff time. The match day alone is not enough: a Friday
    game kicking off at 19:00 UTC and predicted at 22:36 the same evening
    is post-match, and a day rule calls it a forecast. Only where the
    kickoff is unknown does this fall back to the day.
    """
    logged = pd.to_datetime(df["logged_at"], utc=True, format="ISO8601")
    kickoff = pd.to_datetime(df["kickoff_utc"], utc=True, format="ISO8601")
    by_day = logged.dt.date > pd.to_datetime(df["date"]).dt.date
    return (logged >= kickoff).where(kickoff.notna(), by_day).astype(bool)


def read(path: Path) -> pd.DataFrame | None:
    """Return the existing log, or None if there's nothing usable yet.

    A previous run can leave a 0-byte or header-only file behind (e.g. an
    interrupted write, or a stray `touch`). pandas raises EmptyDataError
    on a genuinely empty file, so we check size first rather than let
    that propagate — a missing/empty log is just "start fresh", not a bug.
    """
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def scorable(log_path: str) -> tuple[pd.DataFrame, int] | None:
    """Settled forecasts, and how many settled rows were left out as post-match.

    The one place the scoring rule lives: the scoreboard and the calibration
    curve both read the ledger through here. None until something is.
    """
    df = read(Path(log_path))
    if df is None:
        return None
    settled = df[df["result"].notna()]
    scored = settled[~settled["post_match"]]
    return None if scored.empty else (scored, len(settled) - len(scored))


def settle(log: pd.DataFrame, played: pd.DataFrame, league: str,
           season: tuple[pd.Timestamp, pd.Timestamp],
           names: dict[str, str]) -> pd.DataFrame:
    """Fill in results for one league's unsettled rows, matched on home/away pair.

    A pairing is one match per league season, so it finds the match even when
    the row was logged under the wrong date (openfootball's provisional
    schedule) or under openfootball's spelling (`names` translates it). The
    row then takes the real date and kickoff from the result, and post_match
    is judged against that real kickoff: whatever was believed when the
    prediction was made, one logged after the match started is never scored.
    """
    log = log.copy()
    for c in ("date", "kickoff_utc", "team_home", "team_away", "result"):
        log[c] = log[c].astype(object)
    day = pd.to_datetime(log["date"])
    mine = (log["league"] == league) & day.between(*season)
    # a match that already has a settled row is scored once, not twice
    done = {(names.get(h, h), names.get(a, a))
            for h, a in log.loc[mine & log["result"].notna(), ["team_home", "team_away"]].values}
    res = played.drop_duplicates(subset=["team_home", "team_away"], keep="last") \
                .set_index(["team_home", "team_away"])
    for i in log.index[mine & log["result"].isna()]:
        pair = (names.get(log.at[i, "team_home"], log.at[i, "team_home"]),
                names.get(log.at[i, "team_away"], log.at[i, "team_away"]))
        if pair in done or pair not in res.index:
            continue
        r = res.loc[pair]
        log.at[i, "team_home"], log.at[i, "team_away"] = pair
        log.at[i, "date"] = r["date"].strftime("%Y-%m-%d")
        if pd.notna(r["kickoff_utc"]):
            log.at[i, "kickoff_utc"] = r["kickoff_utc"].isoformat()
        log.at[i, "goals_home"], log.at[i, "goals_away"] = r["goals_home"], r["goals_away"]
        log.at[i, "result"] = r["result"]
        done.add(pair)
    # An unsettled row whose match already settled under a later prediction
    # is a superseded forecast - append() replaces those itself, but rows
    # spelled the openfootball way slipped past it. Drop them the same way.
    settled_at = {(names.get(h, h), names.get(a, a)): t for h, a, t in
                  log.loc[mine & log["result"].notna(), ["team_home", "team_away", "logged_at"]].values}
    superseded = [i for i in log.index[mine & log["result"].isna()]
                  if (k := (names.get(log.at[i, "team_home"], log.at[i, "team_home"]),
                            names.get(log.at[i, "team_away"], log.at[i, "team_away"]))) in settled_at
                  and pd.Timestamp(settled_at[k]) > pd.Timestamp(log.at[i, "logged_at"])]
    log = log.drop(index=superseded)
    log["post_match"] = post_match(log)
    return log


def append(rows: list[dict], log_path: str) -> None:
    new = pd.DataFrame(rows)
    new["logged_at"] = pd.Timestamp.utcnow().isoformat()

    path = Path(log_path)
    old = read(path)
    if old is not None:
        # A settled row is final. Re-predicting its fixture used to replace
        # it, which threw away the result and swapped a pre-match forecast
        # for one made after the match.
        settled = old.loc[old["result"].notna()].set_index(KEY).index
        new = new[~new.set_index(KEY).index.isin(settled)]
        # A home/away pairing is one match per season, so an unsettled row
        # for a pairing that is being predicted again is the same match,
        # perhaps rescheduled. Keyed on the date alone, the old row would
        # be orphaned under its old date and never settle.
        pair = ["team_home", "team_away"]
        stale = (old["result"].isna()
                 & old.set_index(pair).index.isin(new.set_index(pair).index))
        old = old[~stale]
        combined = pd.concat([old, new], ignore_index=True)
        # an unsettled fixture re-predicted before kickoff takes the fresher row
        combined = combined.drop_duplicates(subset=KEY, keep="last")
    else:
        combined = new
    for col in COLUMNS:
        if col not in combined.columns:
            combined[col] = pd.NA
    combined["post_match"] = post_match(combined)
    combined[COLUMNS].to_csv(path, index=False)
    print(f"  logged {len(new)} predictions -> {path}")
