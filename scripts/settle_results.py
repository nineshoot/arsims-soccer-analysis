#!/usr/bin/env python3
"""
Back-fills actual results into predictions_log.csv so the calibration
curve has something to score against.

Matches logged predictions to played games by (date, home, away) and
writes goals_home / goals_away / result. Run it a few days after each
match round (or let CI run it every time — settled rows just stay set).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, data, logger, stats, viz  # noqa: E402


def main() -> None:
    cfg = config.load()
    log_path = Path(cfg["log_path"])
    if not log_path.exists():
        print("no log yet, nothing to settle.")
        return

    log = pd.read_csv(log_path)
    if log["result"].notna().all():
        print("all predictions already settled.")
    else:
        # a pairing identifies the match within one season, so settle against
        # the current season only - and only rows dated inside it
        season = cfg["train_seasons"][-1]
        bounds = (pd.Timestamp(f"20{season[:2]}-07-01"), pd.Timestamp(f"20{season[2:]}-06-30"))
        before = int(log["result"].notna().sum())
        for lg in cfg["leagues"]:
            try:
                played = data.results(lg["code"], [season])
            except Exception as e:
                print(f"  [warn] {lg['name']}: {e}")
                continue
            try:
                names = data.name_map(lg["code"], season)
            except Exception as e:
                # rows in openfootball spelling wait for a run that can translate them
                print(f"  [warn] {lg['name']} name map: {e}")
                names = {}
            played = played.replace({"team_home": names, "team_away": names})
            log = logger.settle(log, played, lg["name"], bounds, names)
        log[logger.COLUMNS].to_csv(log_path, index=False)
        now = int(log["result"].notna().sum())
        print(f"settled. {now} rows now have results (+{now - before}).")

    # win count / win rate — the on-screen number, separate from calibration
    acc = stats.compute_accuracy(str(log_path))
    if acc:
        print(f"  scoreboard: {acc['wins']}/{acc['total']} correct "
              f"({acc['win_rate']*100:.1f}%)")
        out = config.dated_path(cfg, "scoreboard", "accuracy_scoreboard")
        viz.accuracy_scoreboard(acc, out)
    else:
        print("  [skip] scoreboard: no settled results yet")


if __name__ == "__main__":
    main()
