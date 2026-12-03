# ⚽ ArSim's Soccer Analysis

A **zero-server, zero-cost** system that predicts upcoming football matches
from **pre-match data only** (no live/in-play), logs every prediction before
kickoff, and grades itself against the market. Runs unattended on GitHub
Actions and commits fresh sheets back to the repo.

Built on [`penaltyblog`](https://github.com/martineastwood/penaltyblog)
(Dixon-Coles goal model with time decay) + free data from
[football-data.co.uk](https://www.football-data.co.uk/).

---

## Preview

Every fixture gets one sheet — model vs market, scoreline plate,
head-to-head, and the verdict. White-smoke paper, jet-black ink, one
atomic-tangerine accent per block, hairline rules — the
[`diagram-design`](https://github.com/cathrynlavery/diagram-design) editorial
system applied to a data sheet.

![Match forecast sheet](docs/sheet-match.png)

The same system carries the aggregate sheets — hit rate, calibration:

![Hit-rate scoreboard sheet](docs/sheet-scoreboard.png)

*(Rendered from `python -m src.viz` — synthetic demo data, not a live prediction.)*

## Why it's built this way

|Decision|Reason|
|-|-|
|**Dixon-Coles + time decay**, not just Poisson|Corrects Poisson's known under-count of low-scoring draws; recent form weighted heavier.|
|**Benchmark vs closing odds**|The honest test isn't "% correct" — it's whether the model tracks the market. Closing odds are the sharpest public probability.|
|**`predictions_log.csv` written *before* kickoff**|The one file that makes the whole thing trustworthy: no hindsight, real calibration. Each row records its `kickoff_utc`; only matches that haven't kicked off are predicted, and a settled row is final — no later prediction may replace it. Early runs broke both rules (fixtures.csv lists matches for a while after they're played); any row logged at or after kickoff carries `post_match = True` and is left out of every hit rate and calibration curve rather than deleted. Judged by kickoff, not date — a Friday 19:00 game predicted at 22:36 the same evening is post-match. And judged at settle time, against the *real* kickoff from the result: a row is matched to its result by home/away pairing within the season, then takes the real date and kickoff, so a prediction filed under openfootball's provisional schedule can't count if it was really made after the match started.|
|**GitHub Actions cron = the "automation"**|No Dataiku, no server, no bill. The green run-history *is* the automation.|
|**Static PNGs (Plotly + Playwright)**|Drop straight into a video-editing pipeline — no dashboard to host, no server to run.|
|**Charts drawn in the page, not by kaleido**|kaleido 0.2.x shares one subprocess across exports; when it wedges, every later export blocks forever (a CI run sat 25 minutes on one step). Playwright's Chromium is already open for the screenshot, so plotly.js draws the charts there — one browser, one less dependency.|
|**Retry-with-backoff on every fetch**|football-data.co.uk occasionally 503s under load. A transient blip shouldn't cost a whole week's predictions.|
|**Fixture list from openfootball, odds from football-data**|football-data.co.uk's `fixtures.csv` only gains a weekend a day or so before it, so on its own a run can miss every weekend match. The list comes from [openfootball/football.json](https://github.com/openfootball/football.json) (CC0, the whole season ahead); its team names are translated into football-data's spelling by lining up results both sources hold (same date, same score — no hand-kept table); `fixtures.csv` adds odds and confirmed kickoffs, and wins wherever both list a match. openfootball's kickoff times are provisional until broadcasters pick games, so a match it alone lists is only predicted before its day.|
|**openfootball fallback when the site is down**|If retries are exhausted, results *and* fixtures switch to openfootball entirely. No odds there, which the pipeline already treats as optional — a week without the market overlay beats a week with no predictions.|
|**A sheet is redrawn only when it would read differently**|With two runs a day a fixture is predicted a dozen times before kickoff. Its sheet is only redrawn when the 1X2 percentages or the presence of odds change, so the repo doesn't collect a new PNG of the same picture every run.|
|**Concurrency-locked, rebase-before-push CI**|Two overlapping runs (schedule + manual dispatch) used to race on the final `git push` and fail the job outright.|

## How it works

```
       football-data.co.uk (results + odds, free)
         + openfootball/football.json (season schedule; everything if the site is down)
                              │
        ┌─────────────────────┴─────────────────────┐
        │  historical results         │  upcoming fixtures        │
        │       (retried on 503)      │                           │
        └─────────────────────┬─────────────────────┘
                              │
     Dixon-Coles fit (time-decay)     strip bookmaker overround
                              │                    │
                       predict 1X2 / O-U / BTTS    │
                              │                    │
                     ┌────────┴─────────┐          │
              predictions_log.csv   editorial sheet ◄─┘  (model vs market,
                     │              (plotly.js + Playwright)  heatmap, H2H, verdict)
             (later) settle results ──► calibration + scoreboard sheets
```

## Layout

```
arsims-soccer-analysis/
├── config.toml               # leagues, seasons, xi, odds priority
├── requirements.txt
├── docs/                     # README preview images
├── src/
│   ├── data.py               # download results + fixtures (retried on 503)
│   ├── model.py              # Dixon-Coles wrapper (penaltyblog)
│   ├── odds.py               # bookmaker odds → fair probabilities
│   ├── logger.py             # the calibration ledger
│   ├── stats.py              # win-rate scoreboard stats
│   ├── viz.py                # diagram-design sheets: match, calibration, scoreboard
│   └── predict.py            # per-league orchestration + head-to-head lookup
├── scripts/
│   ├── check_fixtures.py     # dev tool: peek at fixtures.csv freshness
│   ├── run_pipeline.py       # main entry: predict + log + sheets
│   └── settle_results.py     # back-fill actual results
├── output/                   # generated PNGs (auto-committed by CI)
├── predictions_log.csv       # created on first run
└── .github/workflows/predict.yml   # twice daily: settle, then predict
```

## Run it locally

```bash
pip install -r requirements.txt
playwright install chromium        # one-time: headless browser for sheet rendering
python -m scripts.run_pipeline     # predict this week's fixtures
# ...after the matches are played:
python -m scripts.settle_results   # fill in results
python -m scripts.run_pipeline     # redraw calibration curve
```

Sheets land in `output/`:

```
output/
├── 2026-09-14/                                  # monday of that matchweek
│   ├── E0_Arsenal-FC_Chelsea-FC_dashboard.png   # one per fixture
│   └── …
├── calibration/
│   └── calibration_2026-09-15.png               # one per run, dated
└── scoreboard/
    └── accuracy_scoreboard_2026-09-15.png       # one per run, dated
```

The two aggregate sheets are a running record rather than a current-state
file — each run keeps its own dated PNG instead of overwriting the last, so
calibration and hit rate can be read as a series. Predictions accumulate in
`predictions_log.csv`.

Want to preview the sheet design itself without running the full pipeline
(no network needed — uses synthetic demo data)?

```bash
python -m src.viz /tmp/preview   # writes sheet_match.png + sheet_scoreboard.png
```

## Automate it (GitHub Actions)

Push to GitHub — `.github/workflows/predict.yml` already schedules:

* **06:17 and 18:17 UTC, every day** — settle any finished matches, then
  predict every fixture that hasn't kicked off + render sheets

Twice a day because football-data.co.uk publishes a weekend's fixtures
only a day or so ahead, and GitHub often starts a scheduled run hours
late. A fixture is predicted on every run until kickoff; the ledger keeps
the latest of those, and a settled row is never touched again.

It commits `predictions_log.csv` and `output/*.png` back automatically.
Trigger a manual run anytime from the **Actions** tab (`workflow_dispatch`).

The workflow is concurrency-locked (`concurrency: group:` on the workflow
name) so a manual run and a scheduled run can never race each other, and the
final commit step rebases onto `origin/main` before pushing — so a merge
landing on `main` while the job is running doesn't fail the whole run.

## Tuning

* **`config.toml → model.xi`** — decay speed. Higher = forget old games
faster. Backtest to find the sweet spot for each league.
* **`odds_priority`** — which bookmaker columns to benchmark against.
* **`leagues`** — add `I1` (Serie A), `D1` (Bundesliga), `F1` (Ligue 1).

## Where to take it next

* Swap in **xG-based** attack/defence strengths via
[`soccerdata`](https://github.com/probberechts/soccerdata) (FBref/Understat).
* Add an **ensemble** second model (XGBoost on Elo gap + market value),
weighted like the reference design in `caroescm/football-odds`.
* Track **Ranked Probability Score / log-loss vs closing odds** in the log —
the real scoreboard.

## Data credit

Results & odds: football-data.co.uk. If you later use StatsBomb Open Data
(`hudl/open-data`) for xG features, credit StatsBomb per their terms.
