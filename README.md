# Terra Trends

```
frontend/   React + Vite web app
analysis/   Python models, data, and API
```

## Frontend

Requires Node 22.12+ (24 recommended).

```bash
cd frontend
npm install
GOOGLE_MAPS_API_KEY=your-key npm run dev
```

Open http://localhost:5173. No key? Use `VITE_DEBUG_DEMO_DATA=true npm run dev` for demo data.

The map covers every US county (3,118 areas). Rankings are national; the State
control zooms to a state and filters the ranked list. Scoring runs in the
browser from a precomputed bundle in `analysis/data/bundle/` (forecasts, closure
records, scoring constants, county list, boundaries), which `vite` serves under `/data/`. Rebuild it
after retraining; see "Data and model pipeline" below.

## Analysis

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run everything from `analysis/`. uv will download Python 3.12 if needed and
create `.venv/` with the dependencies recorded in `uv.lock`.

```bash
cd analysis
uv sync --locked
source .venv/bin/activate
uv run --locked uvicorn terra_trends.api:app --port 8000
```

The last command starts a local API at http://localhost:8000. `POST /analysis/predict`
ranks every US county for a business, the same ranking the website computes in
the browser (both read `data/bundle/`).

The activation step makes plain `python` commands use `.venv` in the current
terminal session. You can also use `uv run --locked python` to run analysis
scripts in that environment without activation. For editor import checking and
autocomplete, select `analysis/.venv/bin/python` as the Python interpreter.

Dependencies are declared in `analysis/pyproject.toml`; `analysis/uv.lock` records
the exact resolved versions. To add a dependency, run `uv add <package>` from
`analysis/`, then commit both files. To deliberately update an existing
dependency, run `uv lock --upgrade-package <package>` followed by
`uv sync --locked` and verify the affected workflow. Regular setup uses
`uv sync --locked` so an outdated lockfile fails instead of being rewritten.

### Data and model pipeline

Everything covers all 50 states and DC. Counties are BEA areas: Virginia
independent cities are merged with their counties, giving 3,118 areas; 13
islands and renamed Alaska areas have no neighbors (see
`data_prep/national_data.py`). From `analysis/`:

```bash
# 1. Download BEA GDP and income, BLS QCEW, Census adjacency and map boundaries
#    (no keys; about 2 GB transferred, 57 MB kept in data/external/national/)
uv run --locked python scripts/download_national_data.py
# 2. Build the county-year table and neighbor lists
uv run --locked terra-trends-build-data
# 3. Train the LSTM (writes lstm_model.pt, lstm_eval.csv, lstm_metrics.json)
uv run --locked terra-trends-train
# 4. Rebuild the bundle the website and API read (data/bundle/)
uv run --locked terra-trends-build-bundle
```

Steps 1-3 write only git-ignored files. Commit `data/bundle/` after step 4.

Training fits every scaler and bound on years up to 2018, validates on labels
ending 2019-2020 and tests on later ones, for up to 150 epochs. The model uses
three county inputs that BEA publishes for every county (per-capita income,
real GDP and its growth); county unemployment and education shares are not
available nationwide in bulk. Use `--help` to see the options (data, output
directory, epochs, model size). Importing the training module performs no
preprocessing, training, or artifact writes.

Training uses CUDA when available, then Apple MPS, then CPU. Set
`TERRA_DEVICE=cpu` (or `cuda`/`mps`) to override the automatic choice.

### Scoring and survival

`score = growth multiplier x survival probability`, rescaled to 0-100 across all
ranked counties, with a tier from the county's rank among them (top 10% Strong
Expand, next 20% Cautious Expand, next 40% Watch, rest Avoid).

Each search has a minimum market size: counties with fewer people than
`min_population` are still scored but are not ranked, get no tier and do not set
the 0-100 scale. The default is 25,000 people; the website offers a choice, the
API takes an optional `min_population` field and `terra-trends-score` takes
`--min-population` (0 ranks every county).

- The rules and every constant live in `terra_trends/pipeline/bundle_scoring.py`
  and are written into `counties.json` under `scoring`.
- The website (`frontend/src/lib/scoreEngine.ts`), the API and
  `terra-trends-score` all read the bundle. The browser holds no constants.
- `analysis/data/bundle/score_parity.json` holds expected scores for fixed
  requests. The Python tests check it is current and `npm test` (in `frontend/`)
  checks the browser reproduces it, so the two cannot drift apart unnoticed.

Survival comes from each county-sector's own closure record in Census Business
Dynamics Statistics (BDS), following Felix Li's backtests: the sector's national
survival curve (BLS) is bent by how often the sector's establishments closed in
that county compared with the sector nationally, then shifted for the business's
age and size (`terra_trends/models/closure_survival.py`). It replaces the
hand-set county adjustment in `models/survival.py`, which ranked counties
backwards against real closures.

```bash
# Refresh closure records and scoring constants in the bundle (downloads the
# BDS county x sector table once, ~275 MB, no key; no retraining needed).
# terra-trends-build-bundle runs this as its last step.
uv run --locked terra-trends-bundle-survival
# Re-run the national backtest that chose the settings
uv run --locked terra-trends-backtest-closure
```

National backtest, decision years 2015-2020 (settings chosen on 2012-2014), rank
agreement between predicted risk and actual closures within each sector and year:

| Closures over | Closure record | State rate only |
|---|---|---|
| 1 year | +0.33 | +0.18 |
| 3 years | +0.51 | +0.32 |

Over 3 years the fifth of counties rated riskiest lost 32% of establishments and
the safest fifth 24%. Limits: BDS counts closures of establishments of every
age, not only newcomers; government is not covered and uses the national curve;
the 5-year horizon reuses the 3-year calibration; the age and size adjustments
are still hand-set and untested. Full write-up:
`analysis/docs/closure-survival-report.md`.

### Package and commands

Python code lives in the installed `terra_trends` package. `uv sync --locked`
installs it in editable mode, so source changes are available immediately.

```text
analysis/
  terra_trends/               Reusable Python modules and command entry points
    api.py                    Web API (uvicorn terra_trends.api:app)
    paths.py                  Where the national data, model and bundle live
    data_prep/                National table, preprocessing, BEA panel, place search
    models/                   Model code (LSTM, survival model, Kalman filter)
    pipeline/                 Training, forecasting, bundle building and scoring
    evaluation/               Rolling labels and the leak-free backtest
  scripts/                    download_national_data.py
  tests/                      Regression tests
  data/bundle/                Forecasts, closure records and scoring constants for every county
  docs/                       Research notes
```

From `analysis/`, the following commands are available:

```bash
uv run --locked terra-trends-score --sector "Retail trade"
uv run --locked terra-trends-build-data --help
uv run --locked terra-trends-train --help
uv run --locked terra-trends-build-bundle --help
uv run --locked terra-trends-search --help
```

`terra-trends-score` prints the national ranking for a business profile from
the bundle. Places search (`terra-trends-search Fulton Georgia gyms`) requires
`GOOGLE_MAPS_API_KEY`. Built packages include the bundle, so the API and scoring
work when installed; training and bundle building need the downloaded data.

Run the tests from `analysis/` with:

```bash
uv run --locked python -m unittest discover -s tests -v
```

GitHub Actions runs these regression tests on Python 3.12 alongside the lint and
format checks. The test job uses a macOS runner and the existing lockfile to
avoid downloading Linux CUDA dependencies. CUDA tests are skipped when CUDA
is unavailable.

### Python formatting and linting

Ruff and pre-commit are included in the uv development dependencies and installed
by `uv sync --locked`. From `analysis/`, run:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Check types in the Python package and tests with:

```bash
uv run --locked pyright
```

Pyright and the pandas and scikit-learn type stubs are included in the
development dependencies. GitHub Actions checks types before running the
regression tests.

To apply safe lint fixes and formatting locally:

```bash
uv run --locked ruff check --fix .
uv run --locked ruff format .
```

Review automatic fixes before committing. Linting checks basic Python errors,
unused imports and variables, and import placement. Formatting uses 88-character
lines, double quotes, and four-space indentation.

Install the Git hooks once per checkout from the repository root:

```bash
uv run --project analysis --locked pre-commit install
uv run --project analysis --locked pre-commit run --all-files
```

The hooks apply safe lint fixes and formatting to staged Python files under
`analysis/`; stage any resulting changes and commit again. GitHub Actions checks
lint and formatting on pull requests and pushes to `main` using the same locked
Ruff version.
