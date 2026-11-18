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
browser from a precomputed bundle in `analysis/data/bundle/` (forecasts, survival
signals, county list, boundaries), which `vite` serves under `/data/`. Rebuild it
after retraining; see "National model" below.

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

The last command starts a local API at http://localhost:8000 (`POST /analysis/predict`).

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

### Training

From `analysis/`, start training explicitly:

```bash
uv run --locked terra-trends-train
```

The default run uses `data/merged_data_v2.csv`, trains for up to 150 epochs, and
writes `lstm_model_v2.pt` and `lstm_eval_v2.csv` in the current directory.
Use `--data`, `--output-dir`, and `--epochs` to override those settings, or
`--help` to inspect the options. Importing the training module performs no
preprocessing, training, or artifact writes.

### Package and commands

Python code lives in the installed `terra_trends` package. `uv sync --locked`
installs it in editable mode, so source changes are available immediately.

```text
analysis/
  terra_trends/               Reusable Python modules and command entry points
    api.py                    Web API (uvicorn terra_trends.api:app)
    paths.py                  Locations of the packaged data files
    data_prep/                Loading and preparing data (BEA panel, preprocessing, geography, place search)
    models/                   Model code (LSTM, survival model, Kalman filter)
    pipeline/                 Training, forecasting and scoring commands
    evaluation/               Rolling labels and the leak-free backtest
  tests/                     Regression tests
  data/                      Source datasets
  train_inference_scripts/   Existing static_forecasts.csv artifact
```

From `analysis/`, the following commands are available:

```bash
uv run --locked terra-trends-score --sector "Retail trade"
uv run --locked terra-trends-train --help
uv run --locked terra-trends-generate-forecasts --help
uv run --locked terra-trends-search --help
```

Forecast generation requires a trained checkpoint; Places search requires
`GOOGLE_MAPS_API_KEY`. Training and forecast generation keep writing to the
current directory unless an output location is supplied. Default input CSVs
are resolved from the checkout in editable mode and included in built packages;
explicit file arguments are interpreted relative to the current directory.

Run the tests from `analysis/` with:

```bash
uv run --locked python -m unittest discover -s tests -v
```

GitHub Actions runs these regression tests on Python 3.12 alongside the lint and
format checks. The test job uses a macOS runner and the existing lockfile to
avoid downloading Linux CUDA dependencies. CUDA tests are skipped when CUDA
is unavailable.

Training uses CUDA when available, then Apple MPS, then CPU. Set
`TERRA_DEVICE=cpu` (or `cuda`/`mps`) to override the automatic choice.

### National model

The yearly LSTM is trained on all 50 states and DC. Counties are BEA areas
(Virginia independent cities are merged with their counties; 13 islands and
renamed Alaska areas have no neighbors, see `data_prep/national_data.py`).
From `analysis/`:

```bash
# 1. Download BEA, QCEW, Census adjacency and map boundaries (~100 MB, no keys)
uv run --locked python scripts/download_national_data.py
# 2. Build the county-year table and neighbor lists
uv run --locked python -m terra_trends.data_prep.national_data
# 3. Train (hidden size 32, one layer is the best size tested; ~5 minutes)
N=data/external/national
uv run --locked terra-trends-train --data $N/merged_national.csv \
  --neighbors $N/neighbors.json \
  --macro-features Per_Capita_Personal_Income Real_GDP Percent_Change_Real_GDP \
  --hidden-size 32 --num-layers 1 --county-emb-dim 8 --sector-emb-dim 8
# 4. Rebuild the frontend bundle from the checkpoint
cp lstm_model_v2.pt lstm_model_national.pt
uv run --locked terra-trends-build-bundle
```

County unemployment and education are not available nationwide, so the national
model uses three macro inputs instead of the five used for Georgia. The
Georgia-only API (`terra_trends.api`) and `static_forecasts.csv` still use the
Georgia model.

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
