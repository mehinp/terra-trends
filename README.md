# Terra Trends

[![Python quality](https://github.com/mehinp/terra-trends/actions/workflows/python-quality.yml/badge.svg?branch=main)](https://github.com/mehinp/terra-trends/actions/workflows/python-quality.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-terra--trends--pied.vercel.app-000000?logo=vercel&logoColor=white)](https://terra-trends-pied.vercel.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Node 22.12+](https://img.shields.io/badge/node-22.12%2B-339933?logo=node.js&logoColor=white)
![uv](https://img.shields.io/badge/packages-uv-DE5FE9)

**Where should a business expand next?** Terra Trends ranks every US county for a business by multiplying two
numbers: how fast the business's sector is expected to grow in that county, and how likely a business like it is to
survive there.

**Try it: https://terra-trends-pied.vercel.app**

|  |  |
|---|---|
| Coverage | 3,118 county areas (all 50 states and DC), 20 sectors |
| Horizons | 1, 3 and 5 years ahead |
| Growth forecast | One of four growth buckets per county and sector, from a gradient-boosted model |
| Data | Public: BEA county GDP and income, BLS QCEW employment and wages, Census county adjacency |
| Where scoring runs | In your browser, from a small precomputed data file (no server needed) |

**New here?** Read [How it works](#how-it-works) and then [Run it locally](#run-it-locally). **Maintaining it?** Jump to
the [Maintenance guide](#maintenance-guide). **Curious why it is built this way?** Read
[`analysis/docs/evolution.md`](analysis/docs/evolution.md), the story of the experiments and reasoning behind the model.

## Contents

- [How it works](#how-it-works)
- [How good is the forecast?](#how-good-is-the-forecast)
- [Run it locally](#run-it-locally)
- [Repository map](#repository-map)
- [Maintenance guide](#maintenance-guide)
- [CI and deployment](#ci-and-deployment)
- [Development workflow](#development-workflow)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)

## How it works

```mermaid
flowchart LR
    A[Public data<br/>BEA, BLS QCEW, Census] -->|download_national_data.py| B[Raw files<br/>git-ignored]
    B -->|terra-trends-build-data| C[County-year table<br/>and neighbor lists]
    C -->|terra-trends-train| D[Boosted model<br/>boosted_model.pkl]
    D -->|terra-trends-build-bundle| E[Data bundle<br/>analysis/data/bundle]
    C -->|terra-trends-build-bundle| E
    E --> F[Website<br/>scores in the browser]
    E --> G[Python API<br/>POST /analysis/predict]
```

1. **Data.** A download script fetches public county data for 2002 to 2024 (about 2 GB transferred, 57 MB kept).
2. **Model.** For each county and sector, the model predicts which of four growth buckets (shrinking, flat, moderate,
   strong) the next years will fall in. It looks at the sector, the last six years of county and sector inputs, and the
   cell's own history of past buckets.
3. **Bundle.** The forecasts for every county are packed into a few small files in `analysis/data/bundle/`. This bundle
   is committed to the repository.
4. **Scoring.** The website and the Python API both read the bundle and combine the growth forecast with a survival
   estimate for the business you describe (sector, revenue, employees, founding year) to produce a score and a tier
   (Strong Expand, Cautious Expand, Watch, Avoid).

Survival is currently a hand-set formula that uses five county signals. It is a candidate for replacement with real
closure data.

## How good is the forecast?

Honest numbers on held-out years (labels ending after 2020), four-bucket accuracy:

| | Accuracy |
|---|---|
| "Same as lately" (persistence baseline) | 39.4% |
| Each cell's most common past bucket | 43.8% |
| Previous LSTM model (average of 3 runs) | 44.0% |
| **Current model** | **46.2%** |
| Current model, 20% most confident predictions | 73.0% |

The task is hard because county-sector growth is mostly noise that no public indicator predicts. The model's gain over
a cell's own history is about 2 points, and with BEA's real publication delay (county GDP arrives about two years late)
it is about half a point lower. The training command prints these numbers and writes them to `boosted_metrics.json`.
The full reasoning, including what did not work, is in [`analysis/docs/evolution.md`](analysis/docs/evolution.md).

## Run it locally

You need Node 22.12+ for the website and Python 3.12 with [uv](https://docs.astral.sh/uv/getting-started/installation/)
for the analysis code. You do **not** need any data downloads just to look at the site, because the bundle is in the
repository.

**Website**

```bash
cd frontend
npm ci
VITE_DEBUG_DEMO_DATA=true npm run dev     # open http://localhost:5173
```

Set `GOOGLE_MAPS_API_KEY=your-key` instead of the demo flag to use the real business lookup. More in
[`frontend/README.md`](frontend/README.md).

**Python API**

```bash
cd analysis
uv sync --locked
uv run --locked uvicorn terra_trends.api:app --port 8000
```

`POST http://localhost:8000/analysis/predict` ranks every county for a business, the same ranking the website computes.
Try the command line version with `uv run --locked terra-trends-score --sector "Retail trade"`.

## Repository map

```text
frontend/                       React + Vite website (see frontend/README.md)
  src/                          App, map, sidebar, scoring in the browser
  server/                       Business lookup used by the dev server
  vercel.json                   Build settings for the live site
analysis/
  terra_trends/                 The Python package
    api.py                      Web API
    paths.py                    Where data, model and bundle live
    data_prep/                  National table, preprocessing, place search
    models/                     Boosted classifier, survival formula
    pipeline/                   Training, forecasting, bundle building, scoring
  scripts/download_national_data.py   Downloads the public data
  tests/                        Regression tests
  data/bundle/                  Committed forecasts the website and API read
  docs/                         Research summary and the project's evolution
.github/workflows/              CI (Python quality)
.pre-commit-config.yaml         Local lint and format hooks
```

Everything below `analysis/` is run from the `analysis/` folder.

## Maintenance guide

### Everyday commands

Run from `analysis/` unless noted.

| I want to... | Command |
|---|---|
| Install exactly the locked dependencies | `uv sync --locked` |
| Run the tests | `uv run --locked python -m unittest discover -s tests -v` |
| Check types | `uv run --locked pyright` |
| Lint and check formatting | `uv run --locked ruff check .` and `uv run --locked ruff format --check .` |
| Fix lint and formatting | `uv run --locked ruff check --fix .` and `uv run --locked ruff format .` |
| Add a dependency | `uv add <package>`, then commit `pyproject.toml` and `uv.lock` |
| Run the website checks (from `frontend/`) | `npm run build` and `npm run lint` |

### Rebuild the model and the bundle

```bash
# 1. Download BEA GDP and income, BLS QCEW, Census adjacency and map boundaries
#    (no keys; about 2 GB transferred, 57 MB kept in data/external/national/)
uv run --locked python scripts/download_national_data.py
# 2. Build the county-year table and neighbor lists
uv run --locked terra-trends-build-data
# 3. Train the model (about a minute; writes boosted_model.pkl, boosted_eval.csv, boosted_metrics.json)
uv run --locked terra-trends-train
# 4. Rebuild the bundle the website and API read (data/bundle/)
uv run --locked terra-trends-build-bundle
```

Steps 1 to 3 only write git-ignored files. **Commit `data/bundle/` after step 4**, then deploy the website (see
[CI and deployment](#ci-and-deployment)), because the bundle is copied into each website build.

After training, read the printed test accuracy and compare it with the table above. A large drop usually means the
data changed (a revision, a missing year) and is worth investigating before you ship the bundle.

### Yearly data refresh checklist

When BEA and BLS publish another year:

1. **Re-download.** The download script skips files that already exist, so delete the old files you want refreshed
   (`analysis/data/external/national/bea/*.csv` and `qcew_annual/*.parquet`), then run it again. BEA tables are
   whole-table downloads, so this also picks up revisions.
2. **Extend the years.** Update `YEARS` in `scripts/download_national_data.py` and in
   `terra_trends/data_prep/national_data.py`, `GDP_YEARS` in `terra_trends/pipeline/national_bundle.py`, and pass
   `--base-year` to `terra-trends-build-bundle` (default 2024).
3. **Decide on the split.** `TRAIN_END_YEAR` (2018) and `VAL_END_YEAR` (2020) in
   `terra_trends/data_prep/preprocessing.py` say which years the model trains on and is tested on. Moving them is a
   modelling decision, not a routine edit, and it changes the reported accuracy.
4. **Rebuild** the table, model and bundle as above, check the printed accuracy, commit the bundle, and deploy.

### Environment variables

| Variable | Where | Purpose |
|---|---|---|
| `GOOGLE_MAPS_API_KEY` | Website dev server, `terra-trends-search` | Business lookup through Google Places |
| `VITE_DEBUG_DEMO_DATA` | Website | Use demo businesses instead of the lookup |
| `VITE_USE_SERVER_SCORING`, `VITE_INFERENCE_API_URL` | Website | Score on the Python API instead of in the browser |

Never commit keys. Raw data, the trained model and evaluation files are git-ignored on purpose.

## CI and deployment

**CI** (GitHub Actions, workflow `Python quality`, runs on every pull request and every push to `main`):

| Job | What it checks |
|---|---|
| Python lint and format | `ruff check` and `ruff format --check` |
| Python regression tests | `pyright` (types), then the whole test suite, on Python 3.12 with the locked dependencies |

The same Ruff checks run locally as a pre-commit hook; install it once with
`uv run --project analysis --locked pre-commit install` from the repository root.

**Deployment (CD).** The website is hosted on Vercel at https://terra-trends-pied.vercel.app. `frontend/vercel.json`
sets the build (`npm run build`, output `dist`). The data bundle is copied into every build, so the live site only
shows a new model after a new deploy. To confirm the live site matches the repository:

```bash
curl -s https://terra-trends-pied.vercel.app/data/forecasts.bin | md5
md5 analysis/data/bundle/forecasts.bin        # use md5sum on Linux; the two values should match
```

Not covered yet: GitHub Actions does not build or lint the website, and the business lookup (Google Places) only works
under `npm run dev` or `npm run preview`, not on the live site.

## Development workflow

- **Small pull requests** that do one thing, branched from `main`. Describe what changed and how you checked it.
- **Keep CI green.** Run the commands in [Everyday commands](#everyday-commands) before you push.
- **Do not commit** raw data, trained models, `.env` files or API keys. **Do commit** `data/bundle/` when forecasts
  change, and keep `uv.lock` and `package-lock.json` in step with their manifests.
- **Evidence for model changes.** A change to the model should come with a comparison on the same held-out data against
  the baselines in [How good is the forecast?](#how-good-is-the-forecast). The history of why that matters is in the
  evolution document.

## Troubleshooting

| Problem | Fix |
|---|---|
| `uv sync --locked` says the lockfile is out of date | You changed `pyproject.toml` without `uv lock`; run `uv lock`, review, and commit `uv.lock` |
| A `terra-trends-*` command is missing or points at an old module | Run `uv sync --locked` again; commands are regenerated on install |
| `terra-trends-build-bundle` cannot find the model | Run `terra-trends-train` first, or pass `--checkpoint path/to/boosted_model.pkl` |
| `terra-trends-train` cannot find the data | Run the download script and `terra-trends-build-data` first |
| The download stops with an error | Run it again; it retries and skips files already downloaded |
| `npm run build` cannot find `topojson-client` or similar | Your `node_modules` is stale; run `npm ci` in `frontend/` |
| The live site shows old forecasts | The bundle is baked into each build; redeploy and check with the checksum command above |
| The business lookup returns 404 on the live site | Expected: it only runs under `npm run dev` or `npm run preview` |

## Documentation

- [`analysis/docs/evolution.md`](analysis/docs/evolution.md): how the project and the model evolved, the experiments we
  ran and the reasoning behind each decision.
- [`analysis/docs/research-summary.md`](analysis/docs/research-summary.md): a short bullet summary of what was tried,
  how it was tested and what happened.
- [`frontend/README.md`](frontend/README.md): the website in more detail.
