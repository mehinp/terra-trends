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

## Analysis

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run everything from `analysis/`. uv will download Python 3.12 if needed and
create `.venv/` with the dependencies recorded in `uv.lock`.

```bash
cd analysis
uv sync --locked
source .venv/bin/activate
uv run --locked uvicorn api:app --app-dir train_inference_scripts --port 8000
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
