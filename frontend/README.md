# Terra Trends website

The web app behind **https://terra-trends-pied.vercel.app**: a map of every US county where you describe a
business and get the counties ranked by expected growth and survival.

Built with React 19, TypeScript, Vite 7, Tailwind 4, Recharts and Leaflet (via `react-leaflet`).

## Run it locally

Requires Node 22.12+ (24 recommended).

```bash
npm ci                                   # install exactly what package-lock.json says
VITE_DEBUG_DEMO_DATA=true npm run dev    # demo data for the business lookup, no API key needed
```

Open http://localhost:5173. The ranking itself needs no key and no server: it reads the precomputed data bundle
(see below). To use the real business lookup, run `GOOGLE_MAPS_API_KEY=your-key npm run dev` instead.

| Command | What it does |
|---|---|
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Type-check (`tsc -b`) and build to `dist/` |
| `npm run preview` | Serve the built `dist/` locally |
| `npm run lint` | ESLint |

## Where the data comes from

The browser never sees raw datasets. It loads four files from `/data/`:

| File | Content |
|---|---|
| `counties.json` | The 3,118 county areas, sector and horizon names, and recent GDP growth |
| `forecasts.bin` | Model forecasts for every county, sector and horizon (float32) |
| `signals.bin` | County signals the survival score uses (float32) |
| `counties-10m.json` | County boundaries for the map |

They live in [`../analysis/data/bundle/`](../analysis/data/bundle). `vite.config.ts` serves them under `/data/` in dev
and preview, and copies them into `dist/data/` at build time. To change what the site shows, rebuild the bundle from
the analysis side (see the root README) and commit it; do not edit these files by hand.

Scoring runs in the browser: `src/lib/scoreEngine.ts` turns forecasts and signals into a score and a tier for the
business you describe. The Python API (`analysis/terra_trends/pipeline/score_engine.py`) implements the same rules.
Today the constants (survival rates, tier cutoffs) are written out in both places, so a change to one must be copied
to the other.

## Configuration

| Variable | Used for |
|---|---|
| `GOOGLE_MAPS_API_KEY` | The business lookup (Google Places). Read by the dev and preview server only. |
| `VITE_DEBUG_DEMO_DATA=true` | Use built-in demo businesses instead of calling the lookup |
| `VITE_USE_SERVER_SCORING`, `VITE_INFERENCE_API_URL` | Score on the Python API instead of in the browser (see `src/services/inferenceApi.ts`) |
| `VITE_COMPETITION_API_URL` | Base URL used by the Businesses tab (defaults to `http://localhost:8000`) |

## Deployment

The site is hosted on Vercel. `vercel.json` sets the build command (`npm run build`) and output folder (`dist`).

- **The data bundle is baked into each build.** A new model or bundle only reaches the live site after a new deploy.
  To check the live site matches the repository, compare checksums:

  ```bash
  curl -s https://terra-trends-pied.vercel.app/data/forecasts.bin | md5
  md5 ../analysis/data/bundle/forecasts.bin     # use md5sum on Linux
  ```

- **The business lookup does not exist on the live site.** `/api/businesses` is implemented as middleware in
  `vite.config.ts` (via `server/googlePlaces.ts`), so it only runs under `npm run dev` or `npm run preview`.
  On the deployed site it returns 404.

## Known gaps

- GitHub Actions only checks the Python code. The website's build and lint are not checked automatically yet, and
  `npm run lint` currently reports a handful of existing errors (unused variables and similar) that are worth fixing
  before adding a lint check to CI.
- `components.json` is leftover shadcn configuration; the project does not currently use shadcn components.
