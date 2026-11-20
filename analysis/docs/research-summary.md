# Research summary: predicting county sector growth

Plain-language record of what we tried, how we tested it, and what happened, so everyone stays in sync.
Numbers are from a research branch that is not part of this repo; ask if you want the code or the full logs.

## The goal
- Keep the existing output: for each county and sector, which of 4 growth buckets it falls in for the next 1, 2 and 3 years.
- A bucket comes from the 3-year trailing average of the sector's contribution to county GDP growth (BEA CAGDP11), cut at -0.05, 0.05 and 0.20 percentage points.
- Target accuracy we set: about 80%.

## How we tested (applies to every result below)
- No leaks: scalers, clip limits and fill values are fitted on training years only, and test years always come after training years (fixed in the merged strict-split PR).
- Forecast-origin folds: pick an origin year, train only on what was known by then, and score the next 1-3 years. Test origins were 2016, 2019 and 2021, so two test years include the COVID shock.
- Realistic data timing: BEA county GDP arrives about 2 years late, BEA county income and earnings about 1 year, Census BDS about 2 years, QWI about 1 year. Each feature is shifted by its own delay.
- Baseline to beat: each county-sector's own long-run average, turned into a bucket.
- Scored on Georgia and on all US counties. Accuracy is the share of cells in the right bucket.
- Every run was logged, including failures, so nothing was cherry-picked.

## What we tried and what happened
### Data pipeline
- Found that the original preprocessing leaked test-year information into training, then fixed it (merged). A leak test now shows 0% change when future years are altered.
- Built a BEA county-sector panel, a causal Kalman smoothing feature, per-cell features and a rolling-origin backtest (merged, later removed because the shipped model does not use them; they are in git history as PRs #12, #14 and #17).

### Predicting the numbers instead of buckets
- Tried LSTM, GRU, MLP, transformer, conv nets, gradient boosting, ExtraTrees, a shock-aware two-stage model, a graph network and a Kalman forecast.
- Result: none beat the county-sector average (skill about 0; the Kalman forecast was best at +0.01).
- Reason: the cell numbers are mostly unpredictable year to year (see the hindsight test below).

### More data
- Tried neighbouring counties, QCEW and QWI wages and employment, BDS business counts, business applications, FRED national series, Zillow, FEMA disasters, building permits, unemployment, population, and Georgia sales tax.
- Result: nothing moved bucket accuracy by more than about 1 point. Georgia sales tax showed no signal.

### Synthetic data and noise reduction
- Tried mixup, added noise, random rows, recession reweighting and partial pooling: no help.
- Tried Kalman smoothing, empirical-Bayes shrinkage and hierarchical reconciliation: no gain on the numbers. About 98% of a cell's own variation looked unpredictable.

### Hindsight ceiling
- Even knowing the sector's, state-industry's and county's actual growth in advance only raised skill by +0.01 to +0.17.
- So there is little predictable signal to find in common trends, which caps what any model can reach.

### A different target that did work: business counts
- For the number of businesses per county and sector (Census BDS), boosting plus a sector blend beat the baseline: skill +0.11 overall, direction right 65.7% against 53%.
- Prediction intervals were mostly calibrated. This is a separate output from the old one and is not planned for now.

### Predicting the four buckets directly (worked)
- Boosted-tree classifier trained on the old buckets.
- Realistic timing: about 48-52% accuracy against about 39-41% for the baseline.
- Old-style timing (optimistic): Georgia 53-63% against 48-57%.
- Ordinal versions, ensembles, bias tuning, regularisation and recency weighting all landed within about 0.6 points of each other.

### Answering only when confident (worked)
- Rank answers by the classifier's confidence and answer only the top share.
- Georgia: about 80% accurate on the most confident 19-24% of cells. All US: 14-19%. At 40% coverage, accuracy falls to 66-69%.
- Confident cells are mostly easy ones: about half are 1-year-ahead, and about 45% are truly "flat".
- In shock years (2021), answer about 3 points fewer cells. This rests on three test years.

### Small extras
- Early BEA data (state-industry GDP, county earnings): about +1.1 points overall. Kept.
- Quarterly state-industry GDP for the first half of the year: about +0.5 points. Kept.
- Within-year QWI quarterly data: about 0.
- Neighbour-county average: below a cell's own history (about 54% vs 61% in one test).
- Tuning, CatBoost, label cleaning near cutoffs, per-sector models, stacking and ensembles: all within about 0.5 points.
- A second model to predict when the classifier is wrong: no reliable gain.
- Reconstructing hidden BEA cells: not possible, because BEA hides cells in pairs.

## Conclusions
- The only things that clearly helped were: fixing the leak, predicting the buckets directly with a boosted classifier, and answering only when confident.
- Realistic overall accuracy is about 50%. About 80% is reachable only on the confident fifth of answers.
- More modelling is unlikely to help. New information might, for example quarterly county-industry wages (BLS QCEW), which we could not download.

## Limits to keep in mind
- Only three test origins, so differences under about 1 point are within noise.
- Some choices, such as the shock-year rule and the answer-share target, were made after seeing the test years and should be re-checked on new years.
- Some evidence is Georgia-only; Georgia has fewer counties than the full US.

## Plan and status
- Done: strict-split leak fix. The BEA panel, Kalman feature, cell features and backtest were built and later removed (see above).
- The LSTM has been replaced by the boosted classifier with cell history (see the README for its accuracy). Head to head on the same test cells, it scored 46.2% against 44.0% for the LSTM (3 seeds), and 43.8% for "each cell's most common past class".
- Not done: confident-only answering in the app, prediction sets.
