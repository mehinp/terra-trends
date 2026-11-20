# How Terra Trends evolved: the experiments and the reasoning

This document tells the story of how the forecasting model got to where it is, and why. It is written for a new
teammate, a reviewer, or anyone who wants to know what we tried, what we learned and what we decided. Every step
follows the same shape: **a question, a test, a result, a decision.** The failures are included on purpose, because most
of the reasoning lives in them.

Short on time? Read [The short version](#the-short-version), then [What did not work](#what-did-not-work) and
[Open questions](#open-questions-and-next-steps).

## Contents

- [The short version](#the-short-version)
- [Timeline at a glance](#timeline-at-a-glance)
- [1. The starting point](#1-the-starting-point-nov-2025-to-apr-2026)
- [2. Making the work reproducible](#2-making-the-work-reproducible-oct-2026)
- [3. The data leak](#3-the-data-leak-pr-11)
- [4. The research program](#4-the-research-program-late-oct-2026)
- [5. Going nationwide](#5-going-nationwide-nov-2026)
- [6. Boosted trees versus the LSTM](#6-boosted-trees-versus-the-lstm-pr-25)
- [7. Cleaning up, and mistakes we caught](#7-cleaning-up-and-mistakes-we-caught)
- [Principles we ended up with](#principles-we-ended-up-with)
- [What did not work](#what-did-not-work)
- [Open questions and next steps](#open-questions-and-next-steps)
- [Glossary](#glossary)
- [Where the evidence lives](#where-the-evidence-lives)

## The short version

1. **What the model predicts.** For each county and each of 20 sectors, which of four growth buckets (shrinking, flat,
   moderate, strong) the next one to three years fall in. The growth measure is the sector's contribution to the county's
   GDP growth, from the Bureau of Economic Analysis (BEA).
2. **We fixed the yardstick before improving the model.** The original pipeline let test-year information leak into
   training, so its scores were optimistic. Fixing that came first.
3. **A large research program found a low ceiling.** We tested many models and many data sources. A "hindsight" test
   showed that most of a county-sector's yearly growth is noise that no public data can predict. Almost nothing beat each
   cell's own history by more than a point or two.
4. **The one big insight was about the metric.** Models trained to predict the number lose on bucket accuracy. A
   classifier trained directly on the four buckets beat every baseline.
5. **80% accuracy exists only selectively.** Overall accuracy stays well below 80%. The model can reach about 80% only if
   the app answers just the predictions it is most confident about, and declines the rest.
6. **The final comparison was honest and modest.** On the same test data, gradient-boosted trees that also see each
   cell's own history reached **46.2%**, against **44.0%** for the LSTM and **43.8%** for "repeat the cell's most common
   past bucket". That is a real but small gain, so we swapped the model mainly for simplicity and speed.
7. **The lasting lessons are about method:** fair baselines, no peeking at the future, real publication delays, and
   measuring uncertainty before believing a small gain.

## Timeline at a glance

| When | What happened | Reference |
|---|---|---|
| Nov 2025 | Website prototype: a map of Georgia counties with dummy data | early commits |
| Jan to Mar 2026 | Data cleaning and analysis; first LSTM that predicts growth buckets; scoring engine and API | commits Feb 13 to Mar 3 |
| Apr 2026 | Static forecasts for the full stack; scoring ported to the browser; Vercel deployment config | commits Apr 12 to 14 |
| Oct 11 to 18, 2026 | Monorepo split, uv, linting, packaging, tests, type checks and CI | PRs #1 to #10 |
| Oct 19, 2026 | Data leak found and fixed | PR #11 |
| Late Oct 2026 | Research program: 15 rounds, about 9,000 logged runs, on a throwaway branch | summary in PR #13 |
| Late Oct 2026 | Research ideas turned into library code, later removed | PRs #12, #14, #15, #17 |
| Nov 10 to 20, 2026 | National model and data pipeline; redesigned, mobile-friendly website | PRs #18 to #22, #24 |
| Nov 20, 2026 | Head-to-head comparison and the swap from LSTM to boosted trees | PR #25 |
| Nov 20, 2026 | Removal of unused code | PR #27 |

## 1. The starting point (Nov 2025 to Apr 2026)

**The product idea.** Rank every county for a business by *expected growth of its sector there* times *how likely a
business like it is to survive*. The growth half needs a forecast; that is the part this document is mostly about.

**The first model.** An LSTM (a type of neural network for sequences) trained on Georgia: 159 counties, 20 sectors,
22 years (2002 to 2023). For each county and sector it predicted one of four buckets for each of the next three years.
The label is the average of a sector's contribution to county GDP growth over three years, cut at -0.05, 0.05 and 0.20
(in BEA's percentage-point units). Georgia was chosen because that is where the team had clean data first.

**Why buckets, not numbers.** The app needs a simple signal ("this sector is expected to grow strongly here"), and four
buckets are easier to explain than a decimal. Later experiments would test this choice hard.

**What the early commits show.** A map prototype with dummy growth numbers, a data-cleaning pass that removed redundant
industries, then "solid improvements to f1 and acc, incorporated the business wage and emp data" (Feb 28), a scoring
engine, an API, and by April a port of the scoring to TypeScript so the website can rank counties without a server.

## 2. Making the work reproducible (Oct 2026)

**Question.** Before trying to improve the model, can anyone else rebuild and check it?

**What we did (PRs #1 to #10).** Split the repository into `frontend/` and `analysis/`; moved to `uv` for locked Python
dependencies; added Ruff linting and formatting with pre-commit hooks; packaged the code with installable commands;
pulled preprocessing and training out of one long script into functions with an explicit entry point; added regression
tests; added type checking; and ran lint, types and tests in GitHub Actions.

**Why this came first.** An experiment you cannot rerun is an anecdote. Every later claim in this document depends on
being able to retrain the model and get the same answer.

## 3. The data leak (PR #11)

**Question.** Are the reported scores honest?

**Test.** Run preprocessing twice, the second time with every value from 2019 onward deliberately changed. If nothing
from the future leaks into training, the training-year numbers must not move at all.

**Result (real data, before the fix).** They moved a lot:

| Check (training years up to 2018) | Before | After the fix |
|---|---|---|
| Outlier-clipping bounds that changed | 20 of 20 sectors | 0 of 20 |
| Scalers that changed | 20 of 20 sectors | 0 of 20 |
| Training-year input values that changed | 100% | 0% |
| Training samples whose answers fall after 2018 | 6,360 of 22,260 (28.6%) | 0 of 15,900 |

**What was wrong, in plain words.** Scaling and clipping were fitted using every year, test years included, and samples
were assigned to train or test by their first target year only, so some "training" answers sat in the test period.
Scores were optimistic.

**Decision.** Fit every statistic on training years only, and assign a sample to a split only if *all* its answers fall
inside that split. A test now changes post-2018 data and checks that nothing in training moves. One smaller leak (filling
a missing value from a later year) was left for a follow-up and was fixed later by using only past values.

## 4. The research program (late Oct 2026)

With an honest yardstick, we asked the real question: **how much better can the forecast get, and how?** We ran this as
a research program on a throwaway branch, in 15 rounds. The final record is about 700 lines and roughly 9,000 logged
runs. This section summarizes it.

### 4.1 How we tested (the rules)

- **Forecast-origin folds.** To forecast from year *o*, a model may only use data published by *o*. Training uses only
  examples whose answers were known by *o*.
- **A frozen final test.** Settings were chosen on earlier "development" years. The final test years were run once, after
  the settings were frozen, and the plan was written down before running (a "pre-registration").
- **A log of every run,** including the failures, so nothing could be quietly dropped.
- **Honest baselines.** "Skill" compares a model with always predicting that cell's own training-period average. Zero
  means no better than normal; negative means worse.
- **Real publication delays.** BEA county GDP appears about two years late. Where it mattered we tested with that delay
  ("realistic timing") as well as without it (the old model's assumption).
- **A stopping rule.** Stop when two consecutive ideas each move overall accuracy by less than one point.

### 4.2 Round by round

**Question 1: can a fancier model beat simple baselines? (Rounds 1 and 2)**

| Model | Skill on development years |
|---|---|
| One-variable AR(1) and plain gradient boosting | about +0.044 |
| Best neural network (a small MLP) | +0.018 |
| An LSTM like the production one | -0.03 to -0.08 |
| "Same as last year" | -0.27 (the target is very noisy) |

We also built the proposed "shock-aware" model: a baseline plus a gated correction that adapts to economy-wide shocks
(like 2020) through each county's exposure. In a pre-registered three-way comparison it did worse than having no
correction (development skill -0.03 to -0.04 against +0.005). Its penalty setting that shrank the correction most hurt
least, which means the correction was fitting noise.
**Decision:** simple beats complex here, so the shock model was dropped. The production-style LSTM was among the worst
numeric forecasters.

**Question 2: is it a lack of data? (Rounds 2 to 5)** We added and dropped data of every intuitive kind and tested it
under realistic delays: business counts (Census BDS), BEA county series, building permits, house prices, population
components, unemployment, FEMA disasters, national industry employment, and national shocks. We also tried synthetic
data (mixup, noise, synthetic rows, recession reweighting, partial pooling). **Result:** small development gains that did
not hold on the frozen test. **Decision:** more data of this kind is not the lever.

**Question 3: is the target predictable at all? (Rounds 6 and 10)** This was the most useful single test. We gave a
model *hindsight*: what if it knew the true growth for the national sector that year, then the state's, then the county's?

- For county-sector business growth, knowing the national sector-year gave only +0.02 to +0.08 skill; adding the state
  and county as well gave about +0.12 to +0.17. Our models already reached +0.05 to +0.06, a third to a half of that
  ceiling.
- For the GDP-contribution target the app uses, the ceiling was even lower (about +0.01 to +0.14).

A literature review explained why. BEA builds county-by-industry GDP by distributing a state-level total using county
indicators such as earnings, so a county-sector value is state-industry growth plus allocation noise.
**Decision:** a very high accuracy target is not attainable with public data, and effort should go to honest measurement
and to the product's answer rules, not to chasing a perfect model.

**Question 4: is there an easier target that is predictable? (Rounds 3 to 7)** Yes. Forecasting the **number of
businesses** per county and sector (Census BDS) works: skill +0.11 overall (+0.14 for cells with 20+ businesses), the
direction of change right 65.7% of the time against 53% naive, and 80% prediction intervals that came out between 78% and
82% when calibrated by cell size. **Decision:** a good model of a *different* output. We kept it as a result, not a
product change, because the team needed the original four-bucket output to stay.

**Question 5: for the original output, what was going wrong? (Rounds 8 to 10)** Predicting the *number* and then bucketing
it did no better than each cell's own average (Georgia 2019 bucket accuracy: own average 53.3%, persistence 52.6%,
boosting 52.4%, the old LSTM about 40.6%). A Kalman filter (a smoothing method that separates signal from noise) was the
only addition that moved the number target at all, by about +0.01 skill. Business data on this target did not help.

The key insight came from asking *why* the accuracy looked poor: **models trained to minimize numeric error shrink toward
the middle bucket, so they lose on bucket accuracy even when their errors are as small.** Training a classifier directly
on the four buckets fixed it. In Georgia, with the old label and no publication delay, the classifier beat the best
baseline at all six test years by +2.4 to +6.6 points (average about +4.6), and by +5 to +13 points at the horizon that
does not overlap already-known years.
**Decision:** use a boosted *classifier* for the old four-bucket output, not an LSTM that predicts numbers.

**Question 6: how close to 80% can we get? (Rounds 11 to 15)**

- *Overall accuracy plateaus.* Ordinal classifiers, class-bias tuning, ensembles, stronger regularization and recency
  weights all landed within +/-0.6 points of each other (about 60% on Georgia with the old label and timing).
- *80% exists only selectively.* Rank predictions by the model's confidence and answer only the most confident. With the
  old timing in Georgia, the top 20% were right 84% to 90% of the time. With realistic timing, accuracy stays at or above
  80% for only 19% to 24% of predictions in Georgia and 14% to 19% across the US. At 40% coverage it falls to 66% to 69%.
- *The caveats were large.* The confident set is mostly easy cases (about half are the nearest horizon, and about 45% are
  truly in the "flat" bucket). A confidence threshold chosen on past data did not carry to new years, while answering a
  fixed share (the top 20%) was more stable.
- **Decision:** treat "80% accuracy" as *selective* accuracy: answer the confident predictions, flag the rest. This is a
  product rule, not a more accurate model.

### 4.3 The scoreboard of ideas

Every row was tested against the same held-out years. "Gain" is overall bucket accuracy unless stated.

| Idea | Why we thought it might help | Result | Verdict |
|---|---|---|---|
| Neighbor-county averages | Cover every cell with a confident guess | 99% of cells covered, but accuracy below the cell's own history (2019, nearest horizon: 54% against 61%) | No |
| BEA "early data" (state-industry GDP, county earnings) | One year fresher than county GDP | About +1.1 points, +2 to +6 at the nearest horizon | Yes, small |
| Quarterly state-industry GDP | Nowcast the unpublished year | About +0.5 points | Yes, small |
| A second model that predicts when the first is right | Better confidence ranking | Helped one year, hurt another | No |
| Tuning, CatBoost, soft-vote ensembles | Squeeze the classifier | Within +/-0.5 points | No |
| Regime-aware answering | Be pickier in shock years | In 2021 the share answerable at 80% shrinks by about 2 points | Useful rule of thumb |
| Within-year QWI quarterly data | Fresher county-sector signal | About 0 once the quarterly state data is in | No |
| Dropping cells near a bucket cutoff | Cleaner training labels | No gain | No |
| One model per sector | Sector-specific patterns | Worse | No |
| Neural-network output as an input | Combine the two model families | No gain | No |
| Georgia sales tax by county | A fast local indicator | Correlation between -0.19 and +0.11, only 2022 to 2024 usable | No |
| Rebuild BEA's hidden cells | More data in small cells | Not possible: BEA hides cells in pairs, so none can be identified | No |
| Kalman smoothing | Separate signal from noise | About +0.01 skill on the number target | Marginal |
| Conformal prediction intervals | Calibrated uncertainty | Mostly calibrated; large cells slightly under-covered | Useful, not shipped |

### 4.4 Why the headline numbers changed later

Readers will see 53% to 63% in this section and 46% in the next, and wonder if the model got worse. It did not. The
three settings are different:

| Setting | Label | Region | Data timing | Overall accuracy |
|---|---|---|---|---|
| Research, Rounds 10 and 11 | Average of the 3 years **ending** at the target year | Georgia | No publication delay | 53% to 63% |
| Research, Rounds 12 to 15 | Same | Georgia and all US | 2-year delay | 48% to 51% |
| Shipped pipeline today | Average of the 3 years **starting** at the target year | All US | No delay | about 46% |

The old label includes years the model has already seen, which gives the nearest horizon a head start. The newer label
looks only forward, so nothing is known in advance. It is a harder, cleaner task, and the number is lower because of the
task, not the model. **Never compare accuracy across these settings.**

## 5. Going nationwide (Nov 2026)

Around the same time, teammates took the work national and shipped it:

- **A national pipeline** (PRs #18 and #19): public downloads for all 3,118 county areas, a county-year table, training,
  and a precomputed data bundle. The Georgia-only code and data were removed.
- **A redesigned, mobile-friendly website** that zooms to selected counties, with a sector browser and search history.
- **The LSTM, retrained nationally.** Its commit message reports 44.1% test accuracy against 39.4% for the "same as
  lately" baseline, with every scaler fitted on years up to 2018. The label there looks forward, as described above.
- **A survival study (in review at the time of writing).** A teammate's Georgia analysis found that the hand-set
  survival formula ranked counties backwards (rank correlation -0.12), while a county's own past closure rate ranked them
  well (+0.44). A national follow-up reproduced the effect: +0.33 for next-year closures and +0.51 for three-year closures,
  against +0.18 and +0.32 using only the state's rate. We re-ran that backtest and got the same numbers. Whether the
  *combined* ranking improves cannot be tested, because there is no ground truth for "a business like this did well here".

## 6. Boosted trees versus the LSTM (PR #25)

**Question.** The research said a boosted classifier should beat the LSTM. Does it, on the shipped data, once everything
is held equal?

**Design (so the answer could be trusted).**

- *Same cells.* Both models were scored on exactly the same 357,110 test windows, with the team's own scoring code. The
  first LSTM run reproduced the team's 44.1% to the digit, which proved the harness was right.
- *Three LSTM runs,* to measure how much it varies by chance (about 0.15 points).
- *Class weights.* The LSTM trains with class weights, which trade accuracy for balance. An unweighted boosted model could
  look better on accuracy just by favouring the biggest classes, so we reported accuracy and macro-F1 together and ran
  boosting both ways.
- *Model versus features.* Boosting on the LSTM's exact inputs tests the model type. Adding extra features tests the data.
- *Honest timing.* We repeated everything with each input delayed by its real publication lag (BEA GDP two years,
  county income and QCEW one year), retraining the LSTM the same way.

**Results** (four-bucket accuracy; the LSTM is the mean of 3 runs):

| | Original timing | Honest timing |
|---|---|---|
| "Same as lately" baseline | 39.4% | 39.6% |
| Each cell's most common past bucket | 43.8% | 43.4% |
| LSTM | 44.0% (+/-0.14) | 43.4% (+/-0.16) |
| Boosting on the LSTM's inputs, class-weighted | 44.7% | 44.0% |
| Boosting on the LSTM's inputs, unweighted | 45.8% | 45.1% |
| **Boosting + each cell's history, unweighted (shipped)** | **46.2%** | **45.7%** |
| The same, 20% most confident predictions | 73.0% | 71.5% |

**What we learned**

1. **Boosting beats the LSTM, by a small margin.** With class weights held equal it leads by about 0.6 points, which is
   about five times the LSTM's run-to-run spread, and resampling counties on identical cells put the gap at +0.4 to +0.7
   points. The unweighted +1.7 was partly an artifact of the class-weight trade-off.
2. **Extra data barely helped.** My extra features (peer means, trailing averages, Kalman) and BDS business data added
   about 0.6 points in total. The models are limited by the data, not by the algorithm.
3. **The decisive new input was each cell's own history.** We had been comparing against "same as lately" (39.4%), a weak
   baseline. A stronger one, "predict the cell's most common past bucket", scores 43.8%, which is where the LSTM sits. The
   LSTM's apparent edge was mostly that it memorizes each cell's history. Giving the boosted model that history directly
   moved it to 46.2%.
4. **The ranking did not clearly improve.** Within a sector, the app depends on how well the forecast orders counties. A
   trivial "long-run average" ordering already scores 0.111 on that measure, against 0.119 to 0.125 for the LSTM and
   0.115 to 0.130 for boosting. Neither model adds much beyond a cell's own history.

**Decision.** Replace the LSTM with boosted trees plus cell history, because it is a little more accurate, trains in under
a minute instead of about 15, and lets us drop the heavy `torch` dependency and the macOS-only CI runner. We kept the
shipped model deliberately simple: the extra features and BDS data were left out because they added little.

**How we made sure nothing broke.** A retrained model gives test probabilities identical to the experiment (difference
0.0). Every training input row equals the matching inference row. We broke the leak guards on purpose twice to confirm the
tests fail. The whole suite also passes in a fresh install without `torch`. The forecast file changed, and the tiers moved
a little (for one example business, "Cautious Expand" fell from 23,088 to 19,703 series and "Watch" rose from 35,012 to
38,505), because the boosted probabilities follow the real base rates while the LSTM's were skewed by class weights.

## 7. Cleaning up, and mistakes we caught

After the swap, a dead-code scan found about 1,350 lines nothing used (PR #27): the research building blocks from late
October (a BEA data panel, a Kalman feature, cell features and a rolling backtest), old experiment switches in the data
code, and a few unused helpers. The old backtest scored the old backward-looking label, so it would have been misleading
once the product moved to the forward-looking one. We kept the history in git and removed the code.

Mistakes we made and fixed along the way, because they teach as much as the results:

- A scan flagged `@types/leaflet` and a state-lookup file as unused. The website build failed without them, and we
  restored both before merging. Dead-code scans need a build to confirm them.
- An early "QWI quarterly data adds half a point" result was really the quarterly state feature that had been switched on
  in the same run. A clean one-feature-at-a-time rerun showed the QWI data added nothing.
- We first described the LSTM as taking about 35 minutes to train. Measured, it was about 14 minutes.
- A cleanup pull request was merged into an old branch after the main one had already merged, so it never reached `main`.
  We reopened it against `main`. Stacked pull requests need their target checked at merge time.

## Principles we ended up with

1. **Fix the yardstick before improving the model.** Check for leaks by changing the future and confirming the past does
   not move.
2. **Compare against the strongest simple baseline,** not the weakest. "Same as lately" flattered every model, and "the
   cell's most common past bucket" told the truth.
3. **Test with the data timing the product will really have.** Publication delays are part of the problem.
4. **Measure the ceiling before spending effort.** A hindsight test showed how little noise-free signal exists.
5. **Train for the metric you report.** Predicting numbers and then bucketing them lost to training on the buckets.
6. **Believe small gains only with uncertainty attached:** several runs, paired comparisons on identical cells, and a
   stopping rule.
7. **Separate model quality from product rules.** "80% when confident" is a rule about what to answer, not a better model.
8. **Ship the simplest thing that holds up.** Every extra feature has to pay for itself.
9. **Prove refactors with identical outputs,** not with confidence.
10. **Write down what failed.** Most of the reasoning above came from negative results.

## What did not work

For anyone tempted to retry these without a new idea:

- Neural networks (LSTM, GRU, transformer, convolutions, MLP) as better forecasters of the numbers
- The shock-aware correction model
- A graph neural network over neighboring counties
- Synthetic data (mixup, noise, synthetic rows, recession reweighting, partial pooling)
- Neighbor-county averages as a replacement for the cell's own history
- A second model that predicts when the classifier is right
- Dropping labels near a cutoff, one model per sector, stacking, ensembles, tuning, and other boosting libraries
- Business counts (BDS) and quarterly employment data (QWI) as accuracy boosters for the four-bucket output
- Georgia sales tax as a signal
- Rebuilding BEA's suppressed cells

## Open questions and next steps

- **A "low confidence" state in the app.** The 80% result needs the app to decline uncertain predictions. This is a
  frontend and API change that has not been built.
- **Refit on all labeled years.** The shipped model trains only on labels up to 2018, so the metrics describe what ships.
  Refitting on later years for the live bundle is a separate, testable decision.
- **Report honest timing.** The README quotes the no-delay number with a note. Reporting both would set better
  expectations.
- **Review the survival change** (open at the time of writing) and decide on its larger product effects, including a
  minimum county size.
- **Tier cutoffs and the bucket-to-growth mapping.** The tiers were set against the old probabilities, and the step from a
  bucket to an annual revenue growth rate (-5%, +2%, +6%, +12%) is an assumption, not something learned from data. Both are
  worth revisiting.
- **Fix a comment in the code.** The training module describes the bucket cutoffs as "+/-5pp". The values the model
  sees are BEA's percentage-point contributions to county growth (a typical county grows about 1.7% in total, and one
  sector adds something like 0.14 or 0.43 of that), so the real cutoffs are -0.05, 0.05 and 0.20 in those units.
- **New information, not new models.** The research ended with this conclusion. A candidate is quarterly county-by-industry
  wages, which were blocked when we tried; the annual QCEW files the pipeline now downloads are a cheaper first test.
- **Frontend checks in CI.** GitHub Actions only checks Python today.
- **Keep the live site current.** The data bundle is baked into each website build, so merging a new bundle does not
  update the site until it is redeployed.

## Glossary

- **Bucket / class.** One of four growth levels: shrinking, flat, moderate, strong.
- **Contribution.** How many percentage points a sector adds to a county's GDP growth that year (BEA table CAGDP11).
- **Skill.** How much better a model is than predicting a cell's own average (0 = no better, higher is better).
- **Persistence ("same as lately").** Predict the bucket the cell was in most recently.
- **Cell-history baseline.** Predict the bucket the cell has most often been in.
- **Leak.** Using information from the future (or from the test years) during training or fitting.
- **Realistic ("honest") timing.** Letting the model see only data that would really have been published at forecast time.
- **Selective accuracy.** Accuracy on only the most confident share of predictions, with the rest declined.
- **Oracle / ceiling.** A test where the model is told part of the future, to bound how well any forecaster could do.
- **Macro-F1.** Accuracy that gives every class equal weight, so it is not inflated by predicting the common class.

## Where the evidence lives

The detailed record of the research program (about 700 lines of results, the pre-registration, a 9,000-row log of runs
and the experiment code) is kept on a local research branch that was never pushed to this repository. This document is
the public summary of it, and the short bullet version is in [`research-summary.md`](research-summary.md). The code
changes that came out of the research are in the pull requests listed in the timeline, and the exact results for the
shipped model are written by `terra-trends-train` to `boosted_metrics.json`. If you need the underlying experiment files,
ask the maintainers.
