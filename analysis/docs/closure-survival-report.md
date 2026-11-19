# Technical report: survival from closure records, and one scoring path

Aaditya Mittal, November 2026. Branch `feat/bds-survival-scoring`.

## Context and main question

Terra Trends ranks every US county for a business by multiplying two numbers:

**Forecast growth × survival probability**

Felix's report showed that our survival number was the weak half. The formula was written by hand, and when he tested it against real closures in Georgia it ranked counties backwards. He also found the best replacement: a county's own past closure rate, from the Census Business Dynamics Statistics (BDS).

Two things were still open after his report:

1. His tests were Georgia-only, but Mannan's model now covers all 3,118 US county areas. Does the closure rate still work nationally, and how do we turn it into a survival probability?
2. The fix was not in the product. The website and the API still use the hand-set formula. The scoring rules also exist twice, once in Python and once in TypeScript. Mehin's nationwide pipeline change (PR #19) made the two give the same answers, but they are still two copies that have to be kept in sync by hand.

This work answers both. It builds on Felix's BDS code and does not change the growth model.

### How this fits with the latest main

This branch was started before PRs #19 to #22 merged and has been merged up to them. Two things to know:

- **PR #19 removed the BDS code** along with the other Georgia-scoped research code. This work needs the BDS loader, so it brings back a trimmed `data_prep/bds.py` (only the county x sector table, now for all states) and carries over the one ranking metric it uses from Felix's `survival_fit.py`. The rest of the removed research code stays removed.
- **PR #19's score engine is kept as the entry point** (`score_engine.py`, `load_bundle`, `predict`, the CLI). The scoring arithmetic behind it now lives in `bundle_scoring.py`, and the hand-set `survival_probability` in `models/survival.py` is no longer called by the scorer.
- The panel and form changes are fitted into the redesigned sidebar from PRs #20 to #22.

## The new survival score

For each county and sector we compute one number, the **closure ratio**:

> closure ratio = how often the sector's establishments closed in this county ÷ how often they closed nationally

A ratio of 0.7 means businesses in that sector close 30% less often there than in the country as a whole.

We then take the national survival rate for the sector (the BLS figure we already used, for example 54% of new retail firms survive 3 years) and adjust it by the ratio. A county with a higher ratio gets a lower survival probability, and a county with a ratio of 1 gets exactly the national rate. Business age and size are applied afterwards, as before.

Two details matter:

- **Small counties.** A county with 20 shops and 1 closure tells us little. Each county's rate is pulled toward the national rate, and the pull is stronger the fewer establishments it has.
- **No record.** If BDS publishes nothing for a county and sector, we use the national rate unchanged. Government is not in BDS at all, so it always uses the national rate.

## Does it work nationally?

I replayed the score at past decision years, using only data that was public at the time (BDS is published about two years late), and compared it with what actually happened next. The metric is the same one Felix used, rank correlation: +1 means we ordered counties perfectly, 0 is random, −1 is backwards.

To keep the test honest, the two settings (how hard to pull small counties, and how many years of history to use) were chosen on decision years 2012–2014. The results below are from 2015–2020, which played no part in those choices.

| Closures over | Closure record | Reference: the state's rate only |
|---|---|---|
| 1 year | +0.33 | +0.18 |
| 3 years | +0.51 | +0.32 |

The result was stable: every single year from 2015 to 2020 scored between +0.49 and +0.53 on 3-year closures.

**To give a specific example: over three years, the fifth of counties rated riskiest lost about 32% of their establishments, compared with about 24% in the fifth rated safest.**

Felix's Georgia numbers for comparison: the hand-set formula scored −0.12 and the past closure rate +0.44 on 3-year closures. The national result is in the same range, slightly higher.

### Is the probability itself right, not only the ranking?

Felix flagged this as an open step. I split counties into five groups by predicted risk and compared the predicted closure share with the actual one over 3 years:

| Group | Predicted | Actual |
|---|---|---|
| Safest fifth | 21.7% | 21.7% |
| 2 | 25.7% | 25.3% |
| 3 | 27.9% | 27.6% |
| 4 | 30.4% | 30.1% |
| Riskiest fifth | 33.0% | 33.2% |

The predicted and actual numbers match closely, so the relative risk between counties is well calibrated.

## One scoring path

Before, every constant (survival rates, age and size tables, tier cutoffs) was typed out twice, in `survival.py` and in `scoreEngine.ts`. Now:

- The rules and constants live in one Python file, `pipeline/bundle_scoring.py`.
- They are written into the data bundle the website already loads (`counties.json`), next to a new file with the closure records (`survival.bin`).
- The browser code holds no constants. It reads them from the bundle.
- The Python API and the `terra-trends-score` command read the same bundle and constants.
- A file of expected scores (`score_parity.json`) is checked by both the Python tests and a new frontend test. If someone changes one side and not the other, a test fails.

## Minimum market size

The first version of this work had a problem. Tiny counties with very low closure rates took the top spots: for retail over 3 years, #1 in the country was Kusilvak Census Area, Alaska, with 7,946 people and 27 retail establishments. The backtest says its low closure rate is real, but it is not somewhere we would tell a business to expand. A recommendation has to be a market a business could actually enter.

So each search now has a **minimum market size**: the smallest county, by population, that gets ranked.

- The default is **25,000 people**. The form offers Any size, 10,000+, 25,000+, 50,000+, 100,000+ and 250,000+.
- Counties under the minimum are still scored, and you can still open them and see their numbers. They are marked "Not ranked", get no tier, and are listed after the ranked counties.
- The 0-100 score and the tiers are computed from ranked counties only, so a tiny county cannot stretch the scale or push real markets down a tier.
- The API takes the same setting as an optional `min_population` field, and the command line as `--min-population`. Leaving it out uses the default, and 0 ranks every county.

What it does to the retail ranking (3-year horizon):

| Minimum | Counties ranked | Top county |
|---|---|---|
| Any size | 3,108 | Kusilvak Census Area, AK (7,946 people) |
| 10,000+ | 2,384 | Mercer, OH (42,648) |
| 25,000+ (default) | 1,612 | Mercer, OH (42,648) |
| 50,000+ | 1,010 | Darke, OH (51,462) |
| 100,000+ | 628 | Cass, ND (200,945) |
| 250,000+ | 290 | Erie, PA (267,750) |

The 25,000 default is a judgment call, not a fitted number. It removes the counties that are clearly too small while keeping about half of all counties in the ranking. Population is a simple stand-in for market size; the number of establishments in the sector, or local spending, would be sharper measures and are possible follow-ups.

The county profile's "best sectors" list ranks a county's own sectors against every county regardless of size, so small counties still get a useful profile.

## What changed on the website

- **"Why this score" panel.** Under the sector outlook bar, a selected county now shows its survival number in three steps: national baseline, this county (with its closure rate against the national rate), and your business. It lists the data sources. This is a first answer to Felix's point that users cannot see where our numbers come from.
- **Minimum market size.** A new choice in the form, described above. The results header shows the setting, and a county under it shows "Not ranked" with the reason.
- **Tier labels.** The #1 county in the country could be labelled "Cautious Expand" because tiers used fixed cutoffs. Tiers now follow rank among the ranked counties: top 10% Strong Expand, next 20% Cautious Expand, next 40% Watch, the rest Avoid.
- **Form validation.** A blank form was accepted as zeros. Blank and invalid fields are now rejected with a message.
- **Smaller fixes.** The GDP chart labels every year, and the 5-year horizon says that years 4 and 5 repeat year 3.

## What to be careful about

- **Rankings changed a lot.** Mid-sized counties with low closure rates now lead: for retail over 3 years the top five are Mercer OH, Darke OH, Stark ND, Ohio WV and Harrison WV. I have not compared the new ranking with the old one county by county, so how far individual counties moved is not measured. It is worth a look before it goes live.
- **The 25,000 default hides about half of all counties** from the ranking unless the user lowers it. They stay visible on the map and in search.
- **All ages, not only newcomers.** BDS reports closures by county and sector for establishments of every age. A county where long-established shops rarely close is not guaranteed to be kind to a new arrival. BDS does not publish county × sector × age, so this cannot be fixed with this data alone.
- **The "backwards" result is still Georgia-only.** I could not re-test the old formula nationally, because that needs historical national QCEW data we have not downloaded. The national comparison here is against the state's closure rate.
- **5-year horizon.** There are too few 5-year outcomes after the validation years to calibrate it separately, so it reuses the 3-year setting.
- **Age and size adjustments** are still the original hand-set tables and have not been tested against outcomes.
- **The API response gained fields** (`base_survival`, `county_survival`, `closure_ratio`, `closure_rate`, `sector_closure_rate`, `establishments`). Existing fields are unchanged in name, but `survival_prob`, `score`, `rank` and `tier` take new values.
- **`signals.bin` and `survival_probability`** (the five hand-set signals) are no longer used by the scorer. They are left in place so removing them can be its own decision.
- **Tier cutoffs and the market-size default are my choices** (10% / 20% / 40% / 30%, and 25,000 people). Each is one line to change in `bundle_scoring.py`.

## How to check it

From `analysis/`:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests   # 105 tests
uv run --locked terra-trends-backtest-closure          # reproduces the tables above (downloads BDS once, ~275 MB)
uv run --locked terra-trends-score --sector "Retail trade"
uv run --locked terra-trends-score --sector "Retail trade" --min-population 0   # rank every county
```

From `frontend/`:

```bash
npm install
npm test        # browser scores match the Python scorer
npm run dev     # open http://localhost:5173, run a ranking, click a county
```

## Next steps

- **A sharper market-size measure.** Population is a stand-in. Establishments in the sector, or local income and spending, would say more about whether a market can support a new business.
- **Newcomer survival.** Felix's metro-level newcomer test could be extended nationally to check whether the all-age record misleads for new businesses.
- **Fit the age and size adjustments** to BDS, which does publish closures by establishment age.
- **Run the frontend test in CI.** Only the Python half of the parity check runs there today.
- **Growth model.** The research summary's boosted bucket classifier with confidence is the next accuracy gain, and its confidence value could feed the same panel.
- **Google Places on the hosted site.** The Businesses tab still only works under the local dev server with a key.
