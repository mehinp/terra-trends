/**
 * Client-side twin of analysis/terra_trends/pipeline/score_engine.py (rank all areas)
 * and analysis/terra_trends/models/survival.py (survival model); keep them in sync.
 *
 * The county signals the survival model needs (employment trend, wage and
 * income ratios, saturation, volatility) are precomputed per area and sector
 * in the data bundle, so scoring is a lookup plus arithmetic.
 */

import type { InferenceRequest, RankedCounty } from "@/types/businesses";
import { forecastValue, loadNationalData, signalValue, type NationalData } from "@/lib/nationalData";

// ---------------------------------------------------------------------------
// Constants (mirrors Python constants)
// ---------------------------------------------------------------------------

const POP_DAMPEN_THRESHOLD = 40_000;

// BLS BED National Survival Rates — P(firm alive at year X | founded at year 0)
// Source: BLS Table 7, cohorts 2000-2019 average
const SURVIVAL_RATES: Record<string, Record<string, number>> = {
    "Accommodation and food services":                                          { "1y": 0.79, "3y": 0.54, "5y": 0.41 },
    "Administrative and support and waste management and remediation services": { "1y": 0.81, "3y": 0.57, "5y": 0.44 },
    "Agriculture, forestry, fishing and hunting":                               { "1y": 0.85, "3y": 0.65, "5y": 0.53 },
    "Arts, entertainment, and recreation":                                      { "1y": 0.80, "3y": 0.55, "5y": 0.42 },
    "Construction":                                                             { "1y": 0.80, "3y": 0.55, "5y": 0.42 },
    "Durable goods manufacturing":                                              { "1y": 0.83, "3y": 0.61, "5y": 0.49 },
    "Educational services":                                                     { "1y": 0.84, "3y": 0.63, "5y": 0.51 },
    "Finance and insurance":                                                    { "1y": 0.84, "3y": 0.63, "5y": 0.50 },
    "Government and government enterprises":                                    { "1y": 0.95, "3y": 0.88, "5y": 0.82 },
    "Health care and social assistance":                                        { "1y": 0.85, "3y": 0.65, "5y": 0.53 },
    "Information":                                                              { "1y": 0.79, "3y": 0.53, "5y": 0.40 },
    "Natural resources and mining":                                             { "1y": 0.83, "3y": 0.61, "5y": 0.48 },
    "Nondurable goods manufacturing":                                           { "1y": 0.82, "3y": 0.59, "5y": 0.47 },
    "Other services (except government and government enterprises)":            { "1y": 0.81, "3y": 0.57, "5y": 0.44 },
    "Private industries":                                                       { "1y": 0.81, "3y": 0.57, "5y": 0.44 },
    "Professional and business services":                                       { "1y": 0.82, "3y": 0.59, "5y": 0.47 },
    "Real estate and rental and leasing":                                       { "1y": 0.82, "3y": 0.60, "5y": 0.47 },
    "Retail trade":                                                             { "1y": 0.79, "3y": 0.54, "5y": 0.41 },
    "Transportation and warehousing":                                           { "1y": 0.81, "3y": 0.57, "5y": 0.44 },
    "Utilities":                                                                { "1y": 0.88, "3y": 0.71, "5y": 0.59 },
    "Wholesale trade":                                                          { "1y": 0.82, "3y": 0.60, "5y": 0.48 },
};
const DEFAULT_SURVIVAL: Record<string, number> = { "1y": 0.81, "3y": 0.57, "5y": 0.44 };

// [lo, hi] inclusive -> multiplier
const AGE_MULTIPLIERS: [[number, number], number][] = [
    [[0,   1],   1.00],
    [[2,   3],   1.08],
    [[4,   5],   1.14],
    [[6,  10],   1.20],
    [[11, 20],   1.28],
    [[21, 999],  1.35],
];

const SIZE_MULTIPLIERS: [[number, number], number][] = [
    [[1,    4],    0.90],
    [[5,   19],    1.00],
    [[20,  49],    1.08],
    [[50,  99],    1.14],
    [[100, 249],   1.20],
    [[250, 999],   1.26],
    [[1000, 99999],1.32],
];


// ---------------------------------------------------------------------------
// Signal multipliers (mirror analysis/terra_trends/models/survival.py)
// ---------------------------------------------------------------------------

function getRangeMultiplier(value: number, table: [[number, number], number][]): number {
    for (const [[lo, hi], mult] of table) {
        if (value >= lo && value <= hi) return mult;
    }
    return 1.0;
}

function clip(v: number, lo: number, hi: number): number {
    return Math.max(lo, Math.min(hi, v));
}

const missing = (v: number) => Number.isNaN(v);

function empTrendMult(v: number): number {
    if (missing(v)) return 1.0;
    return clip(1.0 + v * 1.67, 0.80, 1.25);
}

function wageHealthMult(v: number): number {
    if (missing(v) || v <= 0) return 1.0;
    return clip(v ** 0.20, 0.90, 1.15);
}

function incomeMult(v: number): number {
    if (missing(v) || v <= 0) return 1.0;
    return clip(v ** 0.25, 0.88, 1.18);
}

function saturationMult(v: number): number {
    if (missing(v) || v <= 0) return 1.0;
    return clip(1.0 + (1.0 - v) * 0.08, 0.92, 1.08);
}

function volatilityMult(v: number): number {
    if (missing(v)) return 1.0;
    const penalty = Math.max(0, (v - 0.09) * 0.50);
    return clip(1.0 - penalty, 0.85, 1.00);
}

// ---------------------------------------------------------------------------
// Survival probability (mirrors SurvivalModel.compute)
// ---------------------------------------------------------------------------

function computeSurvivalProbability(
    data: NationalData,
    area: number,
    sectorIndex: number,
    businessAgeYears: number,
    employeeCount: number,
    horizon: string,
): number {
    const sector = data.sectors[sectorIndex];
    const rates = SURVIVAL_RATES[sector] ?? DEFAULT_SURVIVAL;
    const base  = rates[horizon] ?? DEFAULT_SURVIVAL[horizon];

    const ageMult  = getRangeMultiplier(businessAgeYears, AGE_MULTIPLIERS);
    const sizeMult = getRangeMultiplier(employeeCount, SIZE_MULTIPLIERS);

    const empTrendM = empTrendMult(signalValue(data, area, sectorIndex, "emp_trend_3yr"));
    const wageM     = wageHealthMult(signalValue(data, area, sectorIndex, "wage_ratio"));
    const incomeM   = incomeMult(signalValue(data, area, sectorIndex, "pci_ratio"));
    const satM      = saturationMult(signalValue(data, area, sectorIndex, "saturation_ratio"));
    const volM      = volatilityMult(signalValue(data, area, sectorIndex, "emp_volatility"));

    // Combine in logit space so no combination can exceed 1.0.
    const logitBase = Math.log(base / (1.0 - base));
    const logitAdj  = Math.log(ageMult) + Math.log(sizeMult) + Math.log(empTrendM)
                    + Math.log(wageM)   + Math.log(incomeM)  + Math.log(satM) + Math.log(volM);

    const adjusted = 1.0 / (1.0 + Math.exp(-(logitBase + logitAdj)));
    return clip(adjusted, 0.01, 0.98);
}

// ---------------------------------------------------------------------------
// Public API — mirrors score_engine.score_all_counties
// ---------------------------------------------------------------------------

const round = (v: number, digits: number) => {
    const f = 10 ** digits;
    return Math.round(v * f) / f;
};

export async function scoreAllCounties(request: InferenceRequest): Promise<RankedCounty[]> {
    const { sector, revenue, employee_count, founding_year, horizon } = request;
    const businessAge = Math.max(0, new Date().getFullYear() - founding_year);

    const data = await loadNationalData();
    const sectorIndex = data.sectors.indexOf(sector);
    const horizonIndex = data.horizons.indexOf(horizon);
    if (sectorIndex < 0 || horizonIndex < 0) {
        throw new Error(`Unsupported sector or horizon: ${sector} / ${horizon}.`);
    }
    const f = (area: number, field: string) =>
        forecastValue(data, area, sectorIndex, horizonIndex, field);

    type Partial = RankedCounty & { expected_val: number };
    const results: Partial[] = [];

    data.areas.forEach((area, index) => {
        const pop = area.pop;
        const base = {
            rank: 0,
            id: index + 1,
            fips: area.fips,
            state: area.state,
            county: area.name,
            population: pop ? Math.round(pop) : 0,
        };

        const compound = f(index, "compound_multiplier");
        if (Number.isNaN(compound)) {
            results.push({
                ...base,
                score: 0, expected_val: 0, tier: "",
                survival_prob: 0, revenue_score: 0, projected_revenue: 0,
                sector_growth_pct: 0, annual_growth_rate: 0, economic_adjustment: 0,
                p_shrinking: 0, p_flat: 0, p_moderate: 0, p_strong: 0,
                status: "error",
                notes: `No forecast for (${area.name}, ${sector}, ${horizon})`,
            });
            return;
        }

        const pSurvival = computeSurvivalProbability(
            data, index, sectorIndex, businessAge, employee_count, horizon,
        );
        results.push({
            ...base,
            score:              0,          // filled after normalisation
            expected_val:       compound * pSurvival,
            tier:               "",         // filled after normalisation
            survival_prob:      round(pSurvival, 4),
            revenue_score:      round(f(index, "revenue_score"), 4),
            projected_revenue:  revenue > 0 ? round(revenue * compound, 2) : 0,
            sector_growth_pct:  round(f(index, "total_growth") * 100, 2),
            annual_growth_rate: round(f(index, "annual_growth_rate") * 100, 2),
            economic_adjustment:round(f(index, "economic_adjustment"), 3),
            p_shrinking:        round(f(index, "p_shrinking"), 3),
            p_flat:             round(f(index, "p_flat"), 3),
            p_moderate:         round(f(index, "p_moderate"), 3),
            p_strong:           round(f(index, "p_strong"), 3),
            status:             "ok",
            notes:              pop !== null && pop < POP_DAMPEN_THRESHOLD ? "pop_dampened" : "",
        });
    });

    // Normalise expected_val -> score [0, 100] across all ranked areas
    const okResults = results.filter(r => r.status === "ok");
    let evMax = -Infinity, evMin = Infinity;
    for (const r of okResults) {
        if (r.expected_val > evMax) evMax = r.expected_val;
        if (r.expected_val < evMin) evMin = r.expected_val;
    }
    const evRange = evMax > evMin ? evMax - evMin : 1.0;

    for (const r of okResults) {
        r.score = round((r.expected_val - evMin) / evRange * 100, 2);
    }
    for (const r of results) {
        const ev = r.expected_val;
        r.tier = r.status !== "ok" ? ""
               : ev >= 0.9 ? "Strong Expand"
               : ev >= 0.7 ? "Cautious Expand"
               : ev >= 0.5 ? "Watch"
               : "Avoid";
    }

    // Sort descending, assign ranks (areas with no forecast sort last)
    results.sort((a, b) =>
        Number(a.status !== "ok") - Number(b.status !== "ok") || b.score - a.score);
    results.forEach((r, i) => { r.rank = i + 1; });

    return results.map(({ expected_val: _ev, ...rest }) => rest as RankedCounty);
}
