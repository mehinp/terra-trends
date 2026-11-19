/**
 * Scores every area in the browser from the precomputed data bundle.
 *
 * This file holds no model constants. Base survival rates, the age and size
 * tables, risk exponents and tier cutoffs all come from `scoring` in
 * counties.json, written by analysis/terra_trends/pipeline/bundle_scoring.py.
 * `scoreAreas` applies the same arithmetic as `score_bundle` there, and
 * scoreEngine.test.ts checks both against analysis/data/bundle/score_parity.json.
 * Change the rules in Python, rebuild the bundle, and both sides follow.
 *
 *   score = min-max(growth multiplier x survival probability), 0-100
 *
 * Counties under the request's minimum market size (`min_population`, default
 * from the bundle) are scored but not ranked: status "excluded", no tier, and
 * they do not set the 0-100 scale.
 *
 * Survival is the sector's national survival curve (BLS) bent by how often the
 * sector's establishments have actually closed in that county (Census BDS),
 * then shifted for the business's own age and size.
 */

import type { InferenceRequest, RankedCounty } from "@/types/businesses";
import {
    forecastValue,
    loadNationalData,
    survivalValue,
    type NationalData,
    type RangeTable,
} from "@/lib/nationalData";

function rangeMultiplier(value: number, table: RangeTable): number {
    for (const [lo, hi, mult] of table) {
        if (value >= lo && value <= hi) return mult;
    }
    return 1.0;
}

function clip(v: number, lo: number, hi: number): number {
    return Math.max(lo, Math.min(hi, v));
}

const round = (v: number, digits: number) => {
    const f = 10 ** digits;
    return Math.floor(v * f + 0.5) / f;
};

const orNull = (v: number) => (Number.isNaN(v) ? null : v);

export function scoreAreas(
    data: NationalData,
    request: InferenceRequest,
    currentYear: number = new Date().getFullYear(),
): RankedCounty[] {
    const { sector, revenue, employee_count, founding_year, horizon } = request;
    const sectorIndex = data.sectors.indexOf(sector);
    const horizonIndex = data.horizons.indexOf(horizon);
    if (sectorIndex < 0 || horizonIndex < 0) {
        throw new Error(`Unsupported sector or horizon: ${sector} / ${horizon}.`);
    }
    const spec = data.scoring.survival;
    const minPopulation = request.min_population ?? data.scoring.market_size.default_min_population;
    if (minPopulation < 0) throw new Error("min_population cannot be negative.");
    const businessAge = Math.max(0, currentYear - founding_year);

    const rates = spec.base_rates[sector] ?? spec.default_base_rates;
    const base = rates[horizon] ?? spec.default_base_rates[horizon];
    const exponent = spec.risk_exponent[horizon];
    const [ratioLo, ratioHi] = spec.ratio_limits;
    const [probLo, probHi] = spec.probability_limits;
    const shift =
        Math.log(rangeMultiplier(businessAge, spec.age_multipliers)) +
        Math.log(rangeMultiplier(employee_count, spec.size_multipliers));

    const f = (area: number, field: string) =>
        forecastValue(data, area, sectorIndex, horizonIndex, field);
    const s = (area: number, field: string) => survivalValue(data, area, sectorIndex, field);

    type Scored = RankedCounty & { expected_val: number; index: number };
    const results: Scored[] = [];

    data.areas.forEach((area, index) => {
        const pop = area.pop;
        const head = {
            rank: 0,
            id: index + 1,
            fips: area.fips,
            state: area.state,
            county: area.name,
            population: pop ? Math.round(pop) : 0,
            index,
        };

        const compound = f(index, "compound_multiplier");
        if (Number.isNaN(compound)) {
            results.push({
                ...head,
                score: 0, expected_val: NaN, tier: "",
                survival_prob: 0, revenue_score: 0, projected_revenue: 0,
                sector_growth_pct: 0, annual_growth_rate: 0, economic_adjustment: 0,
                p_shrinking: 0, p_flat: 0, p_moderate: 0, p_strong: 0,
                base_survival: base, county_survival: 0,
                closure_ratio: null, closure_rate: null,
                sector_closure_rate: null, establishments: null,
                status: "error",
                notes: `No forecast for (${area.name}, ${sector}, ${horizon})`,
            });
            return;
        }

        // National curve bent by the county's relative closure risk; no record = national curve.
        const rawRatio = s(index, "closure_ratio");
        const ratio = clip(Number.isNaN(rawRatio) ? 1.0 : rawRatio, ratioLo, ratioHi);
        const countySurvival = base ** (ratio ** exponent);
        const logit = Math.log(countySurvival / (1.0 - countySurvival)) + shift;
        const survival = clip(1.0 / (1.0 + Math.exp(-logit)), probLo, probHi);

        results.push({
            ...head,
            score:              0,   // filled after normalisation
            expected_val:       compound * survival,
            tier:               "",  // filled after ranking
            survival_prob:      round(survival, 4),
            revenue_score:      round(f(index, "revenue_score"), 4),
            projected_revenue:  revenue > 0 ? round(revenue * compound, 2) : 0,
            sector_growth_pct:  round(f(index, "total_growth") * 100, 2),
            annual_growth_rate: round(f(index, "annual_growth_rate") * 100, 2),
            economic_adjustment:round(f(index, "economic_adjustment"), 3),
            p_shrinking:        round(f(index, "p_shrinking"), 3),
            p_flat:             round(f(index, "p_flat"), 3),
            p_moderate:         round(f(index, "p_moderate"), 3),
            p_strong:           round(f(index, "p_strong"), 3),
            base_survival:      base,
            county_survival:    round(countySurvival, 4),
            closure_ratio:      orNull(rawRatio),
            closure_rate:       orNull(s(index, "closure_rate")),
            sector_closure_rate:orNull(s(index, "sector_closure_rate")),
            establishments:     orNull(s(index, "establishments")),
            status:             (pop ?? 0) >= minPopulation ? "ok" : "excluded",
            notes:              (pop ?? 0) < minPopulation ? "below_min_population"
                              : pop !== null && pop < data.scoring.pop_dampen_threshold ? "pop_dampened" : "",
        });
    });

    // Normalise expected value -> score [0, 100] across the ranked areas only.
    const ok = results.filter((r) => r.status === "ok");
    let evMax = -Infinity, evMin = Infinity;
    for (const r of ok) {
        if (r.expected_val > evMax) evMax = r.expected_val;
        if (r.expected_val < evMin) evMin = r.expected_val;
    }
    const evRange = evMax > evMin ? evMax - evMin : 1.0;
    for (const r of ok) {
        r.score = round(((r.expected_val - evMin) / evRange) * 100, 2);
    }

    // Ranked areas best first, then areas under the minimum market size (best first),
    // then areas with no forecast; ties keep bundle order.
    const group = (r: Scored) => (r.status === "ok" ? 0 : r.status === "excluded" ? 1 : 2);
    const value = (r: Scored) => (r.status === "error" ? 0 : r.expected_val);
    results.sort((a, b) => group(a) - group(b) || value(b) - value(a) || a.index - b.index);

    // Tier by the share of ranked areas ahead, so rank 1 is always the top tier.
    const tiers = data.scoring.tiers;
    results.forEach((r, i) => {
        r.rank = i + 1;
        if (r.status !== "ok") return;
        const ahead = i / ok.length;
        r.tier = (tiers.find((t) => ahead < t.top_share) ?? tiers[tiers.length - 1]).label;
    });

    return results.map((scored) => {
        const row: Partial<Scored> = { ...scored };
        delete row.expected_val;
        delete row.index;
        return row as RankedCounty;
    });
}

export async function scoreAllCounties(request: InferenceRequest): Promise<RankedCounty[]> {
    return scoreAreas(await loadNationalData(), request);
}
