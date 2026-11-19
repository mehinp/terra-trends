/**
 * Loader for the precomputed nationwide bundle built by
 * analysis/terra_trends/pipeline/national_bundle.py (served under /data/).
 *
 *   counties.json  areas, sector/horizon/field names, recent GDP growth
 *   forecasts.bin  float32 [area][sector][horizon][field]
 *   survival.bin   float32 [area][sector][field]  closure record (Census BDS)
 *
 * counties.json also carries `scoring`: every constant the score uses, written by
 * analysis/terra_trends/pipeline/bundle_scoring.py. Nothing is hardcoded here.
 *
 * A NaN marks a missing value.
 */

export type Area = {
    /** 5-digit BEA area code (equals the Census county code for plain counties) */
    fips: string;
    /** "Cherokee, GA" */
    name: string;
    /** state abbreviation, "GA" */
    state: string;
    pop: number | null;
    /** Census county codes drawn on the map for this area */
    members: string[];
    /** real GDP % change for `gdpYears` */
    gdp: (number | null)[];
};

/** [lo, hi] inclusive -> multiplier */
export type RangeTable = [number, number, number][];

export type ScoringSpec = {
    pop_dampen_threshold: number;
    /** Smallest county ranked by default, and the choices offered in the form (people). */
    market_size: { default_min_population: number; options: number[] };
    /** Tier by rank share among scored areas, best first. */
    tiers: { top_share: number; label: string }[];
    survival: {
        base_rates: Record<string, Record<string, number>>;
        default_base_rates: Record<string, number>;
        risk_exponent: Record<string, number>;
        ratio_limits: [number, number];
        probability_limits: [number, number];
        prior_strength: number;
        age_multipliers: RangeTable;
        size_multipliers: RangeTable;
    };
};

export type NationalData = {
    baseYear: number;
    sectors: string[];
    horizons: string[];
    forecastFields: string[];
    survivalFields: string[];
    /** first and last BDS year pooled into the closure record */
    survivalYears: [number, number];
    scoring: ScoringSpec;
    gdpYears: number[];
    areas: Area[];
    forecasts: Float32Array;
    survival: Float32Array;
    /** Census county code -> index into `areas` */
    areaByCensusFips: Map<string, number>;
    /** area code -> index into `areas` */
    areaByFips: Map<string, number>;
};

export type CountiesJson = {
    base_year: number;
    sectors: string[];
    horizons: string[];
    forecast_fields: string[];
    survival_fields?: string[];
    survival_years?: [number, number];
    scoring?: ScoringSpec;
    gdp_years: number[];
    areas: Area[];
};

let loading: Promise<NationalData> | null = null;

async function fetchOk(url: string): Promise<Response> {
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(`Could not load ${url} (${response.status}).`);
    }
    return response;
}

/** Assemble the bundle from its three files (exported so tests can load it from disk). */
export function buildNationalData(
    meta: CountiesJson,
    forecastBuffer: ArrayBuffer,
    survivalBuffer: ArrayBuffer,
): NationalData {
    if (!meta.scoring || !meta.survival_fields || !meta.survival_years) {
        throw new Error("Data bundle has no survival data. Run terra-trends-bundle-survival.");
    }
    const cells = meta.areas.length * meta.sectors.length;
    const forecasts = new Float32Array(forecastBuffer);
    const survival = new Float32Array(survivalBuffer);
    if (
        forecasts.length !== cells * meta.horizons.length * meta.forecast_fields.length ||
        survival.length !== cells * meta.survival_fields.length
    ) {
        throw new Error("Data bundle is inconsistent. Rebuild it with terra-trends-build-bundle.");
    }

    const areaByCensusFips = new Map<string, number>();
    const areaByFips = new Map<string, number>();
    meta.areas.forEach((area, index) => {
        areaByFips.set(area.fips, index);
        for (const member of area.members) areaByCensusFips.set(member, index);
    });

    return {
        baseYear: meta.base_year,
        sectors: meta.sectors,
        horizons: meta.horizons,
        forecastFields: meta.forecast_fields,
        survivalFields: meta.survival_fields,
        survivalYears: meta.survival_years,
        scoring: meta.scoring,
        gdpYears: meta.gdp_years,
        areas: meta.areas,
        forecasts,
        survival,
        areaByCensusFips,
        areaByFips,
    };
}

export function loadNationalData(): Promise<NationalData> {
    if (loading) return loading;
    loading = (async () => {
        const [meta, forecastBuffer, survivalBuffer] = await Promise.all([
            fetchOk("/data/counties.json").then((r) => r.json() as Promise<CountiesJson>),
            fetchOk("/data/forecasts.bin").then((r) => r.arrayBuffer()),
            fetchOk("/data/survival.bin").then((r) => r.arrayBuffer()),
        ]);
        return buildNationalData(meta, forecastBuffer, survivalBuffer);
    })().catch((error) => {
        loading = null; // allow a retry
        throw error;
    });
    return loading;
}

/** Forecast value for an area, or NaN when the model had too little data. */
export function forecastValue(
    data: NationalData,
    area: number,
    sector: number,
    horizon: number,
    field: string,
): number {
    const fields = data.forecastFields.length;
    const index =
        ((area * data.sectors.length + sector) * data.horizons.length + horizon) * fields +
        data.forecastFields.indexOf(field);
    return data.forecasts[index];
}

/** Closure-record value for an area and sector, or NaN when BDS publishes none. */
export function survivalValue(data: NationalData, area: number, sector: number, field: string): number {
    const fields = data.survivalFields.length;
    return data.survival[(area * data.sectors.length + sector) * fields + data.survivalFields.indexOf(field)];
}

export const STATE_NAMES: Record<string, string> = {
    AL: "Alabama", AK: "Alaska", AZ: "Arizona", AR: "Arkansas", CA: "California",
    CO: "Colorado", CT: "Connecticut", DE: "Delaware", DC: "District of Columbia",
    FL: "Florida", GA: "Georgia", HI: "Hawaii", ID: "Idaho", IL: "Illinois",
    IN: "Indiana", IA: "Iowa", KS: "Kansas", KY: "Kentucky", LA: "Louisiana",
    ME: "Maine", MD: "Maryland", MA: "Massachusetts", MI: "Michigan", MN: "Minnesota",
    MS: "Mississippi", MO: "Missouri", MT: "Montana", NE: "Nebraska", NV: "Nevada",
    NH: "New Hampshire", NJ: "New Jersey", NM: "New Mexico", NY: "New York",
    NC: "North Carolina", ND: "North Dakota", OH: "Ohio", OK: "Oklahoma", OR: "Oregon",
    PA: "Pennsylvania", RI: "Rhode Island", SC: "South Carolina", SD: "South Dakota",
    TN: "Tennessee", TX: "Texas", UT: "Utah", VT: "Vermont", VA: "Virginia",
    WA: "Washington", WV: "West Virginia", WI: "Wisconsin", WY: "Wyoming",
};
