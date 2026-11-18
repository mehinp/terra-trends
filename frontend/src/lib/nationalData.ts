/**
 * Loader for the precomputed nationwide bundle built by
 * analysis/terra_trends/pipeline/national_bundle.py (served under /data/).
 *
 *   counties.json  areas, sector/horizon/field names, recent GDP growth
 *   forecasts.bin  float32 [area][sector][horizon][field]
 *   signals.bin    float32 [area][sector][signal]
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

export type NationalData = {
    baseYear: number;
    sectors: string[];
    horizons: string[];
    forecastFields: string[];
    signalFields: string[];
    gdpYears: number[];
    areas: Area[];
    forecasts: Float32Array;
    signals: Float32Array;
    /** Census county code -> index into `areas` */
    areaByCensusFips: Map<string, number>;
    /** area code -> index into `areas` */
    areaByFips: Map<string, number>;
};

type CountiesJson = {
    base_year: number;
    sectors: string[];
    horizons: string[];
    forecast_fields: string[];
    signal_fields: string[];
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

export function loadNationalData(): Promise<NationalData> {
    if (loading) return loading;
    loading = (async () => {
        const [meta, forecastBuffer, signalBuffer] = await Promise.all([
            fetchOk("/data/counties.json").then((r) => r.json() as Promise<CountiesJson>),
            fetchOk("/data/forecasts.bin").then((r) => r.arrayBuffer()),
            fetchOk("/data/signals.bin").then((r) => r.arrayBuffer()),
        ]);

        const expectedForecasts =
            meta.areas.length * meta.sectors.length * meta.horizons.length * meta.forecast_fields.length;
        const expectedSignals = meta.areas.length * meta.sectors.length * meta.signal_fields.length;
        const forecasts = new Float32Array(forecastBuffer);
        const signals = new Float32Array(signalBuffer);
        if (forecasts.length !== expectedForecasts || signals.length !== expectedSignals) {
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
            signalFields: meta.signal_fields,
            gdpYears: meta.gdp_years,
            areas: meta.areas,
            forecasts,
            signals,
            areaByCensusFips,
            areaByFips,
        };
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

export function signalValue(data: NationalData, area: number, sector: number, field: string): number {
    const fields = data.signalFields.length;
    return data.signals[(area * data.sectors.length + sector) * fields + data.signalFields.indexOf(field)];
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
