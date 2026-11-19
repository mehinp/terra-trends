export type BusinessPlace = {
    placeId: string;
    name: string;
    address: string;
    rating: number | null;
    totalRatings: number;
    priceLevel: number | null;
    types: string[];
};

export type FetchBusinessesRequest = {
    countyName: string;
    stateId: string;
    businessType: string;
    radiusMeters?: number;
};

export type FetchBusinessesSuccess = {
    businesses: BusinessPlace[];
};

export type FetchBusinessesError = {
    error: string;
};

export type InferenceRequest = {
    sector: string;
    revenue: number;
    employee_count: number;
    founding_year: number;
    horizon: "1y" | "3y" | "5y";
    /**
     * Smallest county ranked, in people. Smaller counties are scored but not
     * ranked. Omitted: the bundle's default. 0: rank every county.
     */
    min_population?: number;
};

export type RankedCounty = {
    rank: number;
    id: number;
    /** 5-digit BEA area code (Census county code for plain counties) */
    fips: string;
    /** state abbreviation, e.g. "GA" */
    state: string;
    /** "Cherokee, GA" */
    county: string;
    population: number;
    score: number;
    tier: string;
    survival_prob: number;
    revenue_score: number;
    projected_revenue: number;
    sector_growth_pct: number;
    annual_growth_rate: number;
    economic_adjustment: number;
    p_shrinking: number;
    p_flat: number;
    p_moderate: number;
    p_strong: number;
    /** national share of new firms in the sector alive after the horizon (BLS) */
    base_survival: number;
    /** survival for this county and sector, before the business's age and size */
    county_survival: number;
    /** county-sector closure risk relative to the sector nationally; null = no record */
    closure_ratio: number | null;
    /** county-sector yearly closure rate (small counties pulled toward the national rate) */
    closure_rate: number | null;
    /** the sector's national yearly closure rate */
    sector_closure_rate: number | null;
    /** establishments of the sector in the county, latest Census BDS year */
    establishments: number | null;
    /** "ok" = ranked; "excluded" = under the minimum market size; "error" = no forecast */
    status: string;
    notes: string;
};