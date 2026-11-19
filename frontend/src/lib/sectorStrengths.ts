import type { InferenceRequest } from "@/types/businesses";
import { loadNationalData } from "@/lib/nationalData";
import { scoreAllCounties } from "@/lib/scoreEngine";

/** Where one county places nationally for one sector, given the same business inputs. */
export type SectorStanding = {
    sector: string;
    rank: number;
    /** counties with a usable forecast for this sector */
    total: number;
    score: number;
    tier: string;
    /** rank / total: smaller is better */
    percentile: number;
};

/** area code -> the county's standings, best sector first */
export type StandingsByArea = Map<string, SectorStanding[]>;

/**
 * A typical business, for ranking without anyone's own inputs. Age and size
 * shift every county's survival odds within a sector by the same amount, so
 * they barely move ranks; the horizon is what changes the picture.
 */
export function averageBusiness(sector: string, horizon: InferenceRequest["horizon"] = "3y"): InferenceRequest {
    return { sector, revenue: 0, employee_count: 10, founding_year: new Date().getFullYear() - 3, horizon };
}

const cache = new Map<string, Promise<StandingsByArea>>();

function inputsKey({ revenue, employee_count, founding_year, horizon, min_population }: InferenceRequest): string {
    return [revenue, employee_count, founding_year, horizon, min_population ?? "default"].join("|");
}

/**
 * Scores every county in every sector with the same business inputs and
 * records each county's national rank per sector. Scores are min-max scaled
 * within each sector, so ranks (not raw scores) are what compare across sectors.
 */
export function sectorStandings(inputs: InferenceRequest): Promise<StandingsByArea> {
    const key = inputsKey(inputs);
    let pending = cache.get(key);
    if (!pending) {
        pending = computeStandings(inputs);
        pending.catch(() => cache.delete(key));
        cache.set(key, pending);
    }
    return pending;
}

async function computeStandings(inputs: InferenceRequest): Promise<StandingsByArea> {
    const data = await loadNationalData();
    const byArea: StandingsByArea = new Map();

    for (const sector of data.sectors) {
        const ranked = (await scoreAllCounties({ ...inputs, sector })).filter((r) => r.status === "ok");
        const total = ranked.length;
        for (const r of ranked) {
            const list = byArea.get(r.fips) ?? [];
            list.push({ sector, rank: r.rank, total, score: r.score, tier: r.tier, percentile: r.rank / total });
            byArea.set(r.fips, list);
        }
    }

    for (const list of byArea.values()) list.sort((a, b) => a.percentile - b.percentile);
    return byArea;
}
