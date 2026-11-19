/**
 * Parity with the Python scorer. analysis/data/bundle/score_parity.json is written by
 * terra_trends.pipeline.bundle_scoring from the same bundle; the Python suite checks it is
 * current, and this checks the browser engine reproduces it.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { buildNationalData, type CountiesJson } from "@/lib/nationalData";
import { scoreAreas } from "@/lib/scoreEngine";
import type { InferenceRequest, RankedCounty } from "@/types/businesses";

const BUNDLE = path.resolve(__dirname, "../../../analysis/data/bundle");

function buffer(name: string): ArrayBuffer {
    const file = readFileSync(path.join(BUNDLE, name));
    return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer;
}

const data = buildNationalData(
    JSON.parse(readFileSync(path.join(BUNDLE, "counties.json"), "utf8")) as CountiesJson,
    buffer("forecasts.bin"),
    buffer("survival.bin"),
);
const fixture = JSON.parse(readFileSync(path.join(BUNDLE, "score_parity.json"), "utf8")) as {
    current_year: number;
    cases: { request: InferenceRequest; total: number; expected: RankedCounty[] }[];
};

describe("scoreAreas matches the Python scorer", () => {
    for (const { request, total, expected } of fixture.cases) {
        it(`${request.sector} / ${request.horizon}`, () => {
            const ranked = scoreAreas(data, request, fixture.current_year);
            expect(ranked).toHaveLength(total);
            const byFips = new Map(ranked.map((r) => [r.fips, r]));
            for (const want of expected) {
                const got = byFips.get(want.fips)!;
                for (const [field, value] of Object.entries(want)) {
                    const actual = got[field as keyof RankedCounty];
                    if (typeof value === "number") {
                        expect(actual, `${want.county} ${field}`).toBeCloseTo(value, 6);
                    } else {
                        expect(actual, `${want.county} ${field}`).toEqual(value);
                    }
                }
            }
        });
    }
});

describe("ranking rules", () => {
    const ranked = scoreAreas(data, fixture.cases[0].request, fixture.current_year);
    const ok = ranked.filter((r) => r.status === "ok");

    it("gives the top-ranked area the top tier and score 100", () => {
        expect(ranked[0].score).toBe(100);
        expect(ranked[0].tier).toBe(data.scoring.tiers[0].label);
    });

    it("orders ranked areas by score, then small markets, then areas without a forecast", () => {
        for (let i = 1; i < ok.length; i++) expect(ok[i].score).toBeLessThanOrEqual(ok[i - 1].score);
        const order = ["ok", "excluded", "error"];
        const groups = ranked.map((r) => order.indexOf(r.status));
        expect(groups).toEqual([...groups].sort((a, b) => a - b));
    });

    it("leaves counties under the minimum market size out of the ranking", () => {
        const minimum = data.scoring.market_size.default_min_population;
        const excluded = ranked.filter((r) => r.status === "excluded");
        expect(excluded.length).toBeGreaterThan(0);
        expect(ok.every((r) => r.population >= minimum)).toBe(true);
        expect(excluded.every((r) => r.population < minimum && r.tier === "" && r.score === 0)).toBe(true);

        const everyone = scoreAreas(data, { ...fixture.cases[0].request, min_population: 0 }, fixture.current_year);
        expect(everyone.some((r) => r.status === "excluded")).toBe(false);
        expect(everyone.filter((r) => r.status === "ok")).toHaveLength(ok.length + excluded.length);
    });
});
