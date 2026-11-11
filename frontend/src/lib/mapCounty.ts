import type { Area } from "@/lib/nationalData";

export type MapCounty = {
    /** 2-digit state FIPS code */
    stateId: string;
    /** 3-digit county FIPS code */
    countyId: string;
    /** short place name, e.g. "Cherokee" */
    name: string;
    /** display name, e.g. "Cherokee, GA" */
    label: string;
    /** state abbreviation, when known */
    state: string | null;
    /** BEA area code that keys the ranking results; null when there is no data */
    areaFips: string | null;
    /** Census county codes drawn on the map for this selection */
    memberFips: string[];
};

export function countyFromArea(area: Area): MapCounty {
    return {
        stateId: area.fips.slice(0, 2),
        countyId: area.fips.slice(2),
        name: area.name.split(",")[0],
        label: area.name,
        state: area.state,
        areaFips: area.fips,
        memberFips: area.members.length > 0 ? area.members : [area.fips],
    };
}
