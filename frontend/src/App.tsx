import "./App.css";

import { MapContainer, GeoJSON, useMap } from "react-leaflet";
import type { GeoJsonObject, Feature, Geometry } from "geojson";
import { feature as topoFeature } from "topojson-client";
import type { Topology, GeometryCollection } from "topojson-specification";

import * as L from "leaflet";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Sidebar from "./components/Sidebar";
import { MapProvider, useMapState } from "./Map";
import { countyFromArea, type MapCounty } from "./lib/mapCounty";
import { STATE_NAMES } from "./lib/nationalData";

type CountyFeature = Feature<Geometry, { name?: string }> & { id?: string | number };

const US_BOUNDS: L.LatLngBoundsExpression = [[24.3, -125.5], [49.6, -66.5]];
const MAX_SEARCH_RESULTS = 40;

/** Loads the county boundaries once; shapes outside the 50 states + DC are dropped. */
function useCountyShapes(validStates: Set<string> | null) {
    const [shapes, setShapes] = useState<CountyFeature[] | null>(null);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        if (!validStates) return;
        let cancelled = false;
        fetch("/data/counties-10m.json")
            .then((r) => {
                if (!r.ok) throw new Error(`Could not load county boundaries (${r.status}).`);
                return r.json() as Promise<Topology>;
            })
            .then((topology) => {
                const collection = topoFeature(
                    topology,
                    topology.objects.counties as GeometryCollection,
                ) as unknown as { features: CountyFeature[] };
                const features = collection.features.filter((f) =>
                    validStates.has(String(f.id).padStart(5, "0").slice(0, 2)),
                );
                if (!cancelled) setShapes(features);
            })
            .catch((e) => !cancelled && setError(e instanceof Error ? e.message : "Map failed to load."));
        return () => { cancelled = true; };
    }, [validStates]);

    return { shapes, error };
}

function StateFilter() {
    const { nationalData, focusState, setFocusState } = useMapState();
    const states = useMemo(() => {
        const present = new Set(nationalData?.areas.map((a) => a.state) ?? []);
        return Object.keys(STATE_NAMES).filter((s) => present.has(s)).sort(
            (a, b) => STATE_NAMES[a].localeCompare(STATE_NAMES[b]),
        );
    }, [nationalData]);

    return (
        <div className="bg-white p-3 rounded-xl shadow-md">
            <label className="block text-xs font-semibold text-slate-500 mb-1" htmlFor="state-filter">
                State
            </label>
            <select
                id="state-filter"
                value={focusState ?? ""}
                onChange={(e) => setFocusState(e.target.value || null)}
                className="w-60 px-3 py-2 border border-gray-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
                <option value="">All states</option>
                {states.map((s) => (
                    <option key={s} value={s}>{STATE_NAMES[s]}</option>
                ))}
            </select>
        </div>
    );
}

function CountySearch() {
    const [searchTerm, setSearchTerm] = useState("");
    const [showDropdown, setShowDropdown] = useState(false);
    const { setCounty, rankedCountyMap, nationalData, focusState } = useMapState();

    const results = useMemo(() => {
        if (!nationalData) return [];
        const term = searchTerm.trim().toLowerCase();
        const pool = nationalData.areas.filter(
            (a) => (!focusState || a.state === focusState) && (!term || a.name.toLowerCase().includes(term)),
        );
        const hasRankings = Object.keys(rankedCountyMap).length > 0;
        const ranked = hasRankings
            ? pool.sort((a, b) =>
                (rankedCountyMap[a.fips]?.rank ?? Infinity) - (rankedCountyMap[b.fips]?.rank ?? Infinity))
            : pool.sort((a, b) => a.name.localeCompare(b.name));
        return ranked.slice(0, MAX_SEARCH_RESULTS);
    }, [searchTerm, rankedCountyMap, nationalData, focusState]);

    const handleSelect = (area: (typeof results)[number]) => {
        setCounty(countyFromArea(area));
        setShowDropdown(false);
        setSearchTerm("");
    };

    return (
        <div className="bg-white p-3 rounded-xl shadow-md relative">
            <input
                type="text"
                value={searchTerm}
                onFocus={() => setShowDropdown(true)}
                onChange={(e) => { setSearchTerm(e.target.value); setShowDropdown(true); }}
                placeholder={focusState ? `Search ${STATE_NAMES[focusState]} counties...` : "Search counties..."}
                className="w-60 px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            {showDropdown && results.length > 0 && (
                <div className="absolute top-full left-0 right-0 mt-1 bg-white rounded-xl shadow-md max-h-60 overflow-y-auto z-10">
                    {results.map((area) => {
                        const rank = rankedCountyMap[area.fips]?.rank;
                        return (
                            <div
                                key={area.fips}
                                onClick={() => handleSelect(area)}
                                className="p-3 hover:bg-blue-100 cursor-pointer border-b border-gray-200 last:border-b-0 flex items-center justify-between"
                            >
                                <p className="text-sm font-medium">{area.name}</p>
                                {rank !== undefined && (
                                    <p className="text-xs text-slate-400 font-medium ml-2">#{rank}</p>
                                )}
                            </div>
                        );
                    })}
                </div>
            )}
        </div>
    );
}

function contrastBorderColor(fillColor: string): string {
    let r: number, g: number, b: number;
    if (fillColor.startsWith("#")) {
        const hex = fillColor.slice(1);
        r = parseInt(hex.slice(0, 2), 16);
        g = parseInt(hex.slice(2, 4), 16);
        b = parseInt(hex.slice(4, 6), 16);
    } else {
        const m = fillColor.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
        if (!m) return "#1e293b";
        [, r, g, b] = m.map(Number) as [string, number, number, number];
    }
    const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    return luminance > 0.55 ? "#1e293b" : "#f8fafc";
}

function scoreColor(score: number): string {
    const s = score / 100;
    if (s < 0.5) {
        const norm = s * 2;
        return `rgb(${Math.round(234 + (255 - 234) * norm)}, ${Math.round(88 + (255 - 88) * norm)}, ${Math.round(12 + (255 - 12) * norm)})`;
    }
    const norm = (s - 0.5) * 2;
    return `rgb(${Math.round(255 - (255 - 13) * norm)}, ${Math.round(255 - (255 - 148) * norm)}, ${Math.round(255 - (255 - 136) * norm)})`;
}

const stateOf = (f: CountyFeature | undefined) => String(f?.id ?? "").padStart(5, "0").slice(0, 2);

/** Zooms the map to the focused state, or back to the whole country. */
function MapFocus({ shapes }: { shapes: CountyFeature[] }) {
    const map = useMap();
    const { focusState, nationalData } = useMapState();

    useEffect(() => {
        if (!focusState || !nationalData) {
            map.fitBounds(US_BOUNDS);
            return;
        }
        const stateFips = nationalData.areas.find((a) => a.state === focusState)?.fips.slice(0, 2);
        const inState = shapes.filter((f) => stateOf(f) === stateFips);
        if (inState.length > 0) {
            map.fitBounds(L.geoJSON(inState as unknown as GeoJsonObject).getBounds(), { padding: [20, 20] });
        }
    }, [focusState, nationalData, shapes, map]);

    return null;
}

/**
 * Renders the counties on our ReactLeaflet map. Depends on MapContextProvider.
 */
function RenderCounties({ shapes }: { shapes: CountyFeature[] }): React.JSX.Element {
    const geoJsonRef = useRef<L.GeoJSON>(null);

    const { county, setCounty, businessType, rankedCountyMap, nationalData, focusState } = useMapState();

    const selectedLayersRef = useRef<L.Path[]>([]);

    // Event handlers are attached once at mount, so they read current values via refs.
    const stateRef = useRef({ rankedCountyMap, nationalData });
    stateRef.current = { rankedCountyMap, nationalData };

    // Animated fill opacity: fades in when ranked counties arrive (10 steps keeps
    // thousands of shapes cheap to restyle).
    const [animFillOpacity, setAnimFillOpacity] = useState(0);
    const prevRankedSizeRef = useRef(0);

    useEffect(() => {
        const currentSize = Object.keys(rankedCountyMap).length;
        const prevSize = prevRankedSizeRef.current;
        prevRankedSizeRef.current = currentSize;

        if (currentSize === 0) {
            setAnimFillOpacity(0);
            return;
        }
        if (prevSize > 0) return;

        const steps = 10;
        let step = 0;
        const timer = window.setInterval(() => {
            step += 1;
            setAnimFillOpacity((step / steps) * 0.75);
            if (step >= steps) window.clearInterval(timer);
        }, 110);
        return () => window.clearInterval(timer);
    }, [rankedCountyMap]);

    const focusStateFips = useMemo(
        () => nationalData?.areas.find((a) => a.state === focusState)?.fips.slice(0, 2) ?? null,
        [nationalData, focusState],
    );

    const getCountyStyle = useCallback(
        (f: Feature<Geometry, { name?: string }> | undefined) => {
            const shape = f as CountyFeature | undefined;
            const outsideFocus = focusStateFips !== null && stateOf(shape) !== focusStateFips;
            const areaIndex = nationalData?.areaByCensusFips.get(String(shape?.id ?? "").padStart(5, "0"));
            const area = areaIndex === undefined ? undefined : nationalData?.areas[areaIndex];
            const ranked = area ? rankedCountyMap[area.fips] : undefined;

            if (businessType && ranked && ranked.status === "ok") {
                return {
                    fillColor: scoreColor(ranked.score),
                    weight: outsideFocus ? 0.3 : 1,
                    opacity: 0.9,
                    color: "#475569",
                    fillOpacity: outsideFocus ? animFillOpacity * 0.35 : animFillOpacity,
                };
            }
            return {
                fillColor: "#d6e7ff",
                weight: outsideFocus ? 0.3 : 1,
                opacity: 0.9,
                color: "#475569",
                fillOpacity: outsideFocus ? 0.2 : 0.6,
            };
        },
        [businessType, rankedCountyMap, animFillOpacity, nationalData, focusStateFips],
    );
    const styleRef = useRef(getCountyStyle);
    styleRef.current = getCountyStyle;

    // Outline the selected county (every shape of a combined area).
    useEffect(() => {
        for (const layer of selectedLayersRef.current) {
            const previous = layer as L.Path & { feature?: CountyFeature };
            previous.setStyle(styleRef.current(previous.feature));
        }
        selectedLayersRef.current = [];
        if (!county || !geoJsonRef.current) return;

        const members = new Set(county.memberFips);
        geoJsonRef.current.eachLayer((layer) => {
            const path = layer as L.Path & { feature?: CountyFeature };
            if (!members.has(String(path.feature?.id ?? "").padStart(5, "0"))) return;
            const style = styleRef.current(path.feature) as { fillColor?: string };
            path.setStyle({ weight: 3, color: contrastBorderColor(style.fillColor ?? "#d6e7ff"), opacity: 1 });
            path.bringToFront();
            selectedLayersRef.current.push(path);
        });
    }, [county]);

    const onEachCounty = useCallback(
        (f: Feature<Geometry, { name?: string }>, layer: L.Layer) => {
            const shape = f as CountyFeature;
            const censusFips = String(shape.id ?? "").padStart(5, "0");

            layer.bindTooltip(() => {
                const { nationalData: data, rankedCountyMap: ranking } = stateRef.current;
                const index = data?.areaByCensusFips.get(censusFips);
                const area = index === undefined ? undefined : data?.areas[index];
                const name = area?.name ?? shape.properties?.name ?? "Unknown county";
                const result = area ? ranking[area.fips] : undefined;
                return result && result.status === "ok"
                    ? `${name} · #${result.rank} · ${result.score.toFixed(1)}`
                    : name;
            }, { sticky: true });

            layer.on("mousedown", () => {
                const { nationalData: data } = stateRef.current;
                const index = data?.areaByCensusFips.get(censusFips);
                if (data && index !== undefined) {
                    setCounty(countyFromArea(data.areas[index]));
                    return;
                }
                const fallback: MapCounty = {
                    stateId: censusFips.slice(0, 2),
                    countyId: censusFips.slice(2),
                    name: shape.properties?.name ?? "",
                    label: shape.properties?.name ?? "",
                    state: null,
                    areaFips: null,
                    memberFips: [censusFips],
                };
                setCounty(fallback);
            });
        },
        [setCounty],
    );

    return (
        <GeoJSON
            ref={geoJsonRef}
            data={{ type: "FeatureCollection", features: shapes } as unknown as GeoJsonObject}
            style={getCountyStyle}
            onEachFeature={onEachCounty}
        />
    );
}

function MapScreen() {
    const { nationalData, nationalDataError } = useMapState();
    const validStates = useMemo(
        () => (nationalData ? new Set(nationalData.areas.map((a) => a.fips.slice(0, 2))) : null),
        [nationalData],
    );
    const { shapes, error } = useCountyShapes(validStates);
    const failure = nationalDataError ?? error;

    return (
        <>
            <div className="flex flex-row w-screen h-screen">
                <Sidebar />
                <div className="w-full flex flex-col relative">
                    <MapContainer
                        bounds={US_BOUNDS}
                        minZoom={3}
                        maxZoom={10}
                        preferCanvas
                        style={{ height: "100vh", width: "100%" }}
                    >
                        {shapes && (
                            <>
                                <MapFocus shapes={shapes} />
                                <RenderCounties shapes={shapes} />
                            </>
                        )}
                    </MapContainer>
                    {!shapes && !failure && (
                        <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-1000">
                            <p className="bg-white rounded-xl shadow-md px-4 py-3 text-slate-600 animate-pulse">
                                Loading counties...
                            </p>
                        </div>
                    )}
                    {failure && (
                        <div className="absolute inset-0 flex items-center justify-center z-1000">
                            <p className="bg-white rounded-xl shadow-md px-4 py-3 text-red-700 max-w-sm">
                                {failure}
                            </p>
                        </div>
                    )}
                </div>
            </div>
            <div className="absolute top-3 right-3 z-1000 flex flex-col gap-2">
                <div className="bg-white p-3 rounded-xl flex flex-col gap-2 shadow-md">
                    <h1 className="font-bold text-xl text-center">Forecasted Growth</h1>
                    <div className="w-60 h-10 rounded-lg border border-slate-200 shadow-sm" style={{background: 'linear-gradient(to right, #ea580c, white, #0d9488)'}}></div>
                    <div className="grid grid-cols-2 text-xs text-slate-600 font-medium">
                        <p style={{color: '#ea580c'}}>Decline</p>
                        <p className="text-right" style={{color: '#0d9488'}}>Growth</p>
                    </div>
                </div>
                <StateFilter />
                <CountySearch />
            </div>
        </>
    );
}

function App() {
    return (
        <MapProvider>
            <MapScreen />
        </MapProvider>
    );
}

export default App;
