import "./App.css";

import { MapContainer, GeoJSON, Pane, TileLayer, ZoomControl, useMap } from "react-leaflet";
import type { GeoJsonObject, Feature, Geometry } from "geojson";
import { feature as topoFeature } from "topojson-client";
import type { Topology, GeometryCollection } from "topojson-specification";

import * as L from "leaflet";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Sidebar, { MobileSheet } from "./components/Sidebar";
import { useIsMobile } from "./hooks/use-mobile";
import { getMapInsets } from "./lib/mapInsets";
import { MapProvider, useMapState } from "./Map";
import { countyFromArea, type MapCounty } from "./lib/mapCounty";
import { STATE_NAMES } from "./lib/nationalData";
import { SCALE_STEPS, scoreColor } from "./lib/colors";

type CountyFeature = Feature<Geometry, { name?: string }> & { id?: string | number };

const US_BOUNDS: L.LatLngTuple[] = [[24.3, -125.5], [49.6, -66.5]];
const MAX_SEARCH_RESULTS = 40;
const ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas";
const BASEMAP_ATTRIBUTION = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors";

const fipsOf = (f: CountyFeature | undefined) => String(f?.id ?? "").padStart(5, "0");
const stateOf = (f: CountyFeature | undefined) => fipsOf(f).slice(0, 2);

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
                const features = collection.features.filter((f) => validStates.has(stateOf(f)));
                if (!cancelled) setShapes(features);
            })
            .catch((e) => !cancelled && setError(e instanceof Error ? e.message : "Map failed to load."));
        return () => { cancelled = true; };
    }, [validStates]);

    return { shapes, error };
}

/* ------------------------------------------------------------------------- */
/* Floating controls                                                          */
/* ------------------------------------------------------------------------- */

function SearchIcon() {
    return (
        <svg viewBox="0 0 20 20" fill="none" className="w-4 h-4 text-slate-400 shrink-0">
            <circle cx="9" cy="9" r="5.5" stroke="currentColor" strokeWidth="1.8" />
            <path d="M13.5 13.5 17 17" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        </svg>
    );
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
        <div className="relative flex items-center">
            <select
                aria-label="State"
                value={focusState ?? ""}
                onChange={(e) => setFocusState(e.target.value || null)}
                className="appearance-none h-10 pl-3.5 pr-9 max-md:w-[118px] max-md:pl-3 max-md:pr-8 truncate rounded-md bg-slate-100 hover:bg-slate-200/70 text-sm font-medium text-slate-700 focus:outline-none focus:ring-2 focus:ring-teal-700/30 cursor-pointer transition-colors"
            >
                <option value="">All states</option>
                {states.map((s) => (
                    <option key={s} value={s}>{STATE_NAMES[s]}</option>
                ))}
            </select>
            <svg viewBox="0 0 20 20" className="w-4 h-4 text-slate-500 absolute right-3 pointer-events-none" fill="none">
                <path d="m6 8 4 4 4-4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
        </div>
    );
}

function CountySearch() {
    const [searchTerm, setSearchTerm] = useState("");
    const [showDropdown, setShowDropdown] = useState(false);
    const { setCounty, rankedCountyMap, nationalData, focusState } = useMapState();
    const hasRankings = Object.keys(rankedCountyMap).length > 0;

    const results = useMemo(() => {
        if (!nationalData) return [];
        const term = searchTerm.trim().toLowerCase();
        const pool = nationalData.areas.filter(
            (a) => (!focusState || a.state === focusState) && (!term || a.name.toLowerCase().includes(term)),
        );
        const ranked = hasRankings
            ? pool.sort((a, b) =>
                (rankedCountyMap[a.fips]?.rank ?? Infinity) - (rankedCountyMap[b.fips]?.rank ?? Infinity))
            : pool.sort((a, b) => a.name.localeCompare(b.name));
        return ranked.slice(0, MAX_SEARCH_RESULTS);
    }, [searchTerm, rankedCountyMap, nationalData, focusState, hasRankings]);

    const handleSelect = (area: (typeof results)[number]) => {
        setCounty(countyFromArea(area), { zoom: true });
        setShowDropdown(false);
        setSearchTerm("");
    };

    return (
        <div className="relative flex-1 min-w-0">
            <div className="flex items-center gap-2 h-10 px-3 rounded-md bg-slate-100 focus-within:bg-white focus-within:ring-2 focus-within:ring-teal-700/30 transition-colors">
                <SearchIcon />
                <input
                    type="text"
                    value={searchTerm}
                    onFocus={() => setShowDropdown(true)}
                    onBlur={() => window.setTimeout(() => setShowDropdown(false), 150)}
                    onChange={(e) => { setSearchTerm(e.target.value); setShowDropdown(true); }}
                    placeholder={focusState ? `Search ${STATE_NAMES[focusState]} counties` : "Search counties"}
                    className="w-full bg-transparent text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
                />
            </div>
            {showDropdown && results.length > 0 && (
                <div className="absolute top-full left-0 right-0 mt-2 bg-white rounded-md shadow-float ring-1 ring-slate-200 max-h-80 overflow-y-auto z-10 p-1.5 fade-up">
                    {results.map((area) => {
                        const ranked = rankedCountyMap[area.fips];
                        const ok = ranked?.status === "ok";
                        return (
                            <button
                                type="button"
                                key={area.fips}
                                onMouseDown={(e) => e.preventDefault()}
                                onClick={() => handleSelect(area)}
                                className="w-full px-3 py-2 rounded-md hover:bg-stone-100 flex items-center gap-3 text-left"
                            >
                                <span
                                    className="w-2.5 h-2.5 rounded-full shrink-0 ring-1 ring-slate-900/10"
                                    style={{ background: ok ? scoreColor(ranked.score) : "#e2e8f0" }}
                                />
                                <span className="text-sm font-medium text-slate-800 flex-1 truncate">{area.name}</span>
                                {ok && (
                                    <span className="text-xs text-slate-400 font-medium tabular">#{ranked.rank}</span>
                                )}
                            </button>
                        );
                    })}
                </div>
            )}
        </div>
    );
}

function TopBar() {
    return (
        <div className="absolute top-3 left-3 right-3 md:top-4 md:left-4 md:right-4 z-1002 md:z-1000 flex justify-center pointer-events-none">
            <div className="pointer-events-auto w-full max-w-xl flex items-center gap-1.5 md:gap-2 p-1.5 md:p-2 rounded-md bg-white shadow-float ring-1 ring-slate-200/70">
                <CountySearch />
                <StateFilter />
            </div>
        </div>
    );
}

function Legend() {
    const { rankedCounties, businessType, inferenceInputs } = useMapState();
    const active = rankedCounties.length > 0;
    return (
        <div
            className={`absolute z-998 top-[68px] left-3 w-48 p-2.5 md:z-1000 md:top-auto md:bottom-6 md:left-4 md:w-72 md:p-4 rounded-md bg-white shadow-float ring-1 ring-slate-200/70 ${
                active ? "" : "max-md:hidden"
            }`}
        >
            <div className="flex items-baseline justify-between max-md:hidden">
                <p className="text-sm font-semibold text-slate-800">Expansion score</p>
                {inferenceInputs && (
                    <p className="text-[11px] font-medium text-slate-400">{inferenceInputs.horizon} horizon</p>
                )}
            </div>
            {active && businessType && (
                <p className="text-xs md:text-sm font-medium text-slate-800 truncate md:mt-0.5" title={businessType}>{businessType}</p>
            )}
            <div className={`flex h-2 md:h-2.5 mt-2 md:mt-3 overflow-hidden transition-opacity ${active ? "" : "opacity-40"}`}>
                {SCALE_STEPS.map((color) => (
                    <div key={color} className="flex-1" style={{ background: color }} />
                ))}
            </div>
            <div className="flex justify-between mt-1 md:mt-1.5 text-[10px] md:text-[11px] font-medium text-slate-500 tabular">
                <span>0</span>
                <span>50</span>
                <span>100</span>
            </div>
            <div className="hidden md:flex justify-between text-[11px] text-slate-400">
                <span>Weaker</span>
                <span>Stronger</span>
            </div>
            {!active && (
                <p className="text-xs text-slate-500 mt-3 leading-relaxed">
                    No model output.
                </p>
            )}
        </div>
    );
}

/* ------------------------------------------------------------------------- */
/* Map layers                                                                 */
/* ------------------------------------------------------------------------- */

/** Tells Leaflet to re-measure whenever its container changes size (e.g. the sidebar resizes). */
function InvalidateOnResize() {
    const map = useMap();
    useEffect(() => {
        const observer = new ResizeObserver(() => map.invalidateSize({ animate: false }));
        observer.observe(map.getContainer());
        return () => observer.disconnect();
    }, [map]);
    return null;
}

/** Keeps the camera in sync: the focused state (or US), and fly-to-county requests. */
function MapCamera({ shapes }: { shapes: CountyFeature[] }) {
    const map = useMap();
    const { focusState, nationalData, zoomRequest, viewReset } = useMapState();

    const shapesByFips = useMemo(() => {
        const byFips = new Map<string, CountyFeature[]>();
        for (const f of shapes) {
            const key = fipsOf(f);
            byFips.set(key, [...(byFips.get(key) ?? []), f]);
        }
        return byFips;
    }, [shapes]);

    const homeBounds = useMemo(() => {
        if (!focusState || !nationalData) return L.latLngBounds(US_BOUNDS);
        const stateFips = nationalData.areas.find((a) => a.state === focusState)?.fips.slice(0, 2);
        const inState = shapes.filter((f) => stateOf(f) === stateFips);
        return inState.length > 0
            ? L.geoJSON(inState as unknown as GeoJsonObject).getBounds()
            : L.latLngBounds(US_BOUNDS);
    }, [focusState, nationalData, shapes]);

    const firstRun = useRef(true);
    useEffect(() => {
        const { top, bottom } = getMapInsets();
        const overlaid = top > 0 || bottom > 0;
        const padding = overlaid
            ? { paddingTopLeft: L.point(12, top + 8), paddingBottomRight: L.point(12, bottom + 8) }
            : { paddingTopLeft: L.point(40, 90), paddingBottomRight: L.point(40, 40) };
        if (firstRun.current) {
            firstRun.current = false;
            map.fitBounds(homeBounds, overlaid ? padding : { padding: [40, 40] });
            return;
        }
        map.flyToBounds(homeBounds, { ...padding, duration: 0.9 });
    }, [homeBounds, viewReset, map]);

    useEffect(() => {
        if (!zoomRequest) return;
        const features = zoomRequest.memberFips.flatMap((f) => shapesByFips.get(f) ?? []);
        if (features.length === 0) return;
        const bounds = L.geoJSON(features as unknown as GeoJsonObject).getBounds();
        // Frame the county with its neighbours: one level wider than a tight fit, capped at regional scale.
        const { top, bottom } = getMapInsets();
        const overlaid = top > 0 || bottom > 0;
        const fitZoom = map.getBoundsZoom(bounds, false, overlaid ? L.point(48, top + bottom + 48) : L.point(160, 200));
        const zoom = Math.max(4, Math.min(fitZoom - 1, 7));
        // Centre the county in the visible strip between overlays, not the whole map.
        const shift = (bottom - top) / 2;
        const center = shift
            ? map.unproject(map.project(bounds.getCenter(), zoom).add([0, shift]), zoom)
            : bounds.getCenter();
        map.flyTo(center, zoom, { duration: 1.2 });
    }, [zoomRequest, shapesByFips, map]);

    return null;
}

function tooltipHtml(name: string, rank?: number, score?: number): string {
    const safe = name.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
    if (rank === undefined || score === undefined) return `<div class="tt-name">${safe}</div>`;
    return `<div class="tt-name">${safe}</div>
        <div class="tt-meta"><span class="tt-swatch" style="background:${scoreColor(score)}"></span>
        <span>Score <span class="tt-score">${score.toFixed(1)}</span></span><span class="tt-div"></span><span>Rank <span class="tt-score">${rank.toLocaleString()}</span></span></div>`;
}

/** Renders the county choropleth. Depends on MapProvider. */
function RenderCounties({ shapes }: { shapes: CountyFeature[] }): React.JSX.Element {
    const geoJsonRef = useRef<L.GeoJSON>(null);
    const { county, setCounty, businessType, rankedCountyMap, nationalData, focusState } = useMapState();

    // Event handlers are attached once at mount, so they read current values via refs.
    const stateRef = useRef({ rankedCountyMap, nationalData });
    stateRef.current = { rankedCountyMap, nationalData };

    // Fill fades in when ranked counties arrive (10 steps keeps thousands of shapes cheap to restyle).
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
            setAnimFillOpacity((step / steps) * 0.82);
            if (step >= steps) window.clearInterval(timer);
        }, 70);
        return () => window.clearInterval(timer);
    }, [rankedCountyMap]);

    const focusStateFips = useMemo(
        () => nationalData?.areas.find((a) => a.state === focusState)?.fips.slice(0, 2) ?? null,
        [nationalData, focusState],
    );

    const selectedFips = useMemo(() => new Set(county?.memberFips ?? []), [county]);

    const getCountyStyle = useCallback(
        (f: Feature<Geometry, { name?: string }> | undefined): L.PathOptions => {
            const shape = f as CountyFeature | undefined;
            const outsideFocus = focusStateFips !== null && stateOf(shape) !== focusStateFips;
            const areaIndex = nationalData?.areaByCensusFips.get(fipsOf(shape));
            const area = areaIndex === undefined ? undefined : nationalData?.areas[areaIndex];
            const ranked = area ? rankedCountyMap[area.fips] : undefined;
            const selected = selectedFips.has(fipsOf(shape));

            const base: L.PathOptions =
                businessType && ranked && ranked.status === "ok"
                    ? {
                        fillColor: scoreColor(ranked.score),
                        fillOpacity: outsideFocus ? animFillOpacity * 0.3 : animFillOpacity,
                    }
                    : {
                        fillColor: "#e7e5e4",
                        fillOpacity: outsideFocus ? 0.2 : 0.6,
                    };

            if (selected) {
                return { ...base, fillOpacity: Math.max(base.fillOpacity ?? 0, 0.9), color: "#0f766e", weight: 3, opacity: 1 };
            }
            return { ...base, color: "#475569", weight: outsideFocus ? 0.3 : 0.6, opacity: outsideFocus ? 0.5 : 0.8 };
        },
        [businessType, rankedCountyMap, animFillOpacity, nationalData, focusStateFips, selectedFips],
    );
    const styleRef = useRef(getCountyStyle);
    styleRef.current = getCountyStyle;

    // Keep the selected county's outline above its neighbours.
    useEffect(() => {
        if (!geoJsonRef.current || selectedFips.size === 0) return;
        geoJsonRef.current.eachLayer((layer) => {
            const path = layer as L.Path & { feature?: CountyFeature };
            if (selectedFips.has(fipsOf(path.feature))) path.bringToFront();
        });
    }, [selectedFips, getCountyStyle]);

    const onEachCounty = useCallback(
        (f: Feature<Geometry, { name?: string }>, layer: L.Layer) => {
            const shape = f as CountyFeature;
            const censusFips = fipsOf(shape);
            const path = layer as L.Path;

            path.bindTooltip(() => {
                const { nationalData: data, rankedCountyMap: ranking } = stateRef.current;
                const index = data?.areaByCensusFips.get(censusFips);
                const area = index === undefined ? undefined : data?.areas[index];
                const name = area?.name ?? shape.properties?.name ?? "Unknown county";
                const result = area ? ranking[area.fips] : undefined;
                return result && result.status === "ok"
                    ? tooltipHtml(name, result.rank, result.score)
                    : tooltipHtml(name);
            }, { sticky: true, className: "tt-tooltip", direction: "top", offset: [0, -12] });

            path.on("mouseover", () => {
                const current = styleRef.current(shape);
                if (current.weight === 3) return; // selected
                path.setStyle({ weight: 2, color: "#0f172a", opacity: 1 });
            });
            path.on("mouseout", () => path.setStyle(styleRef.current(shape)));

            path.on("click", () => {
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

function MapOverlay({ children, tone = "default" }: React.PropsWithChildren<{ tone?: "default" | "error" }>) {
    return (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-1000">
            <div
                className={`pointer-events-auto flex items-center gap-3 rounded-md bg-white shadow-float ring-1 ring-slate-200/70 px-5 py-4 text-sm font-medium max-w-sm ${
                    tone === "error" ? "text-red-700" : "text-slate-600"
                }`}
            >
                {children}
            </div>
        </div>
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
    const isMobile = useIsMobile();

    return (
        <div className="flex flex-row w-screen h-dvh">
            {!isMobile && <Sidebar />}
            <div className="flex-1 min-w-0 relative">
                <MapContainer
                    bounds={US_BOUNDS}
                    minZoom={3}
                    maxZoom={11}
                    zoomControl={false}
                    zoomSnap={1}
                    preferCanvas
                    style={{ height: "100%", width: "100%" }}
                >
                    <TileLayer
                        url={`${ESRI_TILES}/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}`}
                        attribution={BASEMAP_ATTRIBUTION}
                        maxNativeZoom={16}
                    />
                    <Pane name="labels" style={{ zIndex: 450, pointerEvents: "none" }}>
                        <TileLayer
                            url={`${ESRI_TILES}/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}`}
                            maxNativeZoom={16}
                            opacity={0.9}
                        />
                    </Pane>
                    {!isMobile && <ZoomControl position="bottomright" />}
                    <InvalidateOnResize />
                    {shapes && (
                        <>
                            <MapCamera shapes={shapes} />
                            <RenderCounties shapes={shapes} />
                        </>
                    )}
                </MapContainer>
                <TopBar />
                <Legend />
                {isMobile && <MobileSheet />}
                {!shapes && !failure && (
                    <MapOverlay>
                        <span className="w-4 h-4 rounded-full border-2 border-slate-300 border-t-teal-700 animate-spin" />
                        Loading 3,118 counties…
                    </MapOverlay>
                )}
                {failure && <MapOverlay tone="error">{failure}</MapOverlay>}
            </div>
        </div>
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
