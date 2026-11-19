import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { fetchCountyBusinesses } from "./lib/googlePlaces";
import { fetchCountyRankings } from "./services/inferenceApi";
import { loadNationalData, type NationalData } from "./lib/nationalData";
import { countyFromArea, type MapCounty } from "./lib/mapCounty";
import type { BusinessPlace, InferenceRequest, RankedCounty } from "./types/businesses";
import { addToHistory, loadSearchHistory, saveSearchHistory, type SearchHistoryEntry } from "./lib/searchHistory";

export type { MapCounty };

/** Ranking results keyed by area code. */
export type CountyRankingMap = Record<string, RankedCounty>;

/** A request for the map to fly to a county; `id` makes repeat requests distinct. */
export type ZoomRequest = { memberFips: string[]; id: number };
export type SetCountyOptions = { zoom?: boolean };

export type FormDraft = {
    sector: string;
    revenue: string;
    employee_count: string;
    founding_year: string;
    horizon: "1y" | "3y" | "5y";
    /** minimum county population as typed in the form; "" = the bundle's default */
    min_population: string;
};

export type SidebarView = "rankings" | "sectors";

/** Everything "back" restores: which panel, which county, which ranking. */
type NavSnapshot = {
    view: SidebarView;
    county: MapCounty | null;
    businessType: string | null;
    inferenceInputs: InferenceRequest | null;
    rankedCounties: RankedCounty[];
    isAverageProfile: boolean;
};

const MAX_NAV_HISTORY = 50;

const sameCounty = (a: MapCounty | null, b: MapCounty | null) =>
    a === b || (a !== null && b !== null && a.areaFips === b.areaFips && a.label === b.label);

const sameSnapshot = (a: NavSnapshot, b: NavSnapshot) =>
    a.view === b.view && sameCounty(a.county, b.county) &&
    a.inferenceInputs === b.inferenceInputs && a.rankedCounties === b.rankedCounties;

const EMPTY_FORM: FormDraft = { sector: "", revenue: "", employee_count: "", founding_year: "", horizon: "3y", min_population: "" };

const MapContext = createContext<{
    // Represented by tuple of state id, and county id
    county: MapCounty | null;
    setCounty: (county: MapCounty, options?: SetCountyOptions) => void;
    clearCounty: () => void;
    /** latest fly-to-county request for the map */
    zoomRequest: ZoomRequest | null;
    /** bumps whenever the map should return to the national/state view */
    viewReset: number;

    businessType: string | null;
    setBusinessType: (businessType: string) => void;

    businesses: BusinessPlace[];
    isFetchingBusinesses: boolean;
    businessError: string | null;

    //antony
    inferenceInputs: InferenceRequest | null;
    rankedCounties: RankedCounty[];
    rankedCountyMap: CountyRankingMap;
    nationalData: NationalData | null;
    nationalDataError: string | null;
    /** state abbreviation the map and list are focused on, or null for the whole US */
    focusState: string | null;
    setFocusState: (state: string | null) => void;
    isRunningInference: boolean;
    inferenceError: string | null;
    /** average: rank for a typical business (sector browser) rather than the user's own inputs */
    runInference: (payload: InferenceRequest, options?: { average?: boolean; view?: SidebarView }) => Promise<void>;
    sidebarView: SidebarView;
    setSidebarView: (view: SidebarView) => void;
    /** returns to the previous view (panel, county and ranking) */
    goBack: () => void;
    canGoBack: boolean;
    /** the current ranking is for a typical business, not the user's inputs */
    isAverageProfile: boolean;
    /** the model-inputs form, kept here so it survives switching sidebar views */
    formDraft: FormDraft;
    setFormDraft: React.Dispatch<React.SetStateAction<FormDraft>>;
    clearInferenceResults: () => void;
    selectedCountyResult: RankedCounty | null;
    /** successful model runs in this browser, newest first */
    searchHistory: SearchHistoryEntry[];
    removeSearch: (id: string) => void;
    clearSearchHistory: () => void;
}>({
    county: null,
    setCounty: () => {},
    clearCounty: () => {},
    zoomRequest: null,
    viewReset: 0,

    businessType: null,
    setBusinessType: () => {},

    businesses: [],
    isFetchingBusinesses: false,
    businessError: null,

    //antony
    inferenceInputs: null,
    rankedCounties: [],
    rankedCountyMap: {},
    nationalData: null,
    nationalDataError: null,
    focusState: null,
    setFocusState: () => {},
    isRunningInference: false,
    inferenceError: null,
    runInference: async () => {},
    formDraft: EMPTY_FORM,
    setFormDraft: () => {},
    isAverageProfile: false,
    sidebarView: "rankings",
    setSidebarView: () => {},
    goBack: () => {},
    canGoBack: false,
    clearInferenceResults: () => {},
    selectedCountyResult: null,
    searchHistory: [],
    removeSearch: () => {},
    clearSearchHistory: () => {},
});

type MapState = {
    county: MapCounty | null;
    businessType: string | null;
};

export function MapProvider({ children }: React.PropsWithChildren) {
    const [mapState, setMapState] = useState<MapState>({
        county: null,
        businessType: null,
    });

	// business competition metric logic
    const [businesses, setBusinesses] = useState<BusinessPlace[]>([]);
    const [isFetchingBusinesses, setIsFetchingBusinesses] = useState(false);
    const [businessError, setBusinessError] = useState<string | null>(null);

    const [inferenceInputs, setInferenceInputs] = useState<InferenceRequest | null>(null);
    const [rankedCounties, setRankedCounties] = useState<RankedCounty[]>([]);
    const [isRunningInference, setIsRunningInference] = useState(false);
    const [inferenceError, setInferenceError] = useState<string | null>(null);

    const [nationalData, setNationalData] = useState<NationalData | null>(null);
    const [nationalDataError, setNationalDataError] = useState<string | null>(null);
    const [focusState, setFocusState] = useState<string | null>(null);
    const [zoomRequest, setZoomRequest] = useState<ZoomRequest | null>(null);
    const [viewReset, setViewReset] = useState(0);
    const [formDraft, setFormDraft] = useState<FormDraft>(EMPTY_FORM);
    const [isAverageProfile, setIsAverageProfile] = useState(false);
    const [sidebarView, setSidebarViewRaw] = useState<SidebarView>("rankings");
    const [navStack, setNavStack] = useState<NavSnapshot[]>([]);

    // The state as of the last render, so navigation handlers can record where they came from.
    const snapshotRef = useRef<NavSnapshot>(null as unknown as NavSnapshot);
    snapshotRef.current = {
        view: sidebarView,
        county: mapState.county,
        businessType: mapState.businessType,
        inferenceInputs,
        rankedCounties,
        isAverageProfile,
    };

    const pushNav = useCallback((snapshot: NavSnapshot = snapshotRef.current) => {
        setNavStack((stack) => {
            const top = stack[stack.length - 1];
            if (top && sameSnapshot(top, snapshot)) return stack;
            return [...stack, snapshot].slice(-MAX_NAV_HISTORY);
        });
    }, []);
    const [searchHistory, setSearchHistory] = useState<SearchHistoryEntry[]>(loadSearchHistory);

    useEffect(() => saveSearchHistory(searchHistory), [searchHistory]);

    const removeSearch = useCallback((id: string) => {
        setSearchHistory((h) => h.filter((e) => e.id !== id));
    }, []);
    const clearSearchHistory = useCallback(() => setSearchHistory([]), []);

    useEffect(() => {
        loadNationalData()
            .then(setNationalData)
            .catch((error) =>
                setNationalDataError(
                    error instanceof Error ? error.message : "Unable to load county data."
                )
            );
    }, []);

    const rankedCountyMap = useMemo<CountyRankingMap>(() => {
            return rankedCounties.reduce<CountyRankingMap>((acc, county) => {
                acc[county.fips] = county;
                return acc;
            }, {});
    }, [rankedCounties]);

    const selectedCountyResult = useMemo(() => {
            if (!mapState.county?.areaFips) return null;
            return rankedCountyMap[mapState.county.areaFips] ?? null;
    }, [mapState.county, rankedCountyMap]);


    //antony
    const setCountyWithBusinessTypeCheck = useCallback((county: MapCounty, options?: SetCountyOptions) => {
            if (!sameCounty(snapshotRef.current.county, county)) pushNav();
            setMapState((s) => ({ businessType: s.businessType, county }));
            if (options?.zoom) {
                setZoomRequest({ memberFips: county.memberFips, id: Date.now() });
            }
    }, [setMapState, pushNav]);

    const clearCounty = useCallback(() => {
        if (snapshotRef.current.county) pushNav();
        setMapState((s) => ({ ...s, county: null }));
        setViewReset((n) => n + 1);
    }, [pushNav]);

    const setSidebarView = useCallback((view: SidebarView) => {
        if (snapshotRef.current.view !== view) pushNav();
        setSidebarViewRaw(view);
    }, [pushNav]);

    const goBack = useCallback(() => {
        const previous = navStack[navStack.length - 1];
        if (!previous) return;
        setNavStack(navStack.slice(0, -1));
        setSidebarViewRaw(previous.view);
        setMapState({ county: previous.county, businessType: previous.businessType });
        setInferenceInputs(previous.inferenceInputs);
        setRankedCounties(previous.rankedCounties);
        setIsAverageProfile(previous.isAverageProfile);
        setInferenceError(null);
        if (previous.county) {
            setZoomRequest({ memberFips: previous.county.memberFips, id: Date.now() });
        } else {
            setViewReset((n) => n + 1);
        }
    }, [navStack]);

    const runInference = useCallback(async (payload: InferenceRequest, options?: { average?: boolean; view?: SidebarView }) => {
        const before = snapshotRef.current;
        setIsRunningInference(true);
        setInferenceError(null);

        try {
            const results = await fetchCountyRankings(payload);

            pushNav(before);
            if (options?.view) setSidebarViewRaw(options.view);
            setInferenceInputs(payload);
            setRankedCounties(results);
            setIsAverageProfile(Boolean(options?.average));

            const data = await loadNationalData();
            const top = results.length > 0 && results[0].status === "ok"
                ? data.areas[data.areaByFips.get(results[0].fips) ?? -1]
                : undefined;
            setMapState((s) => ({
                ...s,
                businessType: payload.sector,
                // Sector browsing lands on the ranked list; a model run opens its #1 county.
                county: options?.average ? null : top ? countyFromArea(top) : s.county,
            }));
            if (!options?.average) {
                setSearchHistory((h) => addToHistory(h, {
                    inputs: payload,
                    at: Date.now(),
                    top: top ? { county: results[0].county, score: results[0].score } : null,
                }));
            }
        } catch (error) {
            setInferenceError(
                error instanceof Error
                    ? error.message
                    : "Unable to fetch ranked county results."
            );
            setRankedCounties([]);
        } finally {
            setIsRunningInference(false);
        }
    }, [pushNav]);

    const clearInferenceResults = useCallback(() => {
        pushNav();
        setInferenceInputs(null);
        setRankedCounties([]);
        setInferenceError(null);
        setIsAverageProfile(false);

        setMapState((s) => ({
            ...s,
            county: null,
        }));
        setViewReset((n) => n + 1);
    }, [pushNav]);

    useEffect(() => {
        if (!mapState.county || !mapState.businessType) {
            setBusinesses([]);
            setIsFetchingBusinesses(false);
            setBusinessError(null);
            return;
        }

        let cancelled = false;

        async function loadBusinesses() {
            if (!mapState.county || !mapState.businessType) return;

            setIsFetchingBusinesses(true);
            setBusinessError(null);

            try {
                const results = await fetchCountyBusinesses({
                    countyName: mapState.county.name,
                    stateId: mapState.county.stateId,
                    businessType: mapState.businessType,
                });

                if (!cancelled) {
                    setBusinesses(results);
                }
            } catch (error) {
                if (!cancelled) {
                    setBusinessError(
                        error instanceof Error
                            ? error.message
                            : "Unable to fetch businesses for this county."
                    );
                    setBusinesses([]);
                }
            } finally {
                if (!cancelled) {
                    setIsFetchingBusinesses(false);
                }
            }
        }

        void loadBusinesses();

        return () => {
            cancelled = true;
        };
    }, [mapState.county, mapState.businessType]);

    return (
        <MapContext.Provider
            value={{
                county: mapState.county,
                setCounty: setCountyWithBusinessTypeCheck,
                clearCounty,
                zoomRequest,
                viewReset,

                businessType: mapState.businessType,
                setBusinessType: (b) => {
                    setMapState((s) => {
                        return {
                            businessType: b,
                            county: s.county
                        };
                    });
                },

                businesses,
                isFetchingBusinesses,
                businessError,
                inferenceInputs,
                rankedCounties,
                rankedCountyMap,
                nationalData,
                nationalDataError,
                focusState,
                setFocusState,
                isRunningInference,
                inferenceError,
                runInference,
                formDraft,
                setFormDraft,
                isAverageProfile,
                sidebarView,
                setSidebarView,
                goBack,
                canGoBack: navStack.length > 0,
                clearInferenceResults,
                selectedCountyResult,
                searchHistory,
                removeSearch,
                clearSearchHistory,
            }}
        >
            {children}
        </MapContext.Provider>
    );
}

export function useMapState() {
    return useContext(MapContext);
}
