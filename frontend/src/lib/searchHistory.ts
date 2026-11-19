import type { InferenceRequest } from "@/types/businesses";

/** One completed model run, remembered in this browser only. */
export type SearchHistoryEntry = {
    id: string;
    inputs: InferenceRequest;
    /** epoch milliseconds of the run */
    at: number;
    /** the #1 county the run produced, for a quick preview */
    top: { county: string; score: number } | null;
};

const STORAGE_KEY = "terratrends.searchHistory";
export const MAX_HISTORY = 10;

/** Two runs with identical inputs are the same search. */
export function searchKey(inputs: InferenceRequest): string {
    return [
        inputs.sector, inputs.revenue, inputs.employee_count, inputs.founding_year, inputs.horizon,
        inputs.min_population ?? "default",
    ].join("|");
}

function isEntry(value: unknown): value is SearchHistoryEntry {
    const v = value as SearchHistoryEntry;
    return (
        typeof v === "object" && v !== null &&
        typeof v.id === "string" && typeof v.at === "number" &&
        typeof v.inputs === "object" && v.inputs !== null &&
        typeof v.inputs.sector === "string"
    );
}

export function loadSearchHistory(): SearchHistoryEntry[] {
    try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        const parsed: unknown = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed.filter(isEntry).slice(0, MAX_HISTORY) : [];
    } catch {
        return [];
    }
}

export function saveSearchHistory(entries: SearchHistoryEntry[]) {
    try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch {
        /* storage unavailable: history lasts for this session only */
    }
}

/** Puts a run at the top of the history, replacing an earlier run with the same inputs. */
export function addToHistory(
    entries: SearchHistoryEntry[],
    entry: Omit<SearchHistoryEntry, "id">,
): SearchHistoryEntry[] {
    const key = searchKey(entry.inputs);
    const rest = entries.filter((e) => searchKey(e.inputs) !== key);
    return [{ ...entry, id: `${entry.at}-${key}` }, ...rest].slice(0, MAX_HISTORY);
}

export function formatRelativeTime(at: number, now = Date.now()): string {
    const seconds = Math.max(0, Math.round((now - at) / 1000));
    if (seconds < 45) return "just now";
    const minutes = Math.round(seconds / 60);
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.round(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.round(hours / 24);
    if (days < 7) return `${days}d ago`;
    return new Date(at).toLocaleDateString("en-US", { month: "short", day: "numeric" });
}
