import { useMapState } from "@/Map";
import { useEffect, useState } from "react";

type Competitor = {
    name: string;
    bayesian_rating: number;
    market_share_proxy: number;
    rank: number;
};

async function fetchCompetitors(countyName: string, state: string | null, type?: string): Promise<Competitor[]> {
    const params = new URLSearchParams({
        county: countyName,
        include: "market_share,opportunity,viability",
        w1: "0.4",
        w2: "0.4",
        w3: "0.2",
    });

    if (state) params.set("state", state);
    if (type) params.set("type", type);

    const baseUrl = import.meta.env.VITE_COMPETITION_API_URL ?? "http://localhost:8000";
    const res = await fetch(`${baseUrl}/rank?${params.toString()}`);

    if (!res.ok) throw new Error(`API error: ${res.status} ${res.statusText}`);

    const data = await res.json();
    return data.results;
}

function CompetitorCard({ competitor }: { competitor: Competitor }) {
    return (
        <div className="flex items-center gap-3 rounded-md bg-white border border-slate-200 shadow-soft p-3.5">
            <span className="w-7 text-right text-xs font-medium text-slate-400 tabular shrink-0">{competitor.rank}</span>
            <p className="flex-1 min-w-0 text-sm font-semibold text-slate-800 truncate">{competitor.name}</p>
            <div className="text-right shrink-0">
                <p className="text-sm font-semibold text-slate-900 tabular">★ {competitor.bayesian_rating.toFixed(2)}</p>
                <p className="text-[11px] text-slate-500 tabular">{(competitor.market_share_proxy * 100).toFixed(1)}% share</p>
            </div>
        </div>
    );
}

function Notice({ children, tone = "muted" }: React.PropsWithChildren<{ tone?: "muted" | "error" }>) {
    return (
        <div className="p-5">
            <div
                className={`rounded-md border p-4 text-sm leading-relaxed ${
                    tone === "error"
                        ? "border-red-200 bg-red-50 text-red-700"
                        : "border-slate-200 bg-slate-50 text-slate-600"
                }`}
            >
                {children}
            </div>
        </div>
    );
}

export function BusinessesTab() {
    const { county, businessType } = useMapState();

    const [competitors, setCompetitors] = useState<Competitor[]>([]);
    const [isFetching, setIsFetching] = useState(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        if (!county) {
            setCompetitors([]);
            setError(null);
            return;
        }

        let cancelled = false;

        async function load() {
            if (!county) return;
            setIsFetching(true);
            setError(null);
            try {
                const results = await fetchCompetitors(county.name, county.state, businessType ?? undefined);
                if (!cancelled) setCompetitors(results);
            } catch (err) {
                if (!cancelled) {
                    setError(err instanceof Error ? err.message : "Unable to fetch competitor data.");
                    setCompetitors([]);
                }
            } finally {
                if (!cancelled) setIsFetching(false);
            }
        }

        void load();
        return () => { cancelled = true; };
    }, [county, businessType]);

    if (!county) {
        return <Notice>No county selected.</Notice>;
    }

    if (isFetching) {
        return (
            <div className="p-5 flex flex-col gap-2">
                {Array.from({ length: 6 }, (_, i) => (
                    <div key={i} className="h-14 rounded-md bg-slate-100 animate-pulse" />
                ))}
            </div>
        );
    }

    if (error) {
        return (
            <Notice tone="error">
                <p className="font-semibold">Competitor data unavailable</p>
                <p className="text-xs mt-1">
                    The competition service isn't reachable right now ({error}).
                </p>
            </Notice>
        );
    }

    if (competitors.length === 0) {
        return <Notice>No competitor data available for {county.label}.</Notice>;
    }

    return (
        <div className="flex flex-col gap-2 p-5">
            <div className="flex items-center gap-2 text-sm mb-1">
                <span className="font-semibold text-slate-800">Top competitors</span>
                <span className="h-3.5 border-l border-slate-300" />
                <span className="text-slate-500 truncate">{county.label}</span>
            </div>
            {competitors.map((competitor) => (
                <CompetitorCard key={`${competitor.name}-${competitor.rank}`} competitor={competitor} />
            ))}
        </div>
    );
}
