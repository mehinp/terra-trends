import { useMapState } from "@/Map";
import { countyFromArea } from "@/lib/mapCounty";
import { VALID_HORIZONS, VALID_SECTORS } from "@/constants/sectors";
import type { InferenceRequest, RankedCounty } from "@/types/businesses";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useViewportHeight } from "@/hooks/use-mobile";
import { setMapInsets } from "@/lib/mapInsets";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BusinessesTab } from "@/components/BusinessesTab";
import { STATE_NAMES } from "@/lib/nationalData";
import { formatRelativeTime } from "@/lib/searchHistory";
import { averageBusiness, sectorStandings, type SectorStanding } from "@/lib/sectorStrengths";
import { WhyPanel } from "@/components/WhyPanel";
import { scoreColor, tierStyle } from "@/lib/colors";

function statusMessage(status: string, notes: string): { label: string; detail: string } | null {
	if (status === "ok" && notes.trim() === "") return null;
	if (status === "ok" && notes.includes("pop_dampened")) {
		return {
			label: "Small market",
			detail: "Population under 40,000. Revenue potential and sector data may be limited compared to larger markets.",
		};
	}
	if (status === "excluded") {
		return {
			label: "Below your minimum market size",
			detail: "This county has fewer people than the minimum set for this search, so it is not ranked. Start a new search with a lower minimum to include it.",
		};
	}
	if (status === "error") {
		return {
			label: "Insufficient data",
			detail: "No sector forecast is available for this county, so it is not ranked.",
		};
	}
	return { label: `Status: ${status}`, detail: notes };
}

const SideBarTabNames = {
	overview: "Overview",
	businesses: "Competitors",
} as const;

type SidebarTab = keyof typeof SideBarTabNames;

type FormErrors = Partial<Record<keyof InferenceRequest, string>>;

function validateInferenceForm(form: {
	sector: string;
	revenue: string;
	employee_count: string;
	founding_year: string;
	horizon: "1y" | "3y" | "5y";
}): FormErrors {
	const errors: FormErrors = {};

	if (!VALID_SECTORS.includes(form.sector as (typeof VALID_SECTORS)[number])) {
		errors.sector = "Please select a valid sector.";
	}

	if (!VALID_HORIZONS.includes(form.horizon)) {
		errors.horizon = "Please select a valid forecast horizon.";
	}

	const currentYear = new Date().getFullYear();
	const wholeNumber = (text: string) => text.trim() !== "" && Number.isInteger(Number(text));

	if (!wholeNumber(form.revenue) || Number(form.revenue) <= 0) {
		errors.revenue = "Enter annual revenue as a whole number above 0.";
	}

	if (!wholeNumber(form.employee_count) || Number(form.employee_count) < 1) {
		errors.employee_count = "Enter at least 1 employee.";
	}

	const foundingYear = Number(form.founding_year);
	if (!wholeNumber(form.founding_year) || foundingYear < 1800 || foundingYear > currentYear) {
		errors.founding_year = `Enter a year between 1800 and ${currentYear}.`;
	}

	return errors;
}

function formatPercent(value: number): string {
	return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

function formatDecimalPercent(value: number): string {
	return `${(value * 100).toFixed(1)}%`;
}

function formatCurrency(value: number): string {
	return new Intl.NumberFormat("en-US", {
		style: "currency",
		currency: "USD",
		notation: value >= 1_000_000 ? "compact" : "standard",
		maximumFractionDigits: value >= 1_000_000 ? 2 : 0,
	}).format(value);
}

/** "Top 0.2%" below 1%, whole percents above. */
function formatTopShare(rank: number, total: number): string {
	const pct = (rank / total) * 100;
	return pct < 1 ? `Top ${Math.max(0.1, Math.ceil(pct * 10) / 10).toFixed(1)}%` : `Top ${Math.ceil(pct)}%`;
}

function formatMarketSize(minPopulation: number): string {
	if (minPopulation <= 0) return "Any size";
	const short = minPopulation >= 1_000_000 ? `${minPopulation / 1_000_000}M` : `${minPopulation / 1000}k`;
	return `${short}+ people`;
}

function formatPopulation(value: number): string {
	return new Intl.NumberFormat("en-US", { notation: value >= 10_000 ? "compact" : "standard", maximumFractionDigits: 1 }).format(value);
}

/* ------------------------------------------------------------------------- */
/* Small building blocks                                                      */
/* ------------------------------------------------------------------------- */

/** K2-inspired mark: a steep pyramid peak with its left-ridge shoulder, snowcap, and a paler peak behind. */
function LogoMark({ className = "w-6 h-6" }: { className?: string }) {
	return (
		<svg viewBox="0 0 24 24" className={className} aria-hidden="true">
			<path d="M11 21 L17 11.5 L19 13 L23 21 Z" fill="#fdba74" />
			<path d="M1 21 L6.5 13.5 L8.5 12.8 L12 3.5 L14 6.5 L15.2 6.8 L20 21 Z" fill="#fb923c" />
			<path d="M9.6 9.6 L12 3.5 L14 6.5 L15.2 6.8 L15.9 9 L14.3 8.2 L13.1 9.4 L11.8 8.1 L10.6 9.8 Z" fill="#ffffff" />
		</svg>
	);
}

function Brand({ onCollapse, onBack }: { onCollapse: () => void; onBack: (() => void) | null }) {
	return (
		<div className="bg-teal-700 px-6 pt-5 pb-5 shrink-0">
			<div className="flex items-start justify-between">
				{onBack ? (
					<button
						type="button"
						onClick={onBack}
						title="Back (⌘[)"
						className="-mt-1 -ml-2 h-7 pl-1.5 pr-2.5 flex items-center gap-1 rounded-md text-xs font-semibold text-white/80 hover:text-white hover:bg-white/10 transition-colors"
					>
						<svg viewBox="0 0 20 20" className="w-4 h-4" fill="none">
							<path d="M16 10H4.5M9 5l-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
						</svg>
						Back
					</button>
				) : (
					<span className="block w-6 h-[3px] mt-1.5 bg-orange-400" />
				)}
				<button
					type="button"
					onClick={onCollapse}
					title="Collapse sidebar (⌘B)"
					className="-mt-1 -mr-2 w-7 h-7 flex items-center justify-center text-white/50 hover:text-white hover:bg-white/10 rounded-md transition-colors"
				>
					<svg viewBox="0 0 20 20" className="w-4 h-4" fill="none">
						<path d="m12 5-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
					</svg>
				</button>
			</div>
			<p className="text-white font-bold text-[32px] leading-none tracking-[-0.02em] mt-2 whitespace-nowrap">
				TerraTrends
			</p>
		</div>
	);
}

/** Inline items separated by thin vertical rules. */
function Meta({ items, className = "", divider = "border-slate-300" }: { items: React.ReactNode[]; className?: string; divider?: string }) {
	return (
		<div className={`flex items-center min-w-0 ${className}`}>
			{items.filter(Boolean).map((item, i) => (
				<span key={i} className={`whitespace-nowrap ${i > 0 ? `ml-2 pl-2 border-l ${divider}` : ""}`}>
					{item}
				</span>
			))}
		</div>
	);
}

function TierBadge({ tier }: { tier: string }) {
	if (!tier) return null;
	const s = tierStyle(tier);
	return (
		<span
			className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[11px] font-semibold whitespace-nowrap"
			style={{ background: s.bg, color: s.text }}
		>
			<span className="w-1.5 h-1.5 rounded-full" style={{ background: s.dot }} />
			{tier}
		</span>
	);
}

function Field({ label, error, children }: React.PropsWithChildren<{ label: string; error?: string }>) {
	return (
		<label className="flex flex-col gap-1.5">
			<span className="text-sm font-semibold text-slate-800">{label}</span>
			{children}
			{error && <span className="text-xs text-red-600">{error}</span>}
		</label>
	);
}

const inputClass =
	"h-11 w-full rounded-md bg-white border border-slate-300 px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-teal-700 focus:ring-2 focus:ring-teal-700/20 transition-colors";

function Spinner({ className = "" }: { className?: string }) {
	return <span className={`inline-block w-4 h-4 rounded-full border-2 border-white/30 border-t-white animate-spin ${className}`} />;
}

/* ------------------------------------------------------------------------- */
/* Form                                                                       */
/* ------------------------------------------------------------------------- */

function SearchHistory() {
	const { searchHistory, runInference, isRunningInference, removeSearch, clearSearchHistory } = useMapState();
	const [, setTick] = useState(0);

	// Keep the relative timestamps fresh while the form is open.
	useEffect(() => {
		const timer = window.setInterval(() => setTick((t) => t + 1), 30_000);
		return () => window.clearInterval(timer);
	}, []);

	if (searchHistory.length === 0) return null;

	return (
		<section className="flex flex-col gap-2">
			<div className="flex items-center justify-between">
				<h3 className="text-sm font-semibold text-slate-800">History</h3>
				<button
					type="button"
					onClick={clearSearchHistory}
					className="text-xs font-medium text-slate-500 hover:text-slate-800 transition-colors"
				>
					Clear
				</button>
			</div>
			<ul className="flex flex-col gap-1.5">
				{searchHistory.map((entry) => (
					<li key={entry.id} className="group relative">
						<button
							type="button"
							disabled={isRunningInference}
							onClick={() => void runInference(entry.inputs)}
							title="Run again"
							className="w-full text-left rounded-md border border-slate-200 bg-white px-3 py-2.5 pr-9 hover:border-teal-700/40 hover:bg-stone-50 disabled:opacity-60 disabled:cursor-wait transition-colors"
						>
							<div className="flex items-baseline justify-between gap-3">
								<p className="text-sm font-semibold text-slate-900 truncate" title={entry.inputs.sector}>
									{entry.inputs.sector}
								</p>
								<span className="text-[11px] text-slate-400 shrink-0 tabular">{formatRelativeTime(entry.at)}</span>
							</div>
							<Meta
								className="text-[11px] text-slate-500 tabular mt-0.5"
								items={[
									formatCurrency(entry.inputs.revenue),
									`${entry.inputs.employee_count} staff`,
									`est. ${entry.inputs.founding_year}`,
									entry.inputs.horizon,
									...(entry.inputs.min_population !== undefined ? [formatMarketSize(entry.inputs.min_population)] : []),
								]}
							/>
							{entry.top && (
								<Meta
									className="text-[11px] text-slate-500 mt-1"
									items={[
										<span key="c">Top: <span className="font-semibold text-slate-700">{entry.top.county}</span></span>,
										<span key="s" className="tabular">{entry.top.score.toFixed(1)}</span>,
									]}
								/>
							)}
						</button>
						<button
							type="button"
							onClick={() => removeSearch(entry.id)}
							title="Remove from history"
							aria-label={`Remove ${entry.inputs.sector} from history`}
							className="absolute top-2 right-1.5 w-6 h-6 rounded-md flex items-center justify-center text-slate-400 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-slate-800 hover:bg-slate-100 transition-opacity"
						>
							<svg viewBox="0 0 20 20" className="w-3.5 h-3.5" fill="none">
								<path d="m6 6 8 8M14 6l-8 8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
							</svg>
						</button>
					</li>
				))}
			</ul>
		</section>
	);
}

function InferenceForm() {
	const { runInference, isRunningInference, inferenceError } = useMapState();

	const { formDraft: form, setFormDraft: setForm, nationalData } = useMapState();
	const marketSize = nationalData?.scoring.market_size;
	const minPopulation = form.min_population !== "" ? form.min_population : String(marketSize?.default_min_population ?? "");

	const [errors, setErrors] = useState<FormErrors>({});

	async function handleSubmit(e: React.FormEvent) {
		e.preventDefault();

		const validationErrors = validateInferenceForm(form);
		setErrors(validationErrors);

		if (Object.keys(validationErrors).length > 0) {
			return;
		}

		await runInference({
			sector: form.sector,
			revenue: Number(form.revenue),
			employee_count: Number(form.employee_count),
			founding_year: Number(form.founding_year),
			horizon: form.horizon,
			min_population: minPopulation === "" ? undefined : Number(minPopulation),
		});
	}

	return (
		<div className="flex-1 overflow-y-auto thin-scroll px-6 py-6 flex flex-col gap-6 fade-up">
			<div className="flex flex-col gap-2">
				<h2 className="text-xl font-bold text-slate-900 tracking-tight leading-tight">
					Model inputs
				</h2>
			</div>

			<form className="flex flex-col gap-4" onSubmit={handleSubmit}>
				<Field label="Sector" error={errors.sector}>
					<div className="relative">
						<select
							className={`${inputClass} appearance-none pr-9 cursor-pointer ${form.sector ? "" : "text-slate-400"}`}
							value={form.sector}
							onChange={(e) => setForm((prev) => ({ ...prev, sector: e.target.value }))}
						>
							<option value="">Select a sector</option>
							{VALID_SECTORS.map((sector) => (
								<option key={sector} value={sector}>{sector}</option>
							))}
						</select>
						<svg viewBox="0 0 20 20" className="w-4 h-4 text-slate-500 absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none" fill="none">
							<path d="m6 8 4 4 4-4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
						</svg>
					</div>
				</Field>

				<Field label="Annual revenue" error={errors.revenue}>
					<div className="relative">
						<span className="absolute left-3.5 top-1/2 -translate-y-1/2 text-sm text-slate-500">$</span>
						<input
							className={`${inputClass} pl-7 tabular`}
							type="number"
							step="1"
							value={form.revenue}
							onChange={(e) => setForm((prev) => ({ ...prev, revenue: e.target.value }))}
							placeholder="150000"
						/>
					</div>
				</Field>

				<div className="grid grid-cols-2 gap-3">
					<Field label="Employees" error={errors.employee_count}>
						<input
							className={`${inputClass} tabular`}
							type="number"
							step="1"
							value={form.employee_count}
							onChange={(e) => setForm((prev) => ({ ...prev, employee_count: e.target.value }))}
							placeholder="8"
						/>
					</Field>
					<Field label="Founded" error={errors.founding_year}>
						<input
							className={`${inputClass} tabular`}
							type="number"
							step="1"
							value={form.founding_year}
							onChange={(e) => setForm((prev) => ({ ...prev, founding_year: e.target.value }))}
							placeholder="2020"
						/>
					</Field>
				</div>

				<Field label="Forecast horizon" error={errors.horizon}>
					<div className="grid grid-cols-3 gap-1 p-1 rounded-md bg-slate-100">
						{VALID_HORIZONS.map((horizon) => (
							<button
								key={horizon}
								type="button"
								onClick={() => setForm((prev) => ({ ...prev, horizon }))}
								className={`h-9 rounded-sm text-sm font-semibold transition-all ${
									form.horizon === horizon
										? "bg-white text-teal-700 shadow-soft"
										: "text-slate-500 hover:text-slate-800"
								}`}
							>
								{horizon.replace("y", " year")}{horizon !== "1y" ? "s" : ""}
							</button>
						))}
					</div>
				</Field>

				{marketSize && (
					<Field label="Minimum market size">
						<select
							className={inputClass}
							value={minPopulation}
							onChange={(e) => setForm((prev) => ({ ...prev, min_population: e.target.value }))}
						>
							{marketSize.options.map((option) => (
								<option key={option} value={option}>
									{option === 0 ? "Any size (rank every county)" : `${option.toLocaleString()}+ people`}
								</option>
							))}
						</select>
						<span className="text-xs text-slate-500 leading-relaxed">
							Counties with fewer people are scored but left out of the ranking.
						</span>
					</Field>
				)}

				<button
					type="submit"
					disabled={isRunningInference}
					className="mt-2 h-12 rounded-md font-semibold text-sm text-white bg-teal-700 hover:bg-teal-800 shadow-soft disabled:opacity-60 disabled:cursor-wait transition-all flex items-center justify-center gap-2"
				>
					{isRunningInference ? (<><Spinner /> Scoring 3,118 counties…</>) : "Run model"}
				</button>
			</form>

			{inferenceError && (
				<div className="rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-700">
					{inferenceError}
				</div>
			)}

			<SearchHistory />

			<div className="mt-auto grid grid-cols-3 gap-2 pt-4 border-t border-slate-200">
				{[
					["3,118", "counties"],
					["20", "sectors"],
					["LSTM", "+ survival"],
				].map(([big, small]) => (
					<div key={small}>
						<p className="text-slate-900 font-semibold text-sm tabular">{big}</p>
						<p className="text-slate-500 text-[11px]">{small}</p>
					</div>
				))}
			</div>
		</div>
	);
}

/* ------------------------------------------------------------------------- */
/* Ranked list                                                                */
/* ------------------------------------------------------------------------- */

function RankedCountyRow({ county, onSelect }: { county: RankedCounty; onSelect: () => void }) {
	const color = scoreColor(county.score);
	return (
		<button
			type="button"
			onClick={onSelect}
			className="group w-full text-left flex items-center gap-3 px-3 py-3 rounded-md hover:bg-stone-100 transition-colors"
		>
			<span className="w-9 text-right text-xs font-medium text-slate-400 tabular group-hover:text-teal-700 shrink-0">
				{county.rank}
			</span>
			<div className="flex-1 min-w-0">
				<div className="flex items-center gap-2">
					<p className="text-sm font-semibold text-slate-800 truncate">{county.county}</p>
					{county.notes.includes("pop_dampened") && (
						<span className="text-[10px] font-semibold text-amber-600 shrink-0" title="Small market (population under 40,000)">
							SMALL
						</span>
					)}
				</div>
				<div className="flex items-center gap-2 mt-1">
					<div className="h-1 flex-1 bg-slate-100 overflow-hidden">
						<div className="h-full bg-teal-600" style={{ width: `${Math.max(county.score, 2)}%` }} />
					</div>
					<span className="text-[11px] text-slate-500 tabular w-16 text-right shrink-0 whitespace-nowrap">
						{formatPopulation(county.population)} pop
					</span>
				</div>
			</div>
			<div className="flex flex-col items-end shrink-0 w-14">
				<span className="flex items-center gap-1.5 font-semibold text-sm text-slate-900 tabular">
					<span className="w-2 h-2 rounded-full ring-1 ring-slate-900/15" style={{ background: color }} />
					{county.score.toFixed(1)}
				</span>
				<span className="text-[10px] text-slate-400">score</span>
			</div>
			<svg viewBox="0 0 20 20" className="w-4 h-4 text-slate-300 group-hover:text-teal-700 shrink-0 transition-transform group-hover:translate-x-0.5" fill="none">
				<path d="m8 5 5 5-5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
			</svg>
		</button>
	);
}

const PAGE_SIZE = 100;

function RankedCountiesList() {
	const { rankedCounties, focusState, nationalData, setCounty } = useMapState();
	const [shown, setShown] = useState(PAGE_SIZE);

	// Rankings are national; focusing a state shows that state's counties in rank order.
	const visible = useMemo(
		() => rankedCounties.filter((c) => c.status === "ok" && (!focusState || c.state === focusState)),
		[rankedCounties, focusState],
	);

	const tierCounts = useMemo(() => {
		const counts: Record<string, number> = {};
		for (const c of visible) counts[c.tier] = (counts[c.tier] ?? 0) + 1;
		return counts;
	}, [visible]);

	useEffect(() => setShown(PAGE_SIZE), [visible]);

	if (rankedCounties.length === 0) return null;

	const select = (fips: string) => {
		const index = nationalData?.areaByFips.get(fips);
		if (nationalData && index !== undefined) {
			setCounty(countyFromArea(nationalData.areas[index]), { zoom: true });
		}
	};

	const top = visible[0];

	return (
		<div className="flex-1 overflow-y-auto thin-scroll fade-up">
			{top && (
				<div className="px-5 pt-5">
					<button
						type="button"
						onClick={() => select(top.fips)}
						className="w-full text-left p-4 bg-teal-700 hover:bg-teal-800 shadow-soft transition-colors"
					>
						<Meta
							className="text-sm font-semibold text-orange-300 leading-none"
							divider="border-orange-300/40"
							items={["Rank 1", focusState ? STATE_NAMES[focusState] ?? focusState : "US"]}
						/>
						<div className="flex items-end justify-between mt-2 gap-3">
							<div className="min-w-0">
								<p className="text-xl font-bold text-white truncate">{top.county}</p>
								<Meta
									className="text-xs text-slate-300 mt-1 tabular"
									divider="border-white/25"
									items={[
										`${formatDecimalPercent(top.survival_prob)} survival`,
										`${formatPercent(top.sector_growth_pct)} sector growth`,
									]}
								/>
							</div>
							<p className="text-4xl font-bold text-orange-400 tabular leading-none">{top.score.toFixed(0)}</p>
						</div>
					</button>
				</div>
			)}

			<div className="px-5 pt-4 flex flex-wrap gap-1.5">
				{["Strong Expand", "Cautious Expand", "Watch", "Avoid"].map((tier) =>
					tierCounts[tier] ? (
						<span key={tier} className="inline-flex items-center gap-1.5">
							<TierBadge tier={tier} />
							<span className="text-[11px] text-slate-400 tabular -ml-0.5 mr-1">{tierCounts[tier].toLocaleString()}</span>
						</span>
					) : null,
				)}
			</div>

			<div className="px-5 pt-5 pb-2 flex items-center justify-between">
				<p className="text-sm font-semibold text-slate-800">
					{focusState ? STATE_NAMES[focusState] ?? focusState : "All US counties"}
				</p>
				<p className="text-xs text-slate-500 tabular">{visible.length.toLocaleString()} ranked</p>
			</div>

			<div className="px-2 pb-4">
				{visible.slice(0, shown).map((county) => (
					<RankedCountyRow key={county.id} county={county} onSelect={() => select(county.fips)} />
				))}
				{shown < visible.length && (
					<button
						type="button"
						onClick={() => setShown((n) => n + PAGE_SIZE)}
						className="mt-2 mx-3 w-[calc(100%-1.5rem)] h-10 rounded-md border border-slate-300 text-sm font-medium text-slate-700 hover:bg-slate-50 transition-colors"
					>
						Show {Math.min(PAGE_SIZE, visible.length - shown)} more
					</button>
				)}
			</div>
		</div>
	);
}

/* ------------------------------------------------------------------------- */
/* County detail                                                              */
/* ------------------------------------------------------------------------- */

function ScoreRing({ score }: { score: number }) {
	const r = 34;
	const c = 2 * Math.PI * r;
	return (
		<div className="relative w-24 h-24 shrink-0">
			<svg viewBox="0 0 80 80" className="w-full h-full -rotate-90">
				<circle cx="40" cy="40" r={r} stroke="#e2e8f0" strokeWidth="7" fill="none" />
				<circle
					cx="40" cy="40" r={r}
					stroke="#0f766e"
					strokeWidth="7"
					fill="none"
					strokeLinecap="round"
					strokeDasharray={c}
					strokeDashoffset={c * (1 - Math.max(score, 1) / 100)}
					style={{ transition: "stroke-dashoffset 0.8s cubic-bezier(0.2,0.8,0.2,1)" }}
				/>
			</svg>
			<div className="absolute inset-0 flex flex-col items-center justify-center">
				<span className="text-2xl font-bold text-slate-900 tabular leading-none">{score.toFixed(0)}</span>
				<span className="text-[10px] text-slate-400 mt-1">of 100</span>
			</div>
		</div>
	);
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: "up" | "down" }) {
	return (
		<div className="border-t-2 border-slate-900 pt-2 pb-1">
			<p
				className={`text-xl font-bold tabular tracking-tight ${
					tone === "up" ? "text-teal-700" : tone === "down" ? "text-orange-700" : "text-slate-900"
				}`}
			>
				{value}
			</p>
			<p className="text-xs font-semibold text-slate-600 mt-0.5">{label}</p>
		</div>
	);
}

function OutlookBar({ result }: { result: RankedCounty }) {
	const parts = [
		{ key: "Shrinking", value: result.p_shrinking, color: "#c2410c" },
		{ key: "Flat", value: result.p_flat, color: "#fdba74" },
		{ key: "Moderate", value: result.p_moderate, color: "#5eead4" },
		{ key: "Strong", value: result.p_strong, color: "#0d9488" },
	];
	const total = parts.reduce((s, p) => s + p.value, 0);
	if (!(total > 0)) return null;
	return (
		<div className="rounded-md bg-white border border-slate-200 shadow-soft p-4">
			<p className="text-sm font-semibold text-slate-800">Sector outlook</p>
			<div className="flex h-3 overflow-hidden mt-3 gap-0.5">
				{parts.map((p) => (
					<div key={p.key} style={{ width: `${(p.value / total) * 100}%`, background: p.color }} />
				))}
			</div>
			<div className="grid grid-cols-4 mt-3 gap-1">
				{parts.map((p) => (
					<div key={p.key}>
						<div className="flex items-center gap-1.5">
							<span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
							<span className="text-[11px] text-slate-500">{p.key}</span>
						</div>
						<p className="text-sm font-semibold text-slate-900 tabular mt-0.5">{Math.round((p.value / total) * 100)}%</p>
					</div>
				))}
			</div>
		</div>
	);
}

function GdpChart({ areaFips }: { areaFips: string }) {
	const { nationalData } = useMapState();
	const index = nationalData?.areaByFips.get(areaFips);
	const area = nationalData && index !== undefined ? nationalData.areas[index] : undefined;
	if (!nationalData || !area) return null;

	const data = nationalData.gdpYears.map((year, i) => ({
		year: String(year),
		gdpChange: area.gdp[i],
	}));
	const hasNegative = data.some((d) => (d.gdpChange ?? 0) < 0);

	return (
		<div className="rounded-md bg-white border border-slate-200 shadow-soft p-4">
			<p className="text-sm font-semibold text-slate-800 mb-3">Real GDP growth</p>
			<ResponsiveContainer width="100%" aspect={1.9}>
				<LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -20 }}>
					<CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
					<XAxis
						dataKey="year"
						interval={0}
						tickFormatter={(year: string) => `'${year.slice(2)}`}
						tick={{ fontSize: 11, fill: "#64748b" }}
						axisLine={false}
						tickLine={false}
					/>
					<YAxis tick={{ fontSize: 11, fill: "#64748b" }} tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false} />
					<Tooltip
						formatter={(v: number) => [`${v}%`, "GDP change"]}
						contentStyle={{ borderRadius: 6, border: "1px solid #e2e8f0", fontSize: 12, boxShadow: "0 8px 24px rgba(15,23,42,0.08)" }}
					/>
					{hasNegative && <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />}
					<Line
						type="monotone"
						dataKey="gdpChange"
						stroke="#0f766e"
						strokeWidth={2}
						dot={{ r: 3, fill: "#0f766e", strokeWidth: 0 }}
						activeDot={{ r: 5 }}
						connectNulls
					/>
				</LineChart>
			</ResponsiveContainer>
		</div>
	);
}

const BEST_SECTOR_COUNT = 5;

// A county's own best sectors are worth showing whatever its size, so the profile ranks every county.
const PROFILE_INPUTS: InferenceRequest = { ...averageBusiness(VALID_SECTORS[0], "3y"), min_population: 0 };

/** The county's national rank in every sector. */
function useSectorStandings(areaFips: string | null, inputs: InferenceRequest) {
	const [state, setState] = useState<{ key: string; standings: SectorStanding[] | null; error: boolean }>({
		key: "",
		standings: null,
		error: false,
	});
	const key = areaFips ? `${areaFips}|${JSON.stringify(inputs)}` : "";

	useEffect(() => {
		if (!areaFips) return;
		let cancelled = false;
		sectorStandings(inputs)
			.then((byArea) => !cancelled && setState({ key, standings: byArea.get(areaFips) ?? [], error: false }))
			.catch(() => !cancelled && setState({ key, standings: null, error: true }));
		return () => { cancelled = true; };
	}, [inputs, areaFips, key]);

	return state.key === key ? state : { standings: null, error: false };
}

function SectorRow({ position, standing, onSelect }: { position: number; standing: SectorStanding; onSelect: () => void }) {
	return (
		<button
			type="button"
			onClick={onSelect}
			title={`Use ${standing.sector} in the model`}
			className="group w-full text-left flex items-center gap-3 rounded-md px-2.5 py-2 hover:bg-stone-100 transition-colors"
		>
			<span className="w-5 text-right text-xs font-medium text-slate-400 tabular shrink-0">{position}</span>
			<div className="flex-1 min-w-0">
				<div className="flex items-baseline justify-between gap-2">
					<p className="text-sm font-medium text-slate-800 truncate group-hover:text-teal-800">{standing.sector}</p>
					<span className="text-xs font-semibold text-slate-900 tabular shrink-0">#{standing.rank.toLocaleString()}</span>
				</div>
				<div className="flex items-center gap-2 mt-1">
					<div className="h-1 flex-1 bg-slate-100 overflow-hidden">
						<div className="h-full bg-teal-600" style={{ width: `${Math.max(2, (1 - standing.percentile) * 100)}%` }} />
					</div>
					<span className="text-[11px] text-slate-500 tabular w-16 text-right shrink-0">
						{formatTopShare(standing.rank, standing.total)}
					</span>
				</div>
			</div>
		</button>
	);
}

function BestSectors({ areaFips, onPick }: { areaFips: string; onPick: (sector: string) => void }) {
	const { standings, error } = useSectorStandings(areaFips, PROFILE_INPUTS);
	const [showAll, setShowAll] = useState(false);
	if (error) return null;
	const visible = showAll ? standings ?? [] : (standings ?? []).slice(0, BEST_SECTOR_COUNT);

	return (
		<div className="rounded-md bg-white border border-slate-200 shadow-soft p-4">
			<div className="flex items-baseline justify-between">
				<p className="text-sm font-semibold text-slate-800">Best sectors</p>
				<p className="text-[11px] text-slate-400">National rank, 3y outlook</p>
			</div>
			{!standings ? (
				<div className="flex flex-col gap-2 mt-3">
					{Array.from({ length: BEST_SECTOR_COUNT }, (_, i) => (
						<div key={i} className="h-10 rounded-md bg-slate-100 animate-pulse" />
					))}
				</div>
			) : standings.length === 0 ? (
				<p className="text-sm text-slate-500 mt-2">No sector forecasts for this county.</p>
			) : (
				<>
					<div className="flex flex-col gap-0.5 mt-2 -mx-2.5">
						{visible.map((s, i) => (
							<SectorRow key={s.sector} position={i + 1} standing={s} onSelect={() => onPick(s.sector)} />
						))}
					</div>
					{standings.length > BEST_SECTOR_COUNT && (
						<button
							type="button"
							onClick={() => setShowAll((v) => !v)}
							className="mt-2 text-xs font-medium text-teal-700 hover:text-teal-600"
						>
							{showAll ? "Show top 5" : `Show all ${standings.length}`}
						</button>
					)}
				</>
			)}
		</div>
	);
}

/** County view when no model run is active: what the county is strongest at. */
function CountyProfile() {
	const { county, clearCounty, setCounty, nationalData, setFormDraft } = useMapState();
	if (!county) return null;
	const index = county.areaFips ? nationalData?.areaByFips.get(county.areaFips) : undefined;
	const area = index !== undefined ? nationalData?.areas[index] : undefined;

	const pick = (sector: string) => {
		setFormDraft((f) => ({ ...f, sector }));
		clearCounty();
	};

	return (
		<div className="flex-1 flex flex-col min-h-0" key={county.areaFips ?? county.label}>
			<div className="px-5 pt-4 pb-4 border-b border-slate-200 fade-up">
				<button
					type="button"
					onClick={clearCounty}
					className="inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:text-teal-600 transition-colors"
				>
					<svg viewBox="0 0 20 20" className="w-3.5 h-3.5" fill="none">
						<path d="m12 5-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
					</svg>
					Model inputs
				</button>
				<div className="flex items-end justify-between gap-3 mt-2">
					<div className="min-w-0">
						<h2 className="text-2xl font-bold text-slate-900 tracking-tight truncate">{county.name}</h2>
						<Meta
							className="text-sm text-slate-500 mt-0.5"
							items={[
								county.state ? STATE_NAMES[county.state] ?? county.state : county.label,
								area?.pop ? `${formatPopulation(Math.round(area.pop))} people` : null,
							]}
						/>
					</div>
					<button
						type="button"
						onClick={() => setCounty(county, { zoom: true })}
						title="Zoom to county"
						className="shrink-0 w-9 h-9 rounded-md border border-slate-200 bg-white shadow-soft text-slate-500 hover:text-teal-700 hover:border-teal-700/30 flex items-center justify-center transition-colors"
					>
						<svg viewBox="0 0 20 20" className="w-4 h-4" fill="none">
							<circle cx="10" cy="10" r="6" stroke="currentColor" strokeWidth="1.6" />
							<circle cx="10" cy="10" r="1.8" fill="currentColor" />
							<path d="M10 1.5v3M10 15.5v3M1.5 10h3M15.5 10h3" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
						</svg>
					</button>
				</div>
			</div>
			<div className="flex-1 overflow-y-auto thin-scroll fade-up">
				<div className="flex flex-col gap-3 p-5">
					{county.areaFips ? (
						<BestSectors areaFips={county.areaFips} onPick={pick} />
					) : (
						<p className="text-sm text-slate-500">No data for this county.</p>
					)}
					<p className="text-xs text-slate-500 px-1">Select a sector to use it in the model.</p>
					{county.areaFips && <GdpChart areaFips={county.areaFips} />}
				</div>
			</div>
		</div>
	);
}

function CountyOverview({ result, areaFips }: { result: RankedCounty; areaFips: string | null }) {
	const { rankedCounties } = useMapState();
	const total = rankedCounties.filter((c) => c.status === "ok").length;
	const warning = statusMessage(result.status, result.notes);

	return (
		<div className="flex flex-col gap-3 p-5">
			{result.status === "ok" ? (
				<div className="flex items-center gap-5 rounded-md p-4 bg-white border border-slate-200 shadow-soft">
					<ScoreRing score={result.score} />
					<div className="flex flex-col gap-2 min-w-0">
						<TierBadge tier={result.tier} />
						<p className="text-slate-900">
							<span className="text-3xl font-bold tabular text-orange-700">#{result.rank.toLocaleString()}</span>
							<span className="text-slate-500 text-sm"> of {total.toLocaleString()}</span>
						</p>
						{total > 0 && (
							<p className="text-xs text-slate-500">{formatTopShare(result.rank, total)} nationally</p>
						)}
					</div>
				</div>
			) : (
				<div className="rounded-md p-4 bg-white border border-slate-200 shadow-soft">
					<p className="text-lg font-bold text-slate-900">Not ranked</p>
					<p className="text-xs text-slate-500 mt-0.5">
						Compared against {total.toLocaleString()} ranked counties, this one is left out.
					</p>
				</div>
			)}

			{warning && (
				<div className="rounded-md border border-amber-200 bg-amber-50 p-3.5 text-sm">
					<p className="font-semibold text-amber-800">{warning.label}</p>
					<p className="text-amber-800/80 text-xs mt-0.5 leading-relaxed">{warning.detail}</p>
				</div>
			)}

			<div className="grid grid-cols-2 gap-x-5 gap-y-4 py-2">
				<Stat label="Survival probability" value={formatDecimalPercent(result.survival_prob)} />
				<Stat label="Projected revenue" value={result.projected_revenue > 0 ? formatCurrency(result.projected_revenue) : "—"} />
				<Stat
					label="Sector growth"
					value={formatPercent(result.sector_growth_pct)}
					tone={result.sector_growth_pct >= 0 ? "up" : "down"}
				/>
				<Stat
					label="Annual growth"
					value={formatPercent(result.annual_growth_rate)}
					tone={result.annual_growth_rate >= 0 ? "up" : "down"}
				/>
				<Stat label="Population" value={result.population.toLocaleString()} />
				<Stat label="Economic adj." value={`×${result.economic_adjustment.toFixed(2)}`} />
			</div>

			<OutlookBar result={result} />
			<WhyPanel result={result} />
			{areaFips && <GdpChart areaFips={areaFips} />}
		</div>
	);
}

function CountyDetail() {
	const { county, clearCounty, selectedCountyResult, setCounty, businessType } = useMapState();
	const [tab, setTab] = useState<SidebarTab>("overview");
	if (!county) return null;

	return (
		<div className="flex-1 flex flex-col min-h-0" key={county.areaFips ?? county.label}>
			<div className="px-5 pt-4 pb-4 border-b border-slate-200 fade-up">
				<button
					type="button"
					onClick={clearCounty}
					className="inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:text-teal-600 transition-colors"
				>
					<svg viewBox="0 0 20 20" className="w-3.5 h-3.5" fill="none">
						<path d="m12 5-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
					</svg>
					All counties
				</button>
				<div className="flex items-end justify-between gap-3 mt-2">
					<div className="min-w-0">
						<h2 className="text-2xl font-bold text-slate-900 tracking-tight truncate">{county.name}</h2>
						<Meta
							className="text-sm text-slate-500 mt-0.5 [&>span:last-child]:truncate"
							items={[county.state ? STATE_NAMES[county.state] ?? county.state : county.label, businessType]}
						/>
					</div>
					<button
						type="button"
						onClick={() => setCounty(county, { zoom: true })}
						title="Zoom to county"
						className="shrink-0 w-9 h-9 rounded-md border border-slate-200 bg-white shadow-soft text-slate-500 hover:text-teal-700 hover:border-teal-700/30 flex items-center justify-center transition-colors"
					>
						<svg viewBox="0 0 20 20" className="w-4 h-4" fill="none">
							<circle cx="10" cy="10" r="6" stroke="currentColor" strokeWidth="1.6" />
							<circle cx="10" cy="10" r="1.8" fill="currentColor" />
							<path d="M10 1.5v3M10 15.5v3M1.5 10h3M15.5 10h3" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
						</svg>
					</button>
				</div>

				<div className="grid grid-cols-2 gap-1 p-1 mt-4 rounded-md bg-slate-100">
					{(Object.keys(SideBarTabNames) as SidebarTab[]).map((key) => (
						<button
							key={key}
							type="button"
							onClick={() => setTab(key)}
							className={`h-8 rounded-sm text-xs font-semibold transition-all ${
								tab === key ? "bg-white text-teal-700 shadow-soft" : "text-slate-500 hover:text-slate-800"
							}`}
						>
							{SideBarTabNames[key]}
						</button>
					))}
				</div>
			</div>

			<div className="flex-1 overflow-y-auto thin-scroll fade-up">
				{tab === "overview" ? (
					selectedCountyResult ? (
						<CountyOverview result={selectedCountyResult} areaFips={county.areaFips} />
					) : (
						<p className="p-6 text-sm text-slate-500">No score: missing forecast data.</p>
					)
				) : (
					<BusinessesTab />
				)}
			</div>
		</div>
	);
}

/* ------------------------------------------------------------------------- */

function ResultsHeader() {
	const { inferenceInputs, clearInferenceResults, isAverageProfile } = useMapState();
	if (!inferenceInputs) return null;
	return (
		<div className="mx-5 mt-4 mb-1 flex items-center gap-3 rounded-md bg-stone-100 border border-stone-200 px-3.5 py-2.5">
			<div className="min-w-0 flex-1">
				<p className="text-sm font-semibold text-slate-900 truncate" title={inferenceInputs.sector}>{inferenceInputs.sector}</p>
				<Meta
					className="text-[11px] text-slate-500 tabular mt-0.5"
					items={
						isAverageProfile
							? ["Average business", inferenceInputs.horizon]
							: [
								formatCurrency(inferenceInputs.revenue),
								`${inferenceInputs.employee_count} staff`,
								`est. ${inferenceInputs.founding_year}`,
								inferenceInputs.horizon,
								...(inferenceInputs.min_population !== undefined ? [formatMarketSize(inferenceInputs.min_population)] : []),
							]
					}
				/>
			</div>
			<button
				type="button"
				onClick={clearInferenceResults}
				className="shrink-0 h-8 px-3 rounded-md text-xs font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 transition-colors"
			>
				New search
			</button>
		</div>
	);
}

const HORIZONS: InferenceRequest["horizon"][] = ["1y", "3y", "5y"];
const SECTORS_ALPHABETICAL = [...VALID_SECTORS].sort((a, b) => a.localeCompare(b));

/** Every sector; picking one ranks all counties for a typical business in it. */
function SectorBrowser() {
	const { runInference, isRunningInference, inferenceInputs, isAverageProfile, nationalData } = useMapState();
	const [horizon, setHorizon] = useState<InferenceRequest["horizon"]>(
		isAverageProfile && inferenceInputs ? inferenceInputs.horizon : "3y",
	);
	const [pending, setPending] = useState<string | null>(null);
	const [leaders, setLeaders] = useState<{ horizon: string; bySector: Record<string, string> } | null>(null);

	// The #1 county per sector, from the same all-sector scoring the county profile uses.
	useEffect(() => {
		if (!nationalData) return;
		let cancelled = false;
		sectorStandings(averageBusiness(VALID_SECTORS[0], horizon))
			.then((byArea) => {
				const bySector: Record<string, string> = {};
				for (const [fips, list] of byArea) {
					for (const s of list) {
						if (s.rank !== 1) continue;
						const index = nationalData.areaByFips.get(fips);
						if (index !== undefined) bySector[s.sector] = nationalData.areas[index].name;
					}
				}
				if (!cancelled) setLeaders({ horizon, bySector });
			})
			.catch(() => !cancelled && setLeaders({ horizon, bySector: {} }));
		return () => { cancelled = true; };
	}, [horizon, nationalData]);

	const activeSector = isAverageProfile && inferenceInputs?.horizon === horizon ? inferenceInputs.sector : null;
	const leaderOf = leaders?.horizon === horizon ? leaders.bySector : null;

	const pick = async (sector: string) => {
		if (isRunningInference) return;
		setPending(sector);
		await runInference(averageBusiness(sector, horizon), { average: true, view: "rankings" });
		setPending(null);
	};

	return (
		<div className="flex-1 flex flex-col min-h-0 fade-up">
			<div className="px-5 pt-5 pb-4 border-b border-slate-200 flex flex-col gap-3">
				<div className="flex items-baseline justify-between">
					<h2 className="text-xl font-bold text-slate-900 tracking-tight">Sectors</h2>
					<span className="text-[11px] text-slate-400">Average business</span>
				</div>
				<div className="grid grid-cols-3 gap-1 p-1 rounded-md bg-slate-100">
					{HORIZONS.map((h) => (
						<button
							key={h}
							type="button"
							onClick={() => setHorizon(h)}
							className={`h-8 rounded-sm text-xs font-semibold transition-all ${
								horizon === h ? "bg-white text-teal-700 shadow-soft" : "text-slate-500 hover:text-slate-800"
							}`}
						>
							{h.replace("y", " year")}{h !== "1y" ? "s" : ""}
						</button>
					))}
				</div>
			</div>
			<ul className="flex-1 overflow-y-auto thin-scroll p-2">
				{SECTORS_ALPHABETICAL.map((sector) => {
					const active = sector === activeSector;
					return (
						<li key={sector}>
							<button
								type="button"
								onClick={() => void pick(sector)}
								disabled={isRunningInference}
								className={`group w-full text-left flex items-center gap-3 rounded-md px-3 py-2.5 transition-colors disabled:cursor-wait ${
									active ? "bg-teal-50" : "hover:bg-stone-100"
								}`}
							>
								<div className="flex-1 min-w-0">
									<p className={`text-sm truncate ${active ? "font-semibold text-teal-800" : "font-medium text-slate-800"}`} title={sector}>
										{sector}
									</p>
									<p className="text-[11px] text-slate-500 truncate mt-0.5">
										{leaderOf ? (
											leaderOf[sector] ? <>#1 <span className="font-semibold text-slate-700">{leaderOf[sector]}</span></> : "No forecast"
										) : (
											<span className="inline-block h-2.5 w-24 rounded-sm bg-slate-100 animate-pulse align-middle" />
										)}
									</p>
								</div>
								{pending === sector ? (
									<span className="w-4 h-4 rounded-full border-2 border-slate-300 border-t-teal-700 animate-spin shrink-0" />
								) : (
									<svg viewBox="0 0 20 20" className={`w-4 h-4 shrink-0 transition-transform group-hover:translate-x-0.5 ${active ? "text-teal-700" : "text-slate-300 group-hover:text-teal-700"}`} fill="none">
										<path d="m8 5 5 5-5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
									</svg>
								)}
							</button>
						</li>
					);
				})}
			</ul>
		</div>
	);
}

const ACTIVITY_BAR_WIDTH = 52;
const MIN_WIDTH = 320;
const MAX_WIDTH = 640;
const DEFAULT_WIDTH = 400;
const COLLAPSE_BELOW = 220;
const WIDTH_KEY = "terratrends.sidebarWidth";
const OPEN_KEY = "terratrends.sidebarOpen";

function readStored(key: string): string | null {
	try {
		return window.localStorage.getItem(key);
	} catch {
		return null;
	}
}

function writeStored(key: string, value: string) {
	try {
		window.localStorage.setItem(key, value);
	} catch {
		/* storage unavailable: keep the in-memory value */
	}
}

/** Open/closed state and width, remembered per browser; ⌘B / Ctrl+B toggles, like VS Code. */
function useSidebarLayout() {
	const [open, setOpen] = useState(() => readStored(OPEN_KEY) !== "false");
	const [width, setWidth] = useState(() => {
		const stored = Number(readStored(WIDTH_KEY));
		return stored >= MIN_WIDTH && stored <= MAX_WIDTH ? stored : DEFAULT_WIDTH;
	});
	const [dragging, setDragging] = useState(false);

	useEffect(() => writeStored(OPEN_KEY, String(open)), [open]);
	useEffect(() => writeStored(WIDTH_KEY, String(width)), [width]);

	useEffect(() => {
		const onKey = (e: KeyboardEvent) => {
			if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
				e.preventDefault();
				setOpen((o) => !o);
			}
		};
		window.addEventListener("keydown", onKey);
		return () => window.removeEventListener("keydown", onKey);
	}, []);

	// Dragging the edge resizes; dragging it far enough left collapses (and back out reopens).
	const startDrag = useCallback((e: React.PointerEvent) => {
		e.preventDefault();
		setDragging(true);
		document.body.style.cursor = "col-resize";
		document.body.style.userSelect = "none";

		const onMove = (ev: PointerEvent) => {
			const next = ev.clientX - ACTIVITY_BAR_WIDTH;
			if (next < COLLAPSE_BELOW) {
				setOpen(false);
				return;
			}
			setOpen(true);
			setWidth(Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, next)));
		};
		const onUp = () => {
			setDragging(false);
			document.body.style.cursor = "";
			document.body.style.userSelect = "";
			window.removeEventListener("pointermove", onMove);
			window.removeEventListener("pointerup", onUp);
		};
		window.addEventListener("pointermove", onMove);
		window.addEventListener("pointerup", onUp);
	}, []);

	return { open, setOpen, width, setWidth, dragging, startDrag };
}

function ActivityButton({
	active,
	title,
	onClick,
	children,
}: React.PropsWithChildren<{ active: boolean; title: string; onClick: () => void }>) {
	return (
		<button
			type="button"
			title={title}
			aria-pressed={active}
			onClick={onClick}
			className={`relative w-full h-12 flex items-center justify-center transition-colors ${
				active ? "text-white" : "text-white/45 hover:text-white/80"
			}`}
		>
			{active && <span className="absolute left-0 top-2 bottom-2 w-[3px] bg-orange-400" />}
			{children}
		</button>
	);
}

function SidebarContent() {
	const { county, rankedCounties } = useMapState();
	if (rankedCounties.length === 0) return county ? <CountyProfile /> : <InferenceForm />;
	return (
		<>
			<ResultsHeader />
			{county ? <CountyDetail /> : <RankedCountiesList />}
		</>
	);
}

export default function Sidebar(): React.JSX.Element {
	const { rankedCounties, sidebarView: view, setSidebarView: setView, goBack, canGoBack } = useMapState();
	const { open, setOpen, width, setWidth, dragging, startDrag } = useSidebarLayout();

	// Back: Cmd/Ctrl+[ anywhere, Alt+Left outside text fields (where it moves by word).
	useEffect(() => {
		const onKey = (e: KeyboardEvent) => {
			const target = e.target as HTMLElement | null;
			const typing = target?.closest("input, textarea, select, [contenteditable]") !== null;
			if (((e.metaKey || e.ctrlKey) && e.key === "[") || (e.altKey && e.key === "ArrowLeft" && !typing)) {
				e.preventDefault();
				goBack();
			}
		};
		window.addEventListener("keydown", onKey);
		return () => window.removeEventListener("keydown", onKey);
	}, [goBack]);
	const hasResults = rankedCounties.length > 0;

	// Like VS Code: clicking the active view's icon collapses the panel; any other icon switches to it.
	const activate = (next: "rankings" | "sectors") => {
		if (open && view === next) {
			setOpen(false);
		} else {
			setView(next);
			setOpen(true);
		}
	};

	return (
		<div className="flex h-screen shrink-0 z-1000 shadow-float">
			<nav
				className="h-full bg-teal-700 flex flex-col items-center border-r border-black/20"
				style={{ width: ACTIVITY_BAR_WIDTH }}
			>
				<div className="h-14 flex items-center justify-center">
					<LogoMark className="w-8 h-8" />
				</div>
				<ActivityButton
					active={open && view === "rankings"}
					title={hasResults ? "Rankings" : "Model"}
					onClick={() => activate("rankings")}
				>
					{hasResults ? (
						<svg viewBox="0 0 24 24" className="w-6 h-6" fill="none">
							<path d="M9 6h11M9 12h11M9 18h11" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
							<path d="M4 6h1M4 12h1M4 18h1" stroke="currentColor" strokeWidth="2.4" strokeLinecap="square" />
						</svg>
					) : (
						<svg viewBox="0 0 24 24" className="w-6 h-6" fill="none">
							<path d="M4 7h10M18 7h2M4 17h4M12 17h8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
							<rect x="14" y="4.5" width="4" height="5" stroke="currentColor" strokeWidth="1.8" />
							<rect x="8" y="14.5" width="4" height="5" stroke="currentColor" strokeWidth="1.8" />
						</svg>
					)}
				</ActivityButton>
				<ActivityButton active={open && view === "sectors"} title="Sectors" onClick={() => activate("sectors")}>
					<svg viewBox="0 0 24 24" className="w-6 h-6" fill="none">
						<rect x="4" y="4" width="6.5" height="6.5" stroke="currentColor" strokeWidth="1.8" />
						<rect x="13.5" y="4" width="6.5" height="6.5" stroke="currentColor" strokeWidth="1.8" />
						<rect x="4" y="13.5" width="6.5" height="6.5" stroke="currentColor" strokeWidth="1.8" />
						<rect x="13.5" y="13.5" width="6.5" height="6.5" stroke="currentColor" strokeWidth="1.8" />
					</svg>
				</ActivityButton>
			</nav>

			<aside
				className={`h-full bg-white overflow-hidden ${dragging ? "" : "transition-[width] duration-200 ease-out"}`}
				style={{ width: open ? width : 0 }}
				aria-hidden={!open}
				inert={!open}
			>
				<div className="h-full flex flex-col" style={{ width }}>
					<Brand onCollapse={() => setOpen(false)} onBack={canGoBack ? goBack : null} />
					{view === "sectors" ? <SectorBrowser /> : <SidebarContent />}
				</div>
			</aside>

			<div
				role="separator"
				aria-orientation="vertical"
				title="Drag to resize. Double-click to reset."
				onPointerDown={startDrag}
				onDoubleClick={() => { setWidth(DEFAULT_WIDTH); setOpen(true); }}
				className={`group relative w-px h-full bg-slate-200 cursor-col-resize ${open ? "" : "hidden"}`}
			>
				<span
					className={`absolute inset-y-0 -left-[2px] w-[5px] transition-colors ${
						dragging ? "bg-orange-400" : "group-hover:bg-orange-400/80 group-hover:delay-150"
					}`}
				/>
			</div>
		</div>
	);
}

type Snap = "peek" | "half" | "full";
const SNAPS: Snap[] = ["peek", "half", "full"];
/** Room left above a full sheet so the search bar stays usable. */
const SHEET_TOP_CLEARANCE = 72;
const SEARCH_BAR_BOTTOM = 64;

function snapHeights(viewport: number): Record<Snap, number> {
	return { peek: 136, half: Math.round(viewport * 0.5), full: viewport - SHEET_TOP_CLEARANCE };
}

/** Phone layout: the sidebar becomes a draggable bottom sheet over a full-screen map. */
export function MobileSheet() {
	const { county, rankedCounties, sidebarView: view, setSidebarView, goBack, canGoBack } = useMapState();
	const heights = snapHeights(useViewportHeight());
	const [snap, setSnap] = useState<Snap>("half");
	const [dragHeight, setDragHeight] = useState<number | null>(null);
	const drag = useRef<{ startY: number; startHeight: number; moved: boolean } | null>(null);
	const hasResults = rankedCounties.length > 0;

	// Opening a county (map tap, search, list row) shows its details with the map still visible.
	const countyKey = county ? county.areaFips ?? county.label : null;
	const [seenCounty, setSeenCounty] = useState(countyKey);
	if (countyKey !== seenCounty) {
		setSeenCounty(countyKey);
		if (countyKey) setSnap("half");
	}

	// Layout effect: runs before the map camera's passive effects, so a fly-to in the same
	// update already frames the county above the sheet's new height.
	const settledHeight = heights[snap];
	useLayoutEffect(() => {
		setMapInsets({ top: SEARCH_BAR_BOTTOM, bottom: settledHeight });
	}, [settledHeight]);
	useEffect(() => () => setMapInsets({ top: 0, bottom: 0 }), []);

	const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
		if ((e.target as HTMLElement).closest("button")) return;
		drag.current = { startY: e.clientY, startHeight: dragHeight ?? settledHeight, moved: false };
		e.currentTarget.setPointerCapture(e.pointerId);
	};
	const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
		const d = drag.current;
		if (!d) return;
		const dy = e.clientY - d.startY;
		if (!d.moved && Math.abs(dy) < 6) return;
		d.moved = true;
		setDragHeight(Math.min(heights.full, Math.max(heights.peek - 32, d.startHeight - dy)));
	};
	const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
		const d = drag.current;
		drag.current = null;
		if (!d) return;
		if (!d.moved) {
			// Tap on the grabber: step up, and from full drop back to half.
			setSnap((s) => (s === "peek" ? "half" : s === "half" ? "full" : "half"));
			return;
		}
		const released = d.startHeight - (e.clientY - d.startY);
		setSnap(SNAPS.reduce((best, s) => (Math.abs(heights[s] - released) < Math.abs(heights[best] - released) ? s : best)));
		setDragHeight(null);
	};

	const show = (next: "rankings" | "sectors") => {
		setSidebarView(next);
		if (snap === "peek") setSnap("half");
	};

	const tab = (active: boolean) =>
		`h-8 px-3 rounded-sm text-xs font-semibold transition-colors ${
			active ? "bg-white text-teal-800 shadow-soft" : "text-white/75 active:text-white"
		}`;

	return (
		<div
			className={`absolute inset-x-0 bottom-0 z-1001 flex flex-col bg-white rounded-t-md shadow-[0_-6px_24px_rgba(15,23,42,0.14)] overflow-hidden ${
				dragHeight === null ? "transition-[height] duration-250 ease-out" : ""
			}`}
			style={{ height: dragHeight ?? settledHeight, paddingBottom: "env(safe-area-inset-bottom)" }}
		>
			<div
				className="shrink-0 bg-teal-700 touch-none select-none cursor-grab active:cursor-grabbing"
				onPointerDown={onPointerDown}
				onPointerMove={onPointerMove}
				onPointerUp={onPointerUp}
				onPointerCancel={onPointerUp}
			>
				<div className="flex justify-center pt-2 pb-1.5">
					<span className="w-9 h-1 rounded-full bg-white/40" />
				</div>
				<div className="flex items-center gap-2 px-3 pb-3">
					{canGoBack ? (
						<button
							type="button"
							onClick={goBack}
							aria-label="Back"
							className="w-8 h-8 -ml-1 flex items-center justify-center rounded-md text-white/85 active:bg-white/15"
						>
							<svg viewBox="0 0 20 20" className="w-5 h-5" fill="none">
								<path d="M16 10H4.5M9 5l-5 5 5 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
							</svg>
						</button>
					) : (
						<LogoMark className="w-7 h-7" />
					)}
					<p className="text-white font-bold text-xl leading-none tracking-[-0.02em]">TerraTrends</p>
					<div className="ml-auto flex gap-0.5 p-0.5 rounded-md bg-black/15">
						<button type="button" onClick={() => show("rankings")} className={tab(view === "rankings")}>
							{hasResults ? "Rankings" : "Model"}
						</button>
						<button type="button" onClick={() => show("sectors")} className={tab(view === "sectors")}>
							Sectors
						</button>
					</div>
				</div>
			</div>
			<div className="flex-1 min-h-0 flex flex-col">
				{view === "sectors" ? <SectorBrowser /> : <SidebarContent />}
			</div>
		</div>
	);
}
