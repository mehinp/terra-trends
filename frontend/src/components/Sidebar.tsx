import { useMapState } from "@/Map";
import { countyFromArea } from "@/lib/mapCounty";
import { VALID_HORIZONS, VALID_SECTORS } from "@/constants/sectors";
import type { InferenceRequest, RankedCounty } from "@/types/businesses";
import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BusinessesTab } from "@/components/BusinessesTab";
import { WhyPanel } from "@/components/WhyPanel";
import { STATE_NAMES } from "@/lib/nationalData";

function statusMessage(status: string, notes: string): { label: string; detail: string } | null {
	if (status === "ok" && notes.trim() === "") return null;
	if (status === "ok" && notes.includes("pop_dampened")) {
		return {
			label: "Small market",
			detail: "This county has a population under 40,000. Revenue potential and sector data may be limited compared to larger markets.",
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
	demographics: "Demographics",
	businesses: "Businesses",
} as const;

type SidebarTab = keyof typeof SideBarTabNames;

//antony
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
	return `${value.toFixed(1)}%`;
}

function formatDecimalPercent(value: number): string {
	return `${(value * 100).toFixed(1)}%`;
}

function formatCurrency(value: number): string {
	return new Intl.NumberFormat("en-US", {
		style: "currency",
		currency: "USD",
		maximumFractionDigits: 0,
	}).format(value);
}

/**
  function getDummyGdpSectorPrediction(county: MapCounty): React.JSX.Element {
// Super simple, fake “prediction” based only on countyId
const base = 8*stringToHash(county.name) - 4; // gives [-2, 2]    
const percent = (base * 1.5).toFixed(1);  // scale to something like -3.0%, 0.0%, 3.0%

return <span className={`font-semibold ${base >= 0 ? "text-green-600" : "text-red-600"}`}>{base > 0 ? "+" : ""}{percent}% GDP &Delta;</span>
}
 **/

/**
function Demographics() {
	return (
		<div className="flex flex-col gap-3 p-3 h-full overflow-scroll">
		<div className="grid grid-cols-2">
		<div className="bg-sky-50 rounded-2xl mr-1.5 p-3">
		<p className="text-slate-600 text-sm">Population</p>
		<p className="font-bold text-xl">1.09 million</p>
		</div>
		<div className="bg-sky-50 rounded-2xl ml-1.5 p-3">
		<p className="text-slate-600 text-sm">Population Growth</p>
		<p className="font-bold text-xl">+0.5% Growth</p>
		</div>
		</div>
		<div>
		<SampleChart />
		</div>
		<div className="grid grid-cols-2">
		<div className="bg-sky-50 rounded-2xl mr-1.5 p-3">
		<p className="text-slate-600 text-sm">
		Median Household Income
		</p>
		<p className="font-bold text-xl">$67,000</p>
		</div>
		<div className="bg-sky-50 rounded-2xl ml-1.5 p-3">
		<p className="text-slate-600 text-sm">
		Percent with College Degree
		</p>
		<p className="font-bold text-xl">47.9%</p>
		</div>
		</div>
		<div>
		<SampleChart />
		</div>
		<div className="grid grid-cols-2">
		<div className="bg-sky-50 rounded-2xl mr-1.5 p-3">
		<p className="text-slate-600 text-sm">
		Violent Crime Rate (per 1000)
		</p>
		<p className="font-bold text-xl">7.18</p>
		</div>
		<div className="bg-sky-50 rounded-2xl ml-1.5 p-3">
		<p className="text-slate-600 text-sm">
		Property Crime Rate
		</p>
		<p className="font-bold text-xl">40.42</p>
		</div>
		</div>
		<div>
		<SampleChart />
		</div>
		</div>
	);
}
**/

function GdpChart({ areaFips }: { areaFips: string }) {
	const { nationalData } = useMapState();
	const index = nationalData?.areaByFips.get(areaFips);
	const area = nationalData && index !== undefined ? nationalData.areas[index] : undefined;
	if (!nationalData || !area) return null;

	const data = nationalData.gdpYears.map((year, i) => ({
		year: String(year),
		gdpChange: area.gdp[i],
	}));
	const label = area.name;

	const hasNegative = data.some((d) => (d.gdpChange ?? 0) < 0);

	return (
		<div className="border border-slate-200 rounded-2xl p-3 bg-white">
		<p className="text-xs font-semibold text-slate-500 mb-2">GDP % Change · {label}</p>
		<ResponsiveContainer width="100%" aspect={1.618}>
			<LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -16 }}>
			<CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
			<XAxis dataKey="year" tick={{ fontSize: 11 }} interval={0} tickFormatter={(y: string) => `'${y.slice(2)}`} />
			<YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${v}%`} />
			<Tooltip formatter={(v: number) => [`${v}%`, "GDP Change"]} labelFormatter={(y) => String(y)} />
			{hasNegative && <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />}
			<Line
				type="monotone"
				dataKey="gdpChange"
				stroke="#2563eb"
				strokeWidth={2}
				dot={{ r: 3, fill: "#2563eb" }}
				activeDot={{ r: 5 }}
				connectNulls
			/>
			</LineChart>
		</ResponsiveContainer>
		</div>
	);
}


//antony
function InferenceForm() {
	const {
		runInference,
		isRunningInference,
		inferenceError,
		clearInferenceResults,
		rankedCounties,
	} = useMapState();

	const [form, setForm] = useState({
		sector: "",
		revenue: "",
		employee_count: "",
		founding_year: "",
		horizon: "3y" as "1y" | "3y" | "5y",
	});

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
		});
	}

	return (
		<div className="p-6 flex flex-col gap-5 overflow-y-auto">
		<div className="flex flex-col gap-2">
		<h2 className="text-xl font-bold text-slate-800">Rank US counties</h2>
		<p className="text-sm text-slate-600">
		Enter your business details to rank every US county by expansion potential.
			</p>
		</div>

		<form className="flex flex-col gap-4" onSubmit={handleSubmit}>
		<div className="flex flex-col gap-2">
		<label className="text-sm font-medium text-slate-700">Sector</label>
		<select
		className="rounded-xl border border-slate-300 px-3 py-2 bg-white"
		value={form.sector}
		onChange={(e) =>
			setForm((prev) => ({ ...prev, sector: e.target.value }))
		}
		>
		<option value="">Select a sector</option>
		{VALID_SECTORS.map((sector) => (
			<option key={sector} value={sector}>
			{sector}
			</option>
		))}
		</select>
		{errors.sector && <p className="text-sm text-red-600">{errors.sector}</p>}
		</div>

		<div className="flex flex-col gap-2">
		<label className="text-sm font-medium text-slate-700">Revenue</label>
		<input
		className="rounded-xl border border-slate-300 px-3 py-2"
		type="number"
		step="1"
		value={form.revenue}
		onChange={(e) =>
			setForm((prev) => ({ ...prev, revenue: e.target.value }))
		}
		placeholder="150000"
		/>
		{errors.revenue && <p className="text-sm text-red-600">{errors.revenue}</p>}
		</div>

		<div className="flex flex-col gap-2">
		<label className="text-sm font-medium text-slate-700">Employee count</label>
		<input
		className="rounded-xl border border-slate-300 px-3 py-2"
		type="number"
		step="1"
		value={form.employee_count}
		onChange={(e) =>
			setForm((prev) => ({ ...prev, employee_count: e.target.value }))
		}
		placeholder="8"
		/>
		{errors.employee_count && (
			<p className="text-sm text-red-600">{errors.employee_count}</p>
		)}
		</div>

		<div className="flex flex-col gap-2">
		<label className="text-sm font-medium text-slate-700">Founding year</label>
		<input
		className="rounded-xl border border-slate-300 px-3 py-2"
		type="number"
		step="1"
		value={form.founding_year}
		onChange={(e) =>
			setForm((prev) => ({ ...prev, founding_year: e.target.value }))
		}
		placeholder="2020"
		/>
		{errors.founding_year && (
			<p className="text-sm text-red-600">{errors.founding_year}</p>
		)}
		</div>

		<div className="flex flex-col gap-2">
		<label className="text-sm font-medium text-slate-700">Forecast horizon</label>
		<select
		className="rounded-xl border border-slate-300 px-3 py-2 bg-white"
		value={form.horizon}
		onChange={(e) =>
			setForm((prev) => ({
				...prev,
				horizon: e.target.value as "1y" | "3y" | "5y",
			}))
		}
		>
		{VALID_HORIZONS.map((horizon) => (
			<option key={horizon} value={horizon}>
			{horizon}
			</option>
		))}
		</select>
		{errors.horizon && <p className="text-sm text-red-600">{errors.horizon}</p>}
		</div>

		<div className="flex gap-3">
		<button
		type="submit"
		disabled={isRunningInference}
		className={`flex-1 p-4 rounded-xl font-semibold text-base transition-all duration-200 ${
			isRunningInference
				? "bg-slate-200 text-slate-500 cursor-not-allowed"
				: "bg-blue-600 text-white hover:bg-blue-700"
		}`}
		>
		{isRunningInference ? "Ranking counties..." : "Run county ranking"}
		</button>

		{rankedCounties.length > 0 && (
			<button
			type="button"
			onClick={clearInferenceResults}
			className="p-4 rounded-xl font-semibold text-base border border-slate-300 text-slate-700 hover:bg-slate-50"
			>
			Clear
			</button>
		)}
		</div>
		</form>

		{isRunningInference && (
			<div className="rounded-2xl border border-blue-200 bg-blue-50 p-4 text-sm text-slate-700">
			Scoring every US county for your business.
				</div>
		)}

		{inferenceError && (
			<div className="rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
			{inferenceError}
			</div>
		)}
		</div>
	);
}

//antony
function RankedCountyCard({ county, onSelect }: { county: RankedCounty; onSelect: () => void }) {
	const warning = statusMessage(county.status, county.notes);

	return (
		<div
		role="button"
		tabIndex={0}
		onClick={onSelect}
		onKeyDown={(e) => { if (e.key === "Enter") onSelect(); }}
		className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex flex-col gap-2 cursor-pointer hover:border-blue-300"
		>
		<div className="flex items-start justify-between gap-3">
		<div>
		<p className="text-xs text-slate-400 font-semibold tracking-wide">
		Rank #{county.rank}
		</p>
		<p className="font-semibold text-lg">{county.county}</p>
		<p className="text-sm text-slate-500">Population {county.population.toLocaleString()}</p>
		</div>
		<div className="text-right">
		<p className="text-xl font-bold text-slate-800">{county.score.toFixed(1)}</p>
		<p className="text-xs text-slate-500">{county.tier}</p>
		</div>
		</div>

		<div className="grid grid-cols-2 gap-2 text-sm text-slate-600">
		<p>Projected revenue: <span className="font-medium text-slate-800">{formatCurrency(county.projected_revenue)}</span></p>
		<p>Survival probability: <span className="font-medium text-slate-800">{formatDecimalPercent(county.survival_prob)}</span></p>
		<p>Sector growth: <span className="font-medium text-slate-800">{formatPercent(county.sector_growth_pct)}</span></p>
		<p>Annual growth: <span className="font-medium text-slate-800">{formatPercent(county.annual_growth_rate)}</span></p>
		</div>

		{warning && (
			<div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
			<p className="font-semibold">{warning.label}</p>
			<p>{warning.detail}</p>
			</div>
		)}
		</div>
	);
}

const PAGE_SIZE = 100;

function RankedCountiesList() {
	const { rankedCounties, focusState, nationalData, setCounty } = useMapState();
	const [shown, setShown] = useState(PAGE_SIZE);

	// Rankings are national; focusing a state shows that state's counties in rank order.
	const visible = useMemo(
		() =>
			rankedCounties.filter(
				(c) => c.status === "ok" && (!focusState || c.state === focusState),
			),
		[rankedCounties, focusState],
	);

	useEffect(() => setShown(PAGE_SIZE), [visible]);

	if (rankedCounties.length === 0) {
		return null;
	}

	const select = (fips: string) => {
		const index = nationalData?.areaByFips.get(fips);
		if (nationalData && index !== undefined) setCounty(countyFromArea(nationalData.areas[index]));
	};

	return (
		<div className="flex flex-col gap-3 p-3 h-full overflow-scroll">
		<div className="bg-slate-50 rounded-2xl p-3 text-sm text-slate-600 border border-slate-200">
		Showing <span className="font-semibold">{Math.min(shown, visible.length).toLocaleString()}</span> of{" "}
		<span className="font-semibold">{visible.length.toLocaleString()}</span>{" "}
		ranked {focusState ? `${STATE_NAMES[focusState] ?? focusState} ` : "US "}counties.
			</div>
		{visible.slice(0, shown).map((county) => (
			<RankedCountyCard key={county.id} county={county} onSelect={() => select(county.fips)} />
		))}
		{shown < visible.length && (
			<button
			type="button"
			onClick={() => setShown((n) => n + PAGE_SIZE)}
			className="p-3 rounded-xl border border-slate-300 text-slate-700 hover:bg-slate-50"
			>
			Show {Math.min(PAGE_SIZE, visible.length - shown)} more
			</button>
		)}
		</div>
	);
}

function SidebarTab({
	tab,
	currTab,
	setCurrTab,
}: {
	tab: SidebarTab;
	currTab: SidebarTab;
	setCurrTab: React.Dispatch<React.SetStateAction<SidebarTab>>;
}) {
	return (
		<button
		className={`bg-transparent hover:cursor-pointer ${currTab == tab
			? "border-b-2 text-blue-500"
			: "border-b border-slate-200"
		} p-3`}
		onClick={() => {
			setCurrTab(tab);
		}}
		>
		{SideBarTabNames[tab]}
		</button>
	);
}

export default function Sidebar(): React.JSX.Element {
	const {
		county,
		clearCounty,
		businessType,
		//setBusinessType,
		rankedCounties,
		selectedCountyResult,
	} = useMapState();

	const [tab, setTab] = useState<SidebarTab>("demographics");

	//const [inputBusType, setInputBusType] = useState<string>("");

	return (
		<>
		{/** Sidebar component */}
		<div className="min-w-100 max-w-100 shadow-xl z-1000 max-h-screen flex flex-col overflow-hidden">
		<div className="px-6 py-4 border-b border-slate-200 flex justify-center">
			<div className="overflow-hidden" style={{ width: '200px', height: '72px', marginLeft: '-20px' }}>
				<img
					src="/TerraTrendsLogo.png"
					alt="TerraTrends"
					style={{ width: '200px', marginTop: '-60px' }}
				/>
			</div>
		</div>
		{rankedCounties.length === 0 ? (
			<InferenceForm />
		) : (
		<>
		<div className="flex items-center justify-between py-4 px-3 border-b border-slate-200">
		<div>
		{county && (
			<button
			type="button"
			onClick={clearCounty}
			className="text-xs text-blue-600 hover:underline mb-1"
			>
			&larr; All ranked counties
			</button>
		)}
		<p className="text-slate-800 font-bold text-xl">
		{county ? county.label : "County Rankings"}
		</p>
		<p className="text-sm text-slate-500">
		{businessType ?? "Selected sector"}
		</p>
		</div>
		<p className="text-sm text-slate-600 text-right max-w-[10rem]">
		{county && selectedCountyResult
			? `${selectedCountyResult.tier} · ${selectedCountyResult.score.toFixed(1)}`
			: "Click a county on the map"}
			</p>
			</div>

			<div className="grid grid-cols-2 text-xs">
			{Object.keys(SideBarTabNames).map((key) => {
				return (
					<SidebarTab
					key={key}
					tab={key as SidebarTab}
					currTab={tab}
					setCurrTab={setTab}
					/>
				);
			})}
			</div>

			{tab === "demographics" ? (
				county && selectedCountyResult ? (
					<div className="flex flex-col gap-3 p-3 h-full overflow-scroll">
					<div className="grid grid-cols-2 gap-3">
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">County Rank</p>
					<p className="font-bold text-xl">#{selectedCountyResult.rank}</p>
					</div>
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">Population</p>
					<p className="font-bold text-xl">
					{selectedCountyResult.population.toLocaleString()}
					</p>
					</div>
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">Projected Revenue</p>
					<p className="font-bold text-xl">
					{formatCurrency(selectedCountyResult.projected_revenue)}
					</p>
					</div>
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">Survival Probability</p>
					<p className="font-bold text-xl">
					{formatDecimalPercent(selectedCountyResult.survival_prob)}
					</p>
					</div>
					</div>

					<div className="grid grid-cols-2 gap-3">
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">Sector Growth</p>
					<p className="font-bold text-xl">
					{formatPercent(selectedCountyResult.sector_growth_pct)}
					</p>
					</div>
					<div className="bg-sky-50 rounded-2xl p-3">
					<p className="text-slate-600 text-sm">Annual Growth</p>
					<p className="font-bold text-xl">
					{formatPercent(selectedCountyResult.annual_growth_rate)}
					</p>
					</div>
					</div>

{(() => {
							const w = statusMessage(selectedCountyResult.status, selectedCountyResult.notes);
							return w ? (
								<div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
								<p className="font-semibold">{w.label}</p>
								<p>{w.detail}</p>
								</div>
							) : null;
						})()}
						<WhyPanel result={selectedCountyResult} />
						{county.areaFips && <GdpChart areaFips={county.areaFips} />}
					</div>
				) : (
				<RankedCountiesList />
				)
			) : (
			<BusinessesTab />
			)}
			</>
		)}
		</div>
		</>
	);
}
