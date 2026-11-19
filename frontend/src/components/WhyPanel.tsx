import { useMapState } from "@/Map";
import type { RankedCounty } from "@/types/businesses";

const pct = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

const BUCKETS: { key: "p_shrinking" | "p_flat" | "p_moderate" | "p_strong"; label: string; color: string }[] = [
	{ key: "p_shrinking", label: "Shrinking", color: "#ea580c" },
	{ key: "p_flat", label: "Flat", color: "#94a3b8" },
	{ key: "p_moderate", label: "Moderate growth", color: "#5eead4" },
	{ key: "p_strong", label: "Strong growth", color: "#0d9488" },
];

function GrowthOutlook({ result, horizon }: { result: RankedCounty; horizon: string }) {
	const likeliest = BUCKETS.reduce((best, b) => (result[b.key] > result[best.key] ? b : best));
	return (
		<div className="flex flex-col gap-2">
			<p className="text-sm font-semibold text-slate-700">Growth outlook</p>
			<p className="text-sm text-slate-600">
				The model's most likely outcome for this sector here is{" "}
				<span className="font-semibold text-slate-800">{likeliest.label.toLowerCase()}</span>{" "}
				({pct(result[likeliest.key])} chance).
			</p>
			<div
				className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100"
				role="img"
				aria-label={BUCKETS.map((b) => `${b.label} ${pct(result[b.key])}`).join(", ")}
			>
				{BUCKETS.map((b) => (
					<div key={b.key} style={{ width: pct(result[b.key], 1), backgroundColor: b.color }} />
				))}
			</div>
			<div className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs text-slate-600">
				{BUCKETS.map((b) => (
					<p key={b.key} className="flex items-center gap-1.5">
						<span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: b.color }} />
						{b.label}
						<span className="ml-auto font-medium text-slate-800">{pct(result[b.key])}</span>
					</p>
				))}
			</div>
			{horizon === "5y" && (
				<p className="text-xs text-amber-700">
					The model forecasts 3 years ahead. Years 4 and 5 repeat the year-3 growth rate.
				</p>
			)}
		</div>
	);
}

function SurvivalStep({ label, value, detail }: { label: string; value: string; detail: string }) {
	return (
		<div className="flex items-start justify-between gap-3">
			<div>
				<p className="text-sm text-slate-800">{label}</p>
				<p className="text-xs text-slate-500">{detail}</p>
			</div>
			<p className="text-sm font-semibold text-slate-800 tabular-nums">{value}</p>
		</div>
	);
}

function SurvivalBreakdown({ result, horizon }: { result: RankedCounty; horizon: string }) {
	const { nationalData, inferenceInputs } = useMapState();
	const years = nationalData?.survivalYears;
	const span = years ? `${years[0]}–${years[1]}` : "";
	const { closure_rate, sector_closure_rate, closure_ratio, establishments } = result;
	const hasRecord = closure_rate !== null && sector_closure_rate !== null && closure_ratio !== null;

	let countyDetail = "No closure record is published for this sector here, so the national rate is used.";
	if (hasRecord) {
		const direction =
			closure_ratio < 0.97 ? "less often than" : closure_ratio > 1.03 ? "more often than" : "about as often as";
		const count = establishments !== null ? `, ${Math.round(establishments).toLocaleString()} establishments` : "";
		countyDetail =
			`Establishments here closed at ${pct(closure_rate, 1)} a year against ${pct(sector_closure_rate, 1)} ` +
			`nationally, so ${direction} average (${span}${count}).`;
	}

	const age = inferenceInputs ? Math.max(0, new Date().getFullYear() - inferenceInputs.founding_year) : null;
	const businessDetail = inferenceInputs
		? `Adjusted for a ${age}-year-old business with ${inferenceInputs.employee_count.toLocaleString()} employees.`
		: "Adjusted for the business's age and size.";

	return (
		<div className="flex flex-col gap-2">
			<p className="text-sm font-semibold text-slate-700">Survival over {horizon.replace("y", "")} year{horizon === "1y" ? "" : "s"}</p>
			<SurvivalStep
				label="National baseline"
				value={pct(result.base_survival)}
				detail="Share of new firms in this sector still open, nationwide."
			/>
			<SurvivalStep label="This county" value={pct(result.county_survival)} detail={countyDetail} />
			<SurvivalStep label="Your business" value={pct(result.survival_prob, 1)} detail={businessDetail} />
		</div>
	);
}

export function WhyPanel({ result }: { result: RankedCounty }) {
	const { inferenceInputs } = useMapState();
	const horizon = inferenceInputs?.horizon ?? "3y";

	return (
		<div className="border border-slate-200 rounded-2xl p-4 bg-white flex flex-col gap-4">
			<div>
				<p className="font-semibold text-slate-800">Why this score</p>
				<p className="text-xs text-slate-500">
					Score = expected growth × chance of staying open, compared across all ranked counties.
				</p>
			</div>
			<GrowthOutlook result={result} horizon={horizon} />
			<hr className="border-slate-200" />
			<SurvivalBreakdown result={result} horizon={horizon} />
			<p className="text-xs text-slate-500 border-t border-slate-200 pt-3">
				Sources: growth from BEA county GDP by industry; closures from Census Business Dynamics
				Statistics; baseline survival from BLS Business Employment Dynamics. In backtests on
				2015–2020, the fifth of counties this closure record rated riskiest lost 32% of
				establishments over 3 years, against 24% for the safest fifth. The age and size
				adjustments are estimates that have not been tested against outcomes.
			</p>
		</div>
	);
}
