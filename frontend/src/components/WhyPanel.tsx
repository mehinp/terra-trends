import { useMapState } from "@/Map";
import type { RankedCounty } from "@/types/businesses";

const pct = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

function Step({ label, value, detail }: { label: string; value: string; detail: string }) {
	return (
		<div className="flex items-start justify-between gap-4">
			<div className="min-w-0">
				<p className="text-sm text-slate-800">{label}</p>
				<p className="text-xs text-slate-500 leading-relaxed mt-0.5">{detail}</p>
			</div>
			<p className="text-sm font-semibold text-slate-900 tabular shrink-0">{value}</p>
		</div>
	);
}

/**
 * Shows where a county's survival number comes from: the sector's national
 * baseline, the county's own closure record, then the business's age and size.
 * Every figure is already on the scored result; nothing is recomputed here.
 */
export function WhyPanel({ result }: { result: RankedCounty }) {
	const { nationalData, inferenceInputs, isAverageProfile } = useMapState();
	const horizon = inferenceInputs?.horizon ?? "3y";
	const years = horizon.replace("y", "");
	const span = nationalData ? `${nationalData.survivalYears[0]}–${nationalData.survivalYears[1]}` : "";

	const { closure_rate, sector_closure_rate, closure_ratio, establishments } = result;
	let countyDetail = "No closure record is published for this sector here, so the national rate is used.";
	if (closure_rate !== null && sector_closure_rate !== null && closure_ratio !== null) {
		const direction =
			closure_ratio < 0.97 ? "less often than" : closure_ratio > 1.03 ? "more often than" : "about as often as";
		const count = establishments !== null ? `, ${Math.round(establishments).toLocaleString()} establishments` : "";
		countyDetail =
			`Establishments here closed at ${pct(closure_rate, 1)} a year against ${pct(sector_closure_rate, 1)} ` +
			`nationally, so ${direction} average (${span}${count}).`;
	}

	let businessDetail = "Adjusted for the business's age and size.";
	if (inferenceInputs) {
		const age = Math.max(0, new Date().getFullYear() - inferenceInputs.founding_year);
		const who = isAverageProfile ? "a typical business" : "your business";
		businessDetail = `Adjusted for ${who}: ${age} years old, ${inferenceInputs.employee_count.toLocaleString()} employees.`;
	}

	return (
		<div className="rounded-md bg-white border border-slate-200 shadow-soft p-4">
			<p className="text-sm font-semibold text-slate-800">Why this score</p>
			<p className="text-xs text-slate-500 leading-relaxed mt-1">
				Score = expected sector growth × chance of staying open for {years} year{years === "1" ? "" : "s"},
				compared across all ranked counties.
			</p>

			<div className="flex flex-col gap-3 mt-4">
				<Step
					label="National baseline"
					value={pct(result.base_survival)}
					detail="Share of new firms in this sector still open, nationwide."
				/>
				<Step label="This county" value={pct(result.county_survival)} detail={countyDetail} />
				<Step
					label={isAverageProfile ? "Typical business" : "Your business"}
					value={pct(result.survival_prob, 1)}
					detail={businessDetail}
				/>
			</div>

			{horizon === "5y" && (
				<p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-md p-2.5 mt-4 leading-relaxed">
					The growth model forecasts 3 years ahead. Years 4 and 5 repeat the year-3 growth rate.
				</p>
			)}

			<p className="text-[11px] text-slate-500 leading-relaxed border-t border-slate-200 pt-3 mt-4">
				Sources: growth from BEA county GDP by industry; closures from Census Business Dynamics
				Statistics; baseline survival from BLS Business Employment Dynamics. In backtests on
				2015–2020, the fifth of counties this closure record rated riskiest lost 32% of
				establishments over 3 years, against 24% for the safest fifth. The age and size
				adjustments are estimates that have not been tested against outcomes.
			</p>
		</div>
	);
}
