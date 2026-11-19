/** Diverging scale for county scores (0–100): decline orange → neutral → growth teal. */
export const SCALE_LOW = "#ea580c";
export const SCALE_MID = "#f8fafc";
export const SCALE_HIGH = "#0d9488";

function lerp(a: number, b: number, t: number) {
    return Math.round(a + (b - a) * t);
}

function hexToRgb(hex: string): [number, number, number] {
    const h = hex.slice(1);
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

const LOW = hexToRgb(SCALE_LOW);
const MID = hexToRgb(SCALE_MID);
const HIGH = hexToRgb(SCALE_HIGH);

export function scoreColor(score: number): string {
    const s = Math.min(1, Math.max(0, score / 100));
    const [from, to, t] = s < 0.5 ? [LOW, MID, s * 2] : [MID, HIGH, (s - 0.5) * 2];
    return `rgb(${lerp(from[0], to[0], t)}, ${lerp(from[1], to[1], t)}, ${lerp(from[2], to[2], t)})`;
}

/** Discrete swatches for the legend (sampled from the continuous scale). */
export const SCALE_STEPS = [0, 20, 40, 60, 80, 100].map(scoreColor);

/** Accent colours for the model's tiers (from the demo-day trifold palette). */
export const TIER_STYLES: Record<string, { dot: string; text: string; bg: string }> = {
    "Strong Expand": { dot: "#0f766e", text: "#115e59", bg: "#f0fdfa" },
    "Cautious Expand": { dot: "#14b8a6", text: "#0f766e", bg: "#f0fdfa" },
    Watch: { dot: "#94a3b8", text: "#475569", bg: "#f1f5f9" },
    Avoid: { dot: "#c2410c", text: "#9a3412", bg: "#fff7ed" },
};

export function tierStyle(tier: string) {
    return TIER_STYLES[tier] ?? { dot: "#94a3b8", text: "#475569", bg: "#f1f5f9" };
}
