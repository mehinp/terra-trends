/**
 * Screen space covered by floating UI over the map (px). On phones the search
 * bar sits on top and the bottom sheet below, so camera moves frame counties
 * inside the strip that is actually visible. Zero on desktop.
 */
export type MapInsets = { top: number; bottom: number };

let insets: MapInsets = { top: 0, bottom: 0 };

export const getMapInsets = (): MapInsets => insets;

export function setMapInsets(next: MapInsets) {
    insets = next;
}
