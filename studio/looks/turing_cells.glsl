// Voronoi cells (seeds orbit circles, whole turns per loop, start angle from the seeded hash) holding labyrinth
// stripes: the zero crossings of sin(k * noise) of a looping noise field look like a reaction-diffusion labyrinth.
vec3 look(vec2 p, vec2 uv) {
    vec2 g = p * p_cells * 0.5;
    vec2 id = floor(g);
    float f1 = 1e9, f2 = 1e9;
    vec2 cid = vec2(0.0);
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 o = id + vec2(float(i), float(j));
        vec2 h = shash22(o);
        float a = TAU * h.x + ang(p_orbit_rate) * (h.y > 0.5 ? 1.0 : -1.0);
        vec2 s = o + 0.5 + (0.5 - p_orbit) * (h - 0.5) + p_orbit * vec2(cos(a), sin(a));
        float d = length(g - s);
        if (d < f1) { f2 = f1; f1 = d; cid = o; } else if (d < f2) f2 = d;
    }
    float edge = (f2 - f1);                                     // zero on the membranes (in cell units)
    float scale = 2.0 / p_cells;                                // cell units to look units
    float n = lfbm(p * 1.4, max(1.0, p_orbit_rate), p_evolve, 3);
    float s = sin(n * p_stripes * TAU / 2.0) + p_thick;
    float ws = max(fwidth(s), 1e-4);
    float stripe = smoothstep(-ws, ws, s);
    float inside = smoothstep(0.04, 0.16, edge);                // stripes fade before the membrane
    float hc = shash12(cid);
    vec3 col = palc(0.25 * hc + 0.15 * n) * stripe * inside * (0.55 + 0.45 * smoothstep(0.1, 0.6, edge));
    float mem = aa_line(edge * scale * 0.5, 1.6 * PX720) + 0.45 * exp(-edge * scale / (10.0 * PX720));
    col += palc(0.55 + 0.2 * hc) * mem * p_membrane;
    float nucleus = fill(f1 * scale - 0.035);
    col += palc(0.85 + 0.1 * hc) * nucleus * 0.9;
    return col;
}
