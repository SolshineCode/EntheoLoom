// Zoom feedback. Per frame: sample the previous frame nearer the centre (so it grows outward), rotate it a little,
// darken it, and draw the emitter on top. Per-frame amounts come from per-beat amounts and u_step_beats, so the
// look is the same at any frame rate. History makes the picture depend on the past: the renderer warms up.
vec3 look(vec2 p, vec2 uv) {
    float z = pow(p_zoom, u_step_beats);
    float tw = p_twist * u_step_beats;
    vec2 q = rot(-tw) * p / z;
    // decay, then a small subtraction so faint echoes reach true black instead of a haze
    vec3 echo = max(prev(p_to_uv(q)) * pow(p_decay, u_step_beats) - p_floor * u_step_beats, 0.0);
    float hw = p_line * PX720;
    vec2 e = rot(ang(p_spin) / p_sides) * p;
    float d = abs(sd_ngon(e, p_size, p_sides));
    float poly = aa_line(d, hw);
    vec3 col = palc(0.0) * poly * 1.3;
    for (int k = 0; k < 12; k++) {
        if (float(k) >= p_sparks) break;
        float a = TAU * float(k) / p_sparks - ang(p_spin) / p_sides * 2.0;
        vec2 sp = p_size * 1.6 * vec2(cos(a), sin(a));
        float ds = length(p - sp);
        col += palc(0.5 + float(k) / p_sparks * 0.0) * (fill(ds - 2.0 * hw) + 0.3 * exp(-ds / (3.0 * hw)));
    }
    float cov = clamp(poly, 0.0, 1.0);
    return echo * (1.0 - 0.8 * cov) + col;
}
