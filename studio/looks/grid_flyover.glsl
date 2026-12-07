// Fly-over: a ground plane z = h / (horizon - y), `tiles` tiles per unit, travel by whole tiles per loop. Widths are
// in pixels from the screen footprint and clamped; detail fades to black with distance instead of to grey mush.
// A tile's colour uses its row index modulo the tiles passed per loop, so it lines up again at the wrap.
float fly_line(float x, float fw, float hw_world, float k720) {
    float d = abs(x - floor(x + 0.5)) / fw;
    float h = clamp(hw_world / fw, 0.7 * k720, 3.0 * k720);
    return 1.0 - smoothstep(h - 0.75, h + 0.75, d);
}

vec3 look(vec2 p, vec2 uv) {
    float hy = p_horizon;
    vec2 s = p;
    float ceil_side = 0.0;
    if (p_mirror > 0.5 && s.y > hy) { s.y = 2.0 * hy - s.y; ceil_side = 1.0; }
    vec3 g = ground(s, hy, p_height);
    float x = g.x * p_tiles + p_sway * sin(ang(1.0));
    float z = g.y * p_tiles + cyc(p_speed);
    float fx = max(fwidth(x), 1e-7), fz = max(fwidth(z), 1e-7);
    float k720 = PX720 / px();
    float C = max(abs(p_speed), 1.0);
    vec2 id = vec2(floor(x), mod(floor(z), C));
    vec2 f = vec2(fract(x), fract(z)) - 0.5;
    float fw = max(fx, fz);
    float far = 1.0 - smoothstep(0.08, 0.3, fw);               // lines closer than a few pixels fade out
    float lines = max(fly_line(x, fx, 0.02, k720), fly_line(z, fz, 0.02, k720)) * far;
    vec2 pxs = vec2(fx, fz);
    float det = 1.0 - smoothstep(0.02, 0.07, fw);               // ornaments need more pixels than lines
    float hw = clamp(0.015 / length(pxs), 0.6 * k720, 2.2 * k720);
    float dring = abs(length(f) - 0.3) / length(pxs);
    float ddia = abs(abs(f.x) + abs(f.y) - 0.42) / length(pxs);
    float ring = 1.0 - smoothstep(hw - 0.75, hw + 0.75, dring);
    float dia = 1.0 - smoothstep(hw - 0.75, hw + 0.75, ddia);
    float dj = length(f / pxs);
    float jr = 0.08 / max(fx, fz);
    float jewel = 1.0 - smoothstep(jr - 0.75, jr + 0.75, dj);
    float row = pow(0.5 + 0.5 * cos(TAU * (id.y / C - cyc(p_rows))), 4.0);
    float h = hash12(vec2(id.x, id.y) + u_seed.xy);
    float fog = exp(-g.y * p_fog) * g.z;
    vec3 col = palc(0.1) * lines * 0.9
             + palc(0.35 + 0.2 * h) * (ring + dia * 0.8) * det * p_ornament
             + palc(0.7 + 0.3 * h) * jewel * det * (0.25 + 1.2 * row);
    col *= fog;
    // horizon: a fine glowing line and a soft band
    float dyh = abs(p.y - hy);
    float hl = exp(-dyh / (2.0 * PX720)) * 0.9 + exp(-dyh / 0.035) * 0.18;
    col += palc(0.15) * hl;
    return col * (1.0 - 0.15 * ceil_side);
}
