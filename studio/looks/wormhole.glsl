// Wormhole: walls coloured by torus noise (periodic around and along), travel by whole repeats per loop.
vec3 look(vec2 p, vec2 uv) {
    vec2 c = p_sway * vec2(cos(ang(1.0)), sin(ang(1.0)));
    float r0 = length(p);
    vec2 q = p - c / (1.0 + 5.0 * r0 * r0);
    float r = max(length(q), 1e-4);
    float a = atan(q.y, q.x) / TAU;
    float z = 0.3 / r;
    float along = z * 0.12 + cyc(p_speed);                      // one unit = one repeat of the wall pattern
    float around = a + p_twist * z + cyc(p_spin);
    float n1 = tnoise(around, along, p_around, p_along);
    float n2 = tnoise(around + 0.31, along + 0.17, 2.0 * p_around, 2.0 * p_along);
    float n3 = tnoise(around - 0.21, along + 0.43, 4.0 * p_around, 4.0 * p_along);
    float n = n1 + 0.5 * n2 + 0.25 * n3;
    float body = smoothstep(-0.25, 0.75, n);
    float fil = gridline(n * 3.0, 0.05) * p_filaments;
    float fog = smoothstep(0.02, 0.45, r) * exp(-0.02 * z);
    float rim = smoothstep(0.6, 1.4, r);                        // nearest walls a little dimmer: room for overlays
    vec3 col = palc(0.4 * n + 0.02 * z) * body * body * 0.9 + palc(0.4 * n + 0.5) * fil;
    return col * fog * (1.0 - 0.35 * rim);
}
