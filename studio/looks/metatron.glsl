// Metatron's Cube: a centre, an inner and an outer hexagon of centres (13 in all), a circle on each and a line
// between every pair, drawn on a plane that precesses in 3D.
vec2 mc_centre(int k, float D) {
    if (k == 0) return vec2(0.0);
    int ring = (k - 1) / 6;
    float a = PI / 6.0 + float((k - 1) - ring * 6) * PI / 3.0;
    return float(ring + 1) * D * vec2(cos(a), sin(a));
}

vec3 look(vec2 p, vec2 uv) {
    float D = p_size / 2.5;
    vec3 pt = plane_tilt(p, p_tilt * sin(ang(p_wobble)), p_tilt * cos(ang(p_wobble)), 3.0);
    vec2 q = rot(ang(p_spin) / 6.0) * pt.xy;
    float hw = p_line * PX720;
    float hk = 6.0 * PX720;
    vec3 col = vec3(0.0);
    float rq = length(q);
    for (int k = 0; k < 13; k++) {
        vec2 c = mc_centre(k, D);
        float ring = k == 0 ? 0.0 : float((k - 1) / 6 + 1);
        float d = abs(length(q - c) - 0.5 * D);
        col += palc(0.18 * ring + 0.5) * (aa_linew(d, hw) * 0.9 + p_halo * 0.5 * exp(-d / hk));
        float dn = length(q - c);
        col += palc(0.18 * ring) * (fillw(dn - 2.2 * hw) + 0.6 * exp(-dn / (1.5 * hk)));
    }
    for (int a = 0; a < 12; a++) {
        vec2 A = mc_centre(a, D);
        for (int b = a + 1; b < 13; b++) {
            vec2 B = mc_centre(b, D);
            vec2 pa = q - A, ba = B - A;
            float L = length(ba);
            float t = clamp(dot(pa, ba) / (L * L), 0.0, 1.0);
            float d = length(pa - ba * t);
            if (d > 12.0 * hk) continue;
            float s = abs(t - 0.5) * L / D;                          // distance from the line's middle
            float pulse = pow(0.5 + 0.5 * cos(TAU * (s * p_pulses - cyc(p_flow))), 6.0);
            float cov = aa_linew(d, hw * 0.8) + p_halo * 0.35 * exp(-d / hk);
            col += palc(0.12 * L / D + 0.25 * rq / D) * cov * (0.22 + 1.2 * pulse);
        }
    }
    return col * pt.z;
}
