// Sri Yantra-like figure. Triangles are given by base height, apex height and base half width, in units of the
// inner circle radius; base corners sit on the circle. Not a canonical construction: proportions chosen by eye.
float sy_tri(vec2 q, float yb, float ya, out float inside) {
    float w = sqrt(max(1.0 - yb * yb, 0.0)) * 0.985;
    vec2 a = vec2(-w, yb), b = vec2(w, yb), c = vec2(0.0, ya);
    float d = min(min(sd_segment(q, a, b), sd_segment(q, b, c)), sd_segment(q, c, a));
    // inside test: below/above the base and inside both slanted edges
    float s = sign(ya - yb);
    float e1 = (q.y - yb) * s;
    float t = (q.y - yb) / (ya - yb);
    float half_w = w * (1.0 - t);
    inside = step(0.0, e1) * step(t, 1.0) * step(abs(q.x), half_w);
    return d;
}

float petal(vec2 q, float r0, float r1, float n) {   // outline distance of n touching petals between r0 and r1
    vec2 k = krep(q, n);
    float len = r1 - r0;
    float x = clamp((k.x - r0) / len, 0.0, 1.0);
    float wid = sin(PI / n) * (r0 + 0.35 * len);              // neighbouring petals touch near the base
    float hwid = wid * pow(sin(PI * min(x * 1.15, 1.0)), 0.6) * (1.0 - 0.75 * x * x);
    float d = (abs(k.y) - hwid) * 0.8;
    return max(d, max(r0 - k.x, k.x - r1));
}

vec3 look(vec2 p, vec2 uv) {
    float S = p_size * (1.0 + p_breath * swave(p_breath_rate, 0.0));
    vec2 q = p / (S * 0.55);                       // inner circle radius = 0.55 of the square half size
    float hw = p_line * PX720 / (S * 0.55);
    float hk = 6.0 * PX720 / (S * 0.55);
    vec3 col = vec3(0.0);
    float yb[9] = float[9](0.80, -0.65, 0.60, -0.47, 0.42, -0.28, 0.30, -0.15, 0.13);
    float ya[9] = float[9](-0.95, 0.95, -0.70, 0.70, -0.55, 0.50, -0.25, 0.25, -0.03);
    float fillsum = 0.0;
    for (int i = 0; i < 9; i++) {
        float ins;
        float d = sy_tri(q, yb[i], ya[i], ins);
        float on = pow(0.5 + 0.5 * cos(TAU * (float(i) / 9.0 - cyc(p_sequence))), 4.0);
        float cov = fill(d * (S * 0.55) - hw * (S * 0.55)) + p_halo * 0.4 * exp(-d / hk);
        col += palc(float(i) / 9.0 * 0.6) * cov * (0.35 + 0.9 * on);
        fillsum += ins * (0.3 + on);
    }
    // overlapping fills make the classic woven cells: alternate by how many triangles cover the point
    col += palc(0.15 * fillsum + 0.3) * p_fill * (0.5 + 0.5 * cos(PI * fillsum)) * step(length(q), 1.0) * 0.6;
    // bindu
    float db = length(q - vec2(0.0, 0.07));
    col += palc(0.9) * (fill(db * S * 0.55 - 3.0 * PX720) * 1.4 + 0.7 * exp(-db / (2.0 * hk)));
    // circles and lotus rings
    float r = length(q);
    col += palc(0.55) * aa_line((r - 1.03) * S * 0.55, p_line * PX720);
    col += palc(0.6) * aa_line((r - 1.07) * S * 0.55, p_line * PX720 * 0.7);
    vec2 q8 = rot(ang(p_petal_spin) * TAU / 8.0 / TAU) * q;
    vec2 q16 = rot(-ang(p_petal_spin) * TAU / 16.0 / TAU) * q;
    float dp8 = petal(q8, 1.08, 1.38, 8.0);
    float dp16 = petal(q16, 1.40, 1.62, 16.0);
    col += palc(0.35) * (aa_line(dp8 * S * 0.55, p_line * PX720) + p_halo * 0.3 * exp(-abs(dp8) / hk));
    col += palc(0.45) * (aa_line(dp16 * S * 0.55, p_line * PX720) + p_halo * 0.3 * exp(-abs(dp16) / hk));
    col += palc(0.62) * aa_line((r - 1.40) * S * 0.55, p_line * PX720 * 0.7);
    col += palc(0.66) * aa_line((r - 1.64) * S * 0.55, p_line * PX720);
    col += palc(0.70) * aa_line((r - 1.68) * S * 0.55, p_line * PX720 * 0.7);
    // bhupura: three nested squares with a T gate in the middle of every side
    vec2 a = abs(q);
    if (a.y > a.x) a = a.yx;
    for (int k = 0; k < 3; k++) {
        float B = 1.74 + 0.045 * float(k);
        float d = min(sd_box(a - vec2(B, 0.0), vec2(0.05, 0.30)), sd_box(a, vec2(B))) ;
        d = max(d, -sd_box(a - vec2(B + 0.03, 0.0), vec2(0.06, 0.20 - 0.04 * float(k))));
        col += palc(0.8 + 0.05 * float(k)) * (aa_line(d * S * 0.55, p_line * PX720 * (k == 1 ? 1.0 : 0.7))
                                               + p_halo * 0.2 * exp(-abs(d) / hk));
    }
    return col;
}
