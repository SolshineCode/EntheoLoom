// Lotus mandala: petal layers drawn outside in, each petal filled with a gradient, outlined and veined.
vec3 look(vec2 p, vec2 uv) {
    float S = p_size;
    float hw = p_line * PX720;
    float r = length(p) / S;
    vec2 q = p / S;
    vec3 col = vec3(0.0);
    float ns[4] = float[4](24.0, 16.0, 12.0, 8.0);
    float r0s[4] = float[4](0.74, 0.52, 0.33, 0.17);
    float r1s[4] = float[4](1.00, 0.80, 0.60, 0.40);
    for (int i = 0; i < 4; i++) {
        float n = ns[i];
        float dir = (i % 2 == 0) ? 1.0 : -1.0;
        float turn = dir * ang(p_spin) / n;
        vec2 k = krep(rot(turn) * q, n);
        float len = r1s[i] - r0s[i];
        float x = (k.x - r0s[i]) / len;
        float wid = sin(PI / n) * (r0s[i] + 0.55 * len);
        float hwid = wid * pow(clamp(x, 0.0, 1.0), 0.45) * pow(clamp(1.0 - x, 0.0, 1.0), 0.8) * 1.75;
        float d = (abs(k.y) - hwid) * 0.85 * S;
        d = max(d, max(r0s[i] - k.x, k.x - r1s[i]) * S);
        float ins = fill(d);
        float outl = aa_line(d, hw);
        float vein = aa_line(k.y * S, hw * 0.6) * smoothstep(0.02, 0.1, x) * smoothstep(0.92, 0.75, x);
        float vein2 = aa_line((abs(k.y) - hwid * 0.5) * S, hw * 0.45) * smoothstep(0.1, 0.2, x) * smoothstep(0.85, 0.7, x);
        float wv = 0.6 + 0.4 * cos(TAU * (float(3 - i) / 4.0 - cyc(p_wave)));
        float tone = float(i) * 0.21;
        vec3 body = palc(tone + 0.3 * x) * (0.15 + 0.85 * x * x) * p_fill * wv;
        vec3 line = palc(tone + 0.5) * wv;
        col = mix(col, body, ins);                                // inner layers cover outer ones
        col += line * (outl + p_veins * (vein + vein2) * ins);
    }
    // bead rings between layers
    float rb[3] = float[3](0.71, 0.49, 0.30);
    float nb[3] = float[3](48.0, 36.0, 24.0);
    for (int i = 0; i < 3; i++) {
        float n = nb[i];
        float dir = (i % 2 == 0) ? -1.0 : 1.0;
        vec2 k = krep(rot(dir * ang(p_bead_spin) / n) * q, n);
        float db = length(k - vec2(rb[i], 0.0)) * S - 2.6 * hw;
        col = mix(col, palc(0.6 + 0.2 * float(i)) * 1.1, fill(db));
    }
    // centre star and rings
    float star = sd_ngon(rot(ang(p_spin) / p_star) * q, 0.13, p_star);
    vec2 ks = kfold(rot(ang(p_spin) / p_star) * q, p_star);
    float spike = sd_segment(ks, vec2(0.0), vec2(0.15, 0.0));
    col = mix(col, palc(0.9) * 0.5, fill(star * S));
    col += palc(0.95) * (aa_line(star * S, hw) + aa_line(spike * S, hw * 0.7));
    col += palc(0.1) * (fill(length(q) * S - 4.0 * hw) * 1.3);
    col += palc(0.3) * aa_line((r - 1.03) * S, hw * 0.8);
    return col;
}
