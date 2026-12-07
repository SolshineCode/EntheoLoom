// Kene-like line work. Each motif is a "stepped cross" distance: the smaller of two stretched max-norms (a plus
// sign) cut by a diamond. Motifs sit on a lattice whose odd rows are offset by half a period; a point takes the
// smallest motif distance of its neighbours, so outlines of neighbouring motifs meet in an angular maze.
float kene_f(vec2 l) {
    vec2 a = abs(l);
    float cross_ = min(max(a.x * p_arm, a.y), max(a.x, a.y * p_arm));
    float diamond = (a.x + a.y) * p_cut;
    return max(cross_, diamond) ;
}

vec3 look(vec2 p, vec2 uv) {
    float P = 2.0;                                              // lattice period in motif units
    vec2 q = p * p_scale + vec2(cyc(p_pan) * P, 0.0);
    float row = floor(q.y / P + 0.5);
    float best = 1e9, second = 1e9, bid = 0.0;
    for (int j = -1; j <= 1; j++) {
        float rj = row + float(j);
        float off = mod(rj, 2.0) * 0.5 * P;
        float col0 = floor((q.x - off) / P + 0.5);
        for (int i = -1; i <= 1; i++) {
            vec2 c = vec2((col0 + float(i)) * P + off, rj * P);
            float f = kene_f((q - c) / (0.5 * P));
            if (f < best) { second = best; best = f; bid = mod(rj, 2.0); }
            else if (f < second) second = f;
        }
    }
    // outline steps flow outward three at a time: the primary / fine pattern repeats every three steps, so a whole
    // number of three-step moves per loop closes it. Colours use the unflowed distance for the same reason.
    float x = best * p_lines - 3.0 * cyc(p_flow);
    float fb = max(fwidth(best), 0.6 * px() * p_scale);       // floored: ties between motifs must not blow up
    float wx = max(fwidth(x), fb * p_lines);
    float hw = p_line * PX720;
    // both neighbouring outlines are evaluated and the brighter wins, so nothing jumps where floor() changes its mind
    float k0 = floor(x), lum = 0.0;
    for (int e = 0; e < 2; e++) {
        float k = k0 + float(e);
        float d = abs(x - k) * px() / wx;                       // distance to that outline in look units
        float isP = step(mod(k, 3.0), 0.5);
        float l = isP * aa_line(d, hw) * 1.15 + (1.0 - isP) * aa_line(d, hw * 0.5) * p_fine * 0.85;
        lum = max(lum, l);
    }
    lum = mix(lum, 0.25, smoothstep(0.3, 0.8, wx));            // outlines closer than a few pixels: their mean
    float gap = (second - best) * px() / fb;
    float seam = aa_line(gap, hw * 0.9);                        // where two motifs meet
    vec3 col = palc(0.35 * best) * lum * 1.4;                      // colour from the distance only: continuous at ties
    col += palc(0.35 * best + 0.6) * seam * 0.9;
    float core = fill(best * px() / fb - 5.0 * hw);
    col += palc(0.85) * core;
    return col;
}
