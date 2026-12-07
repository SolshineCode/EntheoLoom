// Flower of Life: circles of radius R centred on a hexagonal lattice of spacing R, out to `rings` rings.
vec3 look(vec2 p, vec2 uv) {
    float rings = p_rings;
    float R = p_size / (rings + 1.0);
    p = rot(ang(p_spin) / 6.0) * p;                          // whole sixth-turns per loop
    float hw = p_line * PX720;
    const float S3 = 0.8660254;
    float j0 = floor(p.y / (R * S3) + 0.5);
    float i0 = floor(p.x / R - 0.5 * j0 + 0.5);
    vec3 col = vec3(0.0);
    float r = length(p);
    for (int dj = -2; dj <= 2; dj++) {
        for (int di = -2; di <= 2; di++) {
            float i = i0 + float(di), j = j0 + float(dj);
            float hd = (abs(i) + abs(j) + abs(i + j)) * 0.5;      // hex distance from the centre circle
            if (hd > rings) continue;
            vec2 c = vec2((i + 0.5 * j) * R, j * R * S3);
            vec2 q = p - c;
            float d = abs(length(q) - R);
            if (d > 0.08) continue;
            // bead angle measured from the circle's own direction out of the centre, so the picture keeps its
            // sixfold symmetry and a sixth-turn maps it onto itself (the centre circle carries six beads)
            float th = atan(q.y, q.x) - (hd > 0.0 ? atan(c.y, c.x) : 0.0);
            float nb = hd > 0.0 ? p_beads : 6.0;
            float bead = 0.4 + 0.6 * pow(0.5 + 0.5 * cos(nb * th - ang(p_bead_rate)), 3.0);
            float wv = 0.4 + 0.6 * cos(TAU * (hd / (rings + 1.0) - cyc(p_wave))) * 0.5 + 0.3;
            float cov = aa_line(d, hw) + p_halo * 0.5 * exp(-d / (5.0 * PX720));
            col += palc(0.13 * hd + 0.35 * r) * cov * bead * wv;
        }
    }
    // two bounding rings
    float Ro = R * (rings + 1.0);
    for (int k = 0; k < 2; k++) {
        float d = abs(r - Ro - float(k) * 3.0 * hw - 2.0 * hw);
        col += palc(0.5 + 0.35 * r + 0.1 * float(k)) * (aa_line(d, hw * 0.8) + p_halo * 0.4 * exp(-d / (5.0 * PX720)));
    }
    return col;
}
