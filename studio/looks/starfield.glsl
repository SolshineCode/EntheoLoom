// Starfield. Layer k sits at depth z = fract(k / L - phase * speed) (1 far, 0 near); when it passes the viewer it
// starts again far away as a new instance m. Instance identity is m modulo the passes per loop, so the same stars
// are back in the same place when the loop wraps. Stars brighten in from the distance and streak as they pass.
vec3 look(vec2 p, vec2 uv) {
    p = rot(ang(p_spin)) * p;
    float L = p_layers;
    float C = max(abs(p_speed), 1.0);
    vec3 col = vec3(0.0);
    for (int k = 0; k < 12; k++) {
        if (float(k) >= L) break;
        float t = float(k) / L - cyc(p_speed);
        float z = fract(t);
        float m = floor(t);
        float ident = float(k) + L * mod(m, C);
        float zz = mix(0.06, 1.0, z);
        float fade = smoothstep(1.0, 0.7, z) * smoothstep(0.0, 0.1, z);
        float world = zz * 3.0;
        vec2 g = p * world * p_density;
        vec2 id = floor(g);
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            vec2 cid = id + vec2(float(i), float(j));
            vec4 h = hash44(vec4(cid, ident, 0.0) + u_seed);
            if (h.z > p_fill_rate) continue;
            vec2 sp = (cid + 0.5 + 0.8 * (h.xy - 0.5)) / (p_density * world);   // star position on screen
            vec2 dv = p - sp;
            float ls = length(sp);
            vec2 rad = ls > 1e-4 ? sp / ls : vec2(1.0, 0.0);
            float along = dot(dv, rad), across = dot(dv, vec2(-rad.y, rad.x));
            float st = 1.0 + p_streak * (1.0 - zz) * (1.0 - zz) * ls * 4.0;
            along = along < 0.0 ? along / st : along;                // the streak trails behind, toward the centre
            float d = length(vec2(along, across));
            float size = p_size * PX720 * (0.6 + 2.0 * (1.0 - zz) * (1.0 - zz));
            float core = fill(d - size);
            float halo = 0.4 * exp(-d / (2.5 * size));
            vec3 sc = mix(vec3(1.0), palc(h.x * 0.7 + 0.15 * h.w), p_colour);
            // fade out before the edge of the 3x3 cell search so no streak or halo is cut off in a square
            float reach = 1.0 - smoothstep(0.6, 1.0, length(dv) * p_density * world);
            col += sc * (core + halo) * fade * reach * (0.6 + 0.6 * h.w) * (1.4 - zz);
        }
    }
    return col;
}
