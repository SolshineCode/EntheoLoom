// Polygon tunnel: the polygon "radius" rn = r cos(angle to the nearest side's normal) / cos(pi / n) makes depth
// z = 1 / rn constant along polygon frames. The twist uses the untravelled depth so it never breaks the loop.
// Widths are computed in pixels from seam-safe footprints and clamped (see ring_tunnel).
vec3 look(vec2 p, vec2 uv) {
    float n = p_sides;
    float r = max(length(p), 1e-4);
    float zg = 0.4 / r;                                         // geometric depth before the polygon correction
    float th = atan(p.y, p.x) + p_twist * zg + ang(p_spin) / n;
    float w = TAU / n;
    float local = mod(th, w) - 0.5 * w;                         // angle from the middle of the nearest side
    float rn = r * cos(local) / cos(0.5 * w);
    float z = 0.4 / max(rn, 1e-4);
    float zz = z * p_density + cyc(p_speed);
    float fz = max(fwidth(zz), 1e-7);
    float ft = max(fw_turns(p) * TAU / w + abs(p_twist) * fwidth(zg) / w, 1e-7);   // sides per pixel
    float k720 = PX720 / px();
    float C = max(abs(p_speed), 1.0);
    float idx = floor(zz);
    float side = local / w + 0.5;                               // 0 .. 1 across the side
    float s = side * p_panels;
    // frames: a bold line and a fine one just behind it
    float d1 = abs(zz - floor(zz + 0.5)) / fz;
    float d2 = abs(zz + 0.14 - floor(zz + 0.64)) / fz;
    float h1 = clamp(0.035 / fz, 0.9 * k720, 3.5 * k720);
    float h2 = clamp(0.012 / fz, 0.6 * k720, 1.5 * k720);
    float far = 1.0 - smoothstep(0.1, 0.4, fz);
    float fr = (1.0 - smoothstep(h1 - 0.75, h1 + 0.75, d1)) + 0.6 * (1.0 - smoothstep(h2 - 0.75, h2 + 0.75, d2));
    // corner struts (where one side meets the next)
    float ds = min(side, 1.0 - side) / ft;
    float strut = 1.0 - smoothstep(0.9 * k720 - 0.75, 0.9 * k720 + 0.75, ds);
    // ornament in each panel: a diamond outline and a jewel, line widths in pixels
    vec2 f = vec2(fract(s) - 0.5, fract(zz) - 0.56);
    vec2 pxs = vec2(ft * p_panels, fz);                         // cell units per pixel, both directions
    float ddia = abs(abs(f.x) + abs(f.y) * 1.15 - 0.3) / length(pxs);
    float hd = clamp(0.02 / length(pxs), 0.7 * k720, 2.5 * k720);
    float diamond = 1.0 - smoothstep(hd - 0.75, hd + 0.75, ddia);
    float dj = length(f / pxs * vec2(1.0, 1.0)) ;               // pixels to the panel centre (anisotropic)
    float jr = min(0.07 / max(pxs.x, pxs.y), 12.0 * k720);
    float jewel = 1.0 - smoothstep(jr - 0.75, jr + 0.75, dj);
    float det = 1.0 - smoothstep(0.03, 0.12, max(pxs.x, pxs.y));
    float chase = 0.5 + 0.5 * pow(0.5 + 0.5 * cos(TAU * (idx / C - cyc(p_chase))), 3.0);
    float fog = smoothstep(0.015, 0.3, r) * exp(-0.035 * z);
    float near = smoothstep(0.06, 0.3, z);
    vec3 col = palc(mod(idx, C) / C * 0.35) * fr * chase * 1.2 * far
             + palc(0.5) * strut * 0.55 * far
             + palc(mod(idx, C) / C * 0.35 + 0.25) * diamond * det * (0.45 + 0.55 * chase)
             + palc(mod(idx, C) / C * 0.35 + 0.6) * jewel * det * 1.3 * chase;
    return col * fog * near;
}
