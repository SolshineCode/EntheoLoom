// Ring tunnel: depth z = 1 / r; rings at whole values of the travelled depth zz. Line widths are worked out in
// pixels from the screen footprint of zz and clamped, so near rings stay fine lines and far rings fade into the
// dark centre instead of shimmering. A ring's colour comes from its index modulo the rings passed per loop, so the
// colours line up again when the loop wraps.
vec3 look(vec2 p, vec2 uv) {
    vec2 c = p_sway * vec2(sin(ang(1.0)), 0.5 * sin(ang(2.0)));
    float r0 = length(p);
    vec2 q = p - c / (1.0 + 4.0 * r0 * r0);                    // the far end moves most: a bending tunnel
    float r = max(length(q), 1e-4);
    float a = atan(q.y, q.x) / TAU;                            // -0.5 .. 0.5
    float fa = max(fw_turns(q), 1e-7);                         // turns per pixel
    float z = 0.35 / r;
    float zz = z * p_density + cyc(p_speed);
    float fz = max(fwidth(zz), 1e-7);                          // ring spacings per pixel
    float k720 = PX720 / px();                                 // render pixels per 720p pixel
    float C = max(abs(p_speed), 1.0);
    float idx = floor(zz + 0.5);
    // rings: world width p_ring_w of a spacing, shown between 0.8 and 4 pixels wide (720p)
    float dz = abs(zz - idx) / fz;                             // pixels to the nearest ring
    float hw = clamp(p_ring_w / fz, 0.8 * k720, 4.0 * k720);
    float ring = 1.0 - smoothstep(hw - 0.75, hw + 0.75, dz);
    float far = 1.0 - smoothstep(0.12, 0.45, fz);              // rings closer than a few pixels fade out
    // beads on every ring, sized in world units, clamped in pixels, never wider than their share of the ring
    float an = a * p_beads + cyc(p_spin);
    float dx = (fract(an) - 0.5) / (p_beads * fa);             // pixels along the ring to the bead centre
    float cellpx = 1.0 / (p_beads * fa);
    float br = min(clamp(0.09 / fz, 1.2 * k720, 10.0 * k720), 0.38 * cellpx);
    float db = length(vec2(dx, dz)) - br;
    float bead = 1.0 - smoothstep(-0.75, 0.75, db);
    // rails along the tunnel walls
    float da = abs(fract(a * p_rails + 0.5) - 0.5) / (p_rails * fa);
    float rail = (1.0 - smoothstep(0.6 * k720 - 0.75, 0.6 * k720 + 0.75, da)) * (1.0 - smoothstep(0.02, 0.1, p_rails * fa));
    float fog = smoothstep(0.02, 0.3, r) * exp(-0.03 * z);
    float near = smoothstep(0.08, 0.3, z);
    vec3 ringc = palc(mod(idx, C) / C * 0.5);
    vec3 beadc = palc(mod(idx, C) / C * 0.5 + 0.5);
    vec3 col = ringc * ring * 0.9 * far + beadc * bead * 1.25 * far + palc(0.25) * rail * p_lattice;
    return col * fog * near;
}
