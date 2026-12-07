// Beadwork: a square lattice of round beads. The motif is a function of the bead's position in its tile, mirrored
// about the tile centre, so tiles join seamlessly. Bands are whole beads wide; colour flows by whole palette cycles.
vec3 look(vec2 p, vec2 uv) {
    float N = p_beads;
    float T = p_tile;
    vec2 g = p * N * 0.5 + vec2(1.0, 1.0) * cyc(p_pan) * T;
    vec2 id = floor(g);
    vec2 f = fract(g) - 0.5;
    vec2 t = mod(id, T) - (T - 1.0) * 0.5;                      // symmetric about the tile centre
    vec2 m = abs(t);
    float l1 = m.x + m.y, li = max(m.x, m.y);
    float th = atan(t.y, t.x);
    float star = length(t) * (0.82 + 0.3 * (0.5 + 0.5 * cos(8.0 * th)));   // eight-pointed star contours
    float band = floor(star / p_band);
    float black = step(p_gap - 1.5, mod(band, p_gap));         // every gap-th band is empty
    // a second motif in the tile corners (offset by half a tile) fills the space between stars
    vec2 m2 = abs(mod(id + T * 0.5, T) - (T - 1.0) * 0.5);
    float dia = m2.x + m2.y;
    float corner = step(dia, T * 0.28) * step(T * 0.5, star);
    vec3 c = pal(band * 0.137 - u_phase * p_flow + u_phase * p_pal_rate);
    vec3 c2 = pal(dia * 0.11 + 0.5 + u_phase * p_flow + u_phase * p_pal_rate);
    float on = (1.0 - black) * (1.0 - corner);
    // bead shape: a soft round bead with a highlight, black gaps between beads
    float r = length(f);
    float px_b = px() * N * 0.5;                                // one pixel in bead units
    float body = 1.0 - smoothstep(0.42 - px_b, 0.42 + px_b, r);
    float shade = 0.55 + 0.45 * (1.0 - smoothstep(0.0, 0.45, length(f - vec2(-0.12, 0.12))));
    float hl = (1.0 - smoothstep(0.0, 0.12, length(f - vec2(-0.14, 0.15)))) * p_shine;
    float hole = smoothstep(0.05, 0.08 + px_b, r);              // the thread hole
    vec3 bead = (c * on + c2 * corner) * shade * hole + vec3(hl) * (on + corner);
    return bead * body;
}
