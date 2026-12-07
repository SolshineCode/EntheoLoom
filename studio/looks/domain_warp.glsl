// Domain warping (Quilez, "warp"): v = f(p + w * f(p + w * f(p))) with f a looping fractal noise. Few octaves in
// the warp layers keep the currents broad; the brightness curve sends the valleys to true black.
vec3 look(vec2 p, vec2 uv) {
    vec2 q = p * p_scale;
    float c = p_cycles, R = p_evolve;
    vec2 a = vec2(lfbm(q, c, R, 3), lfbm(q + vec2(5.2, 1.3), c, R, 3));
    vec2 b = vec2(lfbm(q + p_warp * a + vec2(1.7, 9.2), c, R, 3), lfbm(q + p_warp * a + vec2(8.3, 2.8), c, R, 3));
    float v = lfbm(q + p_warp * b, c, R, 4);
    float lum = pow(smoothstep(p_black, p_black + 0.7, v), p_contrast);
    float hi = smoothstep(0.15, 0.6, length(b));
    vec3 col = mix(palc(0.45 * v + 0.3 * length(a)), palc(0.45 * v + 0.5), hi * 0.6);
    // fine bright veins where the warped field folds
    float vein = smoothstep(0.85, 1.0, 1.0 - abs(b.x - b.y) * 4.0) * 0.35;
    return col * (lum * 1.2 + vein * lum);
}
