// Light trails: sparks on a rose curve r = cos(k t) (whole trips per loop). Each frame draws the stretch of curve
// the spark covered since the previous frame (four short segments), so trails are continuous strokes, not dots.
// Feedback keeps them with a per-beat decay and a slight scale toward the centre; the kaleidoscope fold is applied
// to the stroke lookup, so the strokes are mirrored and so are their trails.
vec2 rose(float t) { return p_size * cos(p_petals * t) * vec2(cos(t), sin(t)); }

vec3 look(vec2 p, vec2 uv) {
    vec2 q = p / pow(p_drift, u_step_beats);
    vec3 echo = max(prev(p_to_uv(q)) * pow(p_decay, u_step_beats) - 0.02 * u_step_beats, 0.0);
    vec2 f = p_folds > 1.5 ? kfold(p, p_folds) : p;
    float hw = p_spark * PX720;
    float dphase = u_step_beats / u_beats;                      // phase covered by one frame
    vec3 col = vec3(0.0);
    for (int k = 0; k < 6; k++) {
        if (float(k) >= p_sparks) break;
        float t1 = TAU * (u_phase * p_travel + float(k) / p_sparks);
        float t0 = t1 - TAU * dphase * p_travel;
        float d = 1e9;
        vec2 a = rose(t0);
        for (int s = 1; s <= 4; s++) {
            vec2 b = rose(mix(t0, t1, float(s) / 4.0));
            d = min(d, sd_segment(f, a, b));
            a = b;
        }
        float head = length(f - rose(t1));
        col += palc(float(k) / p_sparks) * (fill(d - hw) * 1.1 + 0.35 * exp(-d / (2.5 * hw)));
        col += vec3(1.0) * fill(head - 1.6 * hw) * 0.8;
    }
    return max(echo, col);
}
