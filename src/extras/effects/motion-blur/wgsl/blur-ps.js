// The reconstruction filter, gathering the scene along the velocities with a centered shutter,
// weighted by which of the center and each sample is in front.
export default /* wgsl */`
    varying uv0: vec2f;

    var sourceTexture: texture_2d<f32>;
    var sourceTextureSampler: sampler;
    var motionVelocity: texture_2d<f32>;
    var motionVelocitySampler: sampler;
    var motionNeighbors: texture_2d<f32>;
    var motionNeighborsSampler: sampler;
    uniform motionShutter: f32;

    // each half of the exposure is limited to one tile, the reach of the NeighborMax
    fn motionBlurRadius(velocity: vec2f) -> vec2f {
        let v = velocity * (0.5 * uniform.motionShutter);
        let r = length(v);
        return v * (smoothstep(0.25, 0.75, r) * min(1.0, 16.0 / max(r, 0.001)));
    }

    fn motionBlurCoverage(delta: vec2f, v: vec2f) -> f32 {
        let along = clamp(dot(delta, v) / max(dot(v, v), 0.001), -1.0, 1.0);
        return 1.0 - smoothstep(0.25, 1.25, length(delta - along * v));
    }

    @fragment
    fn fragmentMain(input: FragmentInput) -> FragmentOutput {
        var output: FragmentOutput;
        let uv = uv0;
        let size = vec2f(textureDimensions(motionVelocity, 0));
        let scene = textureSampleLevel(sourceTexture, sourceTextureSampler, uv, 0.0);
        var color = scene.rgb;

        let texel = vec2i(uv * size);
        let dominant = motionBlurRadius(textureLoad(motionNeighbors, texel / 16, 0).xy);
        let extent = length(dominant);
        if (extent > 0.25) {
            let center = textureLoad(motionVelocity, texel, 0).xyz;
            let local = motionBlurRadius(center.xy);
            let localLength = length(local);

            // a tile can hold a fast object in front of a near static background, so both paths are
            // searched, the local one keeping the direction of an ordinary camera pan
            let search = mix(local, dominant, smoothstep(0.5, 3.0, extent - localLength));
            let count = min(8.0, max(2.0, extent * 0.75));
            let jitter = fract(52.982 * fract(dot(vec2f(texel), vec2f(0.06711, 0.00584)))) - 0.5;
            var weight = 1.0;
            for (var i = 1; i <= i32(ceil(count)); i++) {
                let path = select(search, local, (i % 2 == 0) && localLength > 0.5);
                let t = (f32(i) + jitter * 0.55) / (count + 0.5);
                let shutter = clamp(count + 1.0 - f32(i), 0.0, 1.0) * (1.0 - 0.4 * t * t);
                for (var side = -1; side <= 1; side += 2) {
                    let delta = path * (t * f32(side));
                    let pos = clamp(uv + delta / size, 0.5 / size, 1.0 - 0.5 / size);
                    let sampleData = textureLoad(motionVelocity, vec2i(pos * size), 0).xyz;

                    // a closer sample covers this pixel when its own streak reaches it, and a
                    // farther one shows through as the center surface moves away
                    let incoming = motionBlurCoverage(delta, motionBlurRadius(sampleData.xy));
                    let outgoing = motionBlurCoverage(delta, local);
                    let behind = smoothstep(-0.025, 0.025, (sampleData.z - center.z) / center.z);
                    let w = shutter * mix(incoming, outgoing, behind);
                    color += w * textureSampleLevel(sourceTexture, sourceTextureSampler, pos, 0.0).rgb;
                    weight += w;
                }
            }
            color /= weight;
        }

        output.color = vec4f(color, scene.a);
        return output;
    }
`;
