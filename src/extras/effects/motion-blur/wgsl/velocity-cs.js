// The velocity of each pixel in pixels, from the motion of the camera reconstructed from the depth,
// without the camera jitter, or from the motion of the object rendered to it, packed beside its
// linear depth. Each 16x16 workgroup also reduces its velocities to the longest, its TileMax.
// McGuire et al. 2012, "A Reconstruction Filter for Plausible Motion Blur".
export default /* wgsl */`
    var motionDepth: texture_2d<uff>;
    var objectMotion: texture_2d<f32>;
    var motionOutput: texture_storage_2d<rgba16float, write>;
    var tileOutput: texture_storage_2d<rgba16float, write>;
    uniform motionProjection: mat4x4f;
    uniform motionJitter: vec4f;
    uniform motionPlanes: vec4f;
    var<workgroup> vectors: array<vec2f, 256>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32,
            @builtin(workgroup_id) tile: vec3u) {
        let size = textureDimensions(motionOutput);
        var velocity = vec2f(0.0);
        if (all(id.xy < size)) {
            let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
            let far = uniform.motionPlanes.y;
            let near = uniform.motionPlanes.z;

            // the depth has the resolution the scene renders at, which TAA can upscale from
            let depthPixel = vec2u(uv * vec2f(textureDimensions(motionDepth)));
            let raw = textureLoad(motionDepth, depthPixel, 0).r;
            #ifdef SCENE_DEPTHMAP_LINEAR
                #ifdef SCENE_DEPTHMAP_RECIPROCAL
                    let depth = 1.0 / max(raw, 1.0 / far);
                #else
                    let depth = clamp(raw, near, far);
                #endif
                let z = far * (depth - near) / (depth * (far - near));
            #else
                let z = raw;
                let depth = near * far / (far + z * (near - far));
            #endif

            let flip = vec2f(1.0, -1.0);
            let ndc = (uv * 2.0 - 1.0) * flip;
            let prev = uniform.motionProjection * vec4f(ndc - uniform.motionJitter.xy, z, 1.0);
            if (prev.w > 0.001) {
                velocity = (prev.xy / prev.w + uniform.motionJitter.zw - ndc) * flip * 0.5 * vec2f(size);
            }

            // the motion of an object replaces the camera's where the object is the visible surface,
            // at or in front of the scene depth. Blended objects do not write the scene depth, so
            // theirs replaces it for the depth ordering of the reconstruction
            let object = textureLoad(objectMotion, vec2u(uv * vec2f(textureDimensions(objectMotion))), 0);
            var surfaceDepth = depth;
            if (object.a > 0.5 && object.z <= depth + max(0.05, depth * 0.02)) {
                velocity = object.xy * flip * 0.5 * vec2f(size);
                surfaceDepth = object.z;
            }

            velocity *= min(1.0, 128.0 / max(length(velocity), 0.001));
            textureStore(motionOutput, id.xy, vec4f(velocity, surfaceDepth, 0.0));
        }

        // the lanes outside of a partial tile still reach every barrier
        vectors[lane] = velocity;
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            workgroupBarrier();
            if (lane < stride) {
                let a = vectors[lane];
                let b = vectors[lane + stride];
                vectors[lane] = select(a, b, dot(b, b) > dot(a, a));
            }
        }
        if (lane == 0u) {
            textureStore(tileOutput, tile.xy, vec4f(vectors[0], 0.0, 0.0));
        }
    }
`;
