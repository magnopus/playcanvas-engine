import { SHADOW_FOG_BIT, SHADOW_GRID, SHADOW_INTERIOR, SHADOW_PAGES, SHADOW_PITCH, SHADOW_PLANE } from '../meshlet-shadow-cache.js';

const meshletShadowDemandWGSL = /* wgsl */ `
    var receiverDepth: texture_2d<f32>;
    var<storage, read_write> histogram: array<atomic<u32>>;
    uniform rayX: vec4f;
    uniform rayY: vec4f;
    uniform settings: vec4f;
    uniform fogParams: vec4f; // distance, level, inverse projection scales

    fn tileIndex(tile: vec2i, eye: vec2f, width: f32, level: u32) -> u32 {
        let local = tile - vec2i(floor(eye / width)) + vec2i(${SHADOW_GRID / 2});
        if (any(local < vec2i(0)) || any(local >= vec2i(${SHADOW_GRID}))) { return ${SHADOW_PAGES}u; }
        let wrapped = vec2u(tile & vec2i(${SHADOW_GRID - 1}));
        return level * ${SHADOW_PLANE}u + wrapped.y * ${SHADOW_GRID}u + wrapped.x;
    }

    // Stratify 32 depths across a 16x16 block, including clear-depth pixels. The high bit
    // keeps duplicate volume hits independent of the surface pixel count and dispatch order.
    fn markFog(pixel: vec2u, size: vec2u, lane: u32) {
        let uv = (vec2f(pixel) + 0.5) / vec2f(size);
        let ndc = vec3f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0);
        let ray = vec2f(dot(uniform.rayX.xyz, ndc), dot(uniform.rayY.xyz, ndc));
        let eye = vec2f(uniform.rayX.w, uniform.rayY.w);
        let projected = uniform.fogParams.x / length(vec3f(ndc.xy * uniform.fogParams.zw, 1.0));
        let reciprocal = textureLoad(receiverDepth, vec2i(pixel), 0).x;
        let limit = min(projected, 1.0 / max(reciprocal, 1e-12));
        let level = u32(uniform.fogParams.y);
        let width = ${SHADOW_INTERIOR * SHADOW_PITCH} * f32(1u << level);
        let tile = vec2i(floor((eye + ray * limit * (f32(lane) / 31.0)) / width));
        let id = tileIndex(tile, eye, width, level);
        if (id < ${SHADOW_PAGES}u) {
            atomicOr(&histogram[id], ${SHADOW_FOG_BIT}u);
        }
    }

    // Each ray stores coefficients for NDC x, y, constant and the projected eye position.
    fn page(pixel: vec2u, size: vec2u) -> u32 {
        if (any(pixel >= size)) { return 0u; }
        let reciprocal = textureLoad(receiverDepth, vec2i(pixel), 0).x;
        if (reciprocal <= uniform.settings.w) { return 0u; }
        let depth = 1.0 / reciprocal;
        if (depth > uniform.settings.y) { return 0u; }
        let uv = (vec2f(pixel) + 0.5) / vec2f(size);
        let ndc = vec3f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0);
        let eye = vec2f(uniform.rayX.w, uniform.rayY.w);
        let light = eye + depth * vec2f(dot(uniform.rayX.xyz, ndc), dot(uniform.rayY.xyz, ndc));
        var level = u32(clamp(ceil(log2(depth * uniform.settings.x)), 0.0, uniform.settings.z - 1.0));
        // At high output resolutions the preferred pitch may place the receiver outside the window.
        for (; level < u32(uniform.settings.z); level++) {
            let width = ${SHADOW_INTERIOR * SHADOW_PITCH} * f32(1u << level);
            let tile = vec2i(floor(light / width));
            let id = tileIndex(tile, eye, width, level);
            if (id < ${SHADOW_PAGES}u) { return 1u + id; }
        }
        return ${SHADOW_PAGES + 1}u;
    }

    // Combine identical requests within an 8x8 block. Hash collisions go straight to the
    // global counter so even a heavily fragmented block accounts for every pixel exactly once.
    var<workgroup> keys: array<atomic<u32>, 64>;
    var<workgroup> weights: array<atomic<u32>, 64>;

    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
        let size = textureDimensions(receiverDepth);
        if (uniform.fogParams.x > 0.0 && lane < 32u && ((gid.x | gid.y) & 8u) == 0u && all(gid.xy < size)) {
            markFog(gid.xy, size, lane);
        }
        let key = page(gid.xy, size);
        let slot = (key ^ (key >> 5u) ^ (key >> 10u)) & 63u;
        atomicMax(&keys[slot], key);
        workgroupBarrier();
        if (key != 0u) {
            if (atomicLoad(&keys[slot]) == key) {
                atomicAdd(&weights[slot], 1u);
            } else {
                atomicAdd(&histogram[key - 1u], 1u);
            }
        }
        workgroupBarrier();
        let count = atomicLoad(&weights[lane]);
        if (count > 0u) {
            atomicAdd(&histogram[atomicLoad(&keys[lane]) - 1u], count);
        }
    }
`;

export { meshletShadowDemandWGSL };
