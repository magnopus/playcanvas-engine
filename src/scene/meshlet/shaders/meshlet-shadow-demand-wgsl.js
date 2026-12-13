import { SHADOW_GRID, SHADOW_INTERIOR, SHADOW_PAGES, SHADOW_PITCH, SHADOW_PLANE } from '../meshlet-shadow-cache.js';

const meshletShadowDemandWGSL = /* wgsl */ `
    var receiverDepth: texture_2d<f32>;
    var<storage, read_write> histogram: array<atomic<u32>>;
    uniform rayX: vec4f;
    uniform rayY: vec4f;
    uniform settings: vec4f;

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
            let local = tile - vec2i(floor(eye / width)) + vec2i(${SHADOW_GRID / 2});
            if (all(local >= vec2i(0)) && all(local < vec2i(${SHADOW_GRID}))) {
                let wrapped = vec2u(tile & vec2i(${SHADOW_GRID - 1}));
                return 1u + level * ${SHADOW_PLANE}u + wrapped.y * ${SHADOW_GRID}u + wrapped.x;
            }
        }
        return ${SHADOW_PAGES + 1}u;
    }

    // Combine identical requests within an 8x8 block. Hash collisions go straight to the
    // global counter so even a heavily fragmented block accounts for every pixel exactly once.
    var<workgroup> keys: array<atomic<u32>, 64>;
    var<workgroup> weights: array<atomic<u32>, 64>;

    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
        let key = page(gid.xy, textureDimensions(receiverDepth));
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
