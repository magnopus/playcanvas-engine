import { SHADOW_RASTER as R } from '../constants.js';
import { SHADOW_GRID, SHADOW_INTERIOR, SHADOW_PAGES, SHADOW_PITCH, SHADOW_PLANE } from '../meshlet-shadow-cache.js';
import { MAX_SHADOW_REFRESHES } from './meshlet-shadow-probe-wgsl.js';

// Use one sampled texture for the atlas, reverse slot keys and page table. The first
// 22 rows of tiles can hold 512 slots. Metadata follows the physical slots.
const COLUMNS = 24;
const WIDTH = COLUMNS * R.TILE;
const KEYS = Math.ceil(R.MAX_SLOTS / COLUMNS) * R.TILE;
const HEIGHT = KEYS + 1 + Math.ceil(SHADOW_PAGES / WIDTH);

const addressing = /* wgsl */ `
    fn virtualTileOrigin(slot: u32) -> vec2i {
        return vec2i(vec2u(slot % ${COLUMNS}u, slot / ${COLUMNS}u) * ${R.TILE}u);
    }

    fn virtualTable(id: u32) -> vec2i {
        return vec2i(i32(id % ${WIDTH}u), ${KEYS + 1} + i32(id / ${WIDTH}u));
    }

    fn virtualKey(slot: u32) -> vec2i {
        return vec2i(i32(slot * 4u), ${KEYS});
    }
`;

// Dispatch only after the final world's draw. The following lighting pass sees either
// all of the depth and metadata writes or none. Failed pages never publish a mapping.
const publishShadowWGSL = /* wgsl */ `
    ${addressing}
    uniform virtualPages: array<vec4f, ${MAX_SHADOW_REFRESHES}>;
    uniform virtualEpoch: f32;
    uniform shadowZ: vec4f;
    var shadowDepth: texture_depth_2d;
    var virtualOutput: texture_storage_2d<r32float, write>;
    var<storage, read> shadowState: array<u32>;

    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let i = gid.z;
        let mask = shadowState[${R.ADMITTED_MASK}u + (i >> 5u)];
        if ((mask & (1u << (i & 31u))) == 0u) { return; }
        let page = uniform.virtualPages[i];
        let slot = u32(page.w);
        let src = vec2u(i % ${R.GRID}u, i / ${R.GRID}u) * ${R.TILE}u + gid.xy;
        let z = textureLoad(shadowDepth, vec2i(src), 0);
        // Retain depth in light-space metres. Each batch can fit different world bounds.
        let meters = (z - uniform.shadowZ.w) / length(uniform.shadowZ.xyz);
        textureStore(virtualOutput, virtualTileOrigin(slot) + vec2i(gid.xy), vec4f(select(meters, 1e30, z == 1.0)));
        if (all(gid.xy == vec2u(0u))) {
            let key = virtualKey(slot);
            textureStore(virtualOutput, key, vec4f(page.x));
            textureStore(virtualOutput, key + vec2i(1, 0), vec4f(page.y));
            textureStore(virtualOutput, key + vec2i(2, 0), vec4f(page.z));
            textureStore(virtualOutput, key + vec2i(3, 0), vec4f(uniform.virtualEpoch));
            textureStore(virtualOutput, virtualTable(u32(page.z)), vec4f(page.w + 1.0));
        }
    }
`;

const virtualShadowWGSL = /* wgsl */ `
    ${addressing}
    var virtualDepth: texture_2d<uff>;
    var virtualDepth_sampler: sampler;
    uniform virtualRight: vec3f;
    uniform virtualUp: vec3f;
    uniform virtualDirection: vec3f;
    uniform virtualSettings: vec4f;

    // A separable 1:2:1 tent with subtexel interpolation. Its four samples
    // along each axis fit the two guard texels even at a page boundary.
    fn virtualWeights(f: f32) -> vec4f {
        return vec4f(1.0 - f, 2.0 - f, 1.0 + f, f) * 0.25;
    }

    fn virtualShadow(world: vec3f, depth: f32) -> f32 {
        // Derivatives must precede divergent page lookups. Use the triangle plane,
        // since smooth vertex normals can differ sharply from the rasterised slope.
        let plane = cross(dpdx(world), dpdy(world));
        let settings = uniform.virtualSettings;
        if (settings.w == 0.0 || depth > settings.y) { return 1.0; }
        let xy = vec2f(dot(world, uniform.virtualRight), dot(world, uniform.virtualUp));
        let level = u32(clamp(ceil(log2(depth * settings.x)), 0.0, settings.w - 1.0));
        for (var l = level; l < u32(settings.w); l++) {
            let pitch = ${SHADOW_PITCH} * f32(1u << l);
            let width = pitch * ${SHADOW_INTERIOR}.0;
            let tile = floor(xy / width);
            let wrapped = vec2u(vec2i(tile) & vec2i(${SHADOW_GRID - 1}));
            let id = l * ${SHADOW_PLANE}u + wrapped.y * ${SHADOW_GRID}u + wrapped.x;
            let entry = u32(textureLoad(virtualDepth, virtualTable(id), 0).x);
            if (entry == 0u) { continue; }
            let slot = entry - 1u;
            let key = virtualKey(slot);
            // Validate both directions. A physical eviction can leave an old pointer,
            // and a rolling window can alias a different signed world coordinate.
            if (textureLoad(virtualDepth, key, 0).x != tile.x ||
                textureLoad(virtualDepth, key + vec2i(1, 0), 0).x != tile.y ||
                textureLoad(virtualDepth, key + vec2i(2, 0), 0).x != f32(id) ||
                textureLoad(virtualDepth, key + vec2i(3, 0), 0).x != settings.z) { continue; }
            let center = (tile + 0.5) * width;
            let texel = (xy - center) * vec2f(1.0, -1.0) / pitch + ${R.TILE / 2 - 0.5};
            let base = virtualTileOrigin(slot) + vec2i(clamp(floor(texel), vec2f(1.0), vec2f(${R.TILE - 3}.0)));
            let f = fract(texel);
            let wx = virtualWeights(f.x);
            let wy = virtualWeights(f.y);
            // Solve dot(plane, deltaWorld) = 0 for each tap's light-space depth.
            // Atlas Y runs downwards. Limit extrapolation across silhouettes.
            let nz = dot(plane, uniform.virtualDirection);
            let slope = vec2f(-dot(plane, uniform.virtualRight), dot(plane, uniform.virtualUp)) *
                sign(nz) / max(abs(nz), max(0.05 * length(plane), 1e-12));
            // On retreat the camera can simplify before the cached caster does.
            // Account for the receiver's own error as well as the caster offset.
            let z = dot(world, uniform.virtualDirection) - meshletReceiverError() - 0.65 * pitch;
            // A gather centred on the corner between four texels returns them
            // bottom-left first, then counterclockwise in texture coordinates.
            let invSize = 1.0 / vec2f(textureDimensions(virtualDepth));
            var visibility = 0.0;
            for (var y = 0; y < 4; y += 2) {
                for (var x = 0; x < 4; x += 2) {
                    let block = vec2i(x, y);
                    let uv = vec2f(base + block) * invSize;
                    let depths = textureGather(0, virtualDepth, virtualDepth_sampler, uv).wzxy;
                    let dz = dot(vec2f(block) - 1.0 - f, slope);
                    let offsets = dz + vec4f(0.0, slope.x, slope.y, slope.x + slope.y);
                    let weights = vec4f(wx[x], wx[x + 1], wx[x], wx[x + 1]) * vec4f(wy[y], wy[y], wy[y + 1], wy[y + 1]);
                    let lit = z + min(offsets, vec4f(0.0)) * pitch <= depths;
                    visibility += dot(weights, select(vec4f(0.0), vec4f(1.0), lit));
                }
            }
            return visibility;
        }
        return 1.0;
    }
`;

export { WIDTH, HEIGHT, publishShadowWGSL, virtualShadowWGSL };
