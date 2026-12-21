import { pcssCommon } from '../../shader-lib/wgsl/chunks/lit/frag/lighting/shadowSoft.js';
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
// The source is the hardware raster's depth atlas, or the compute raster's u32 scratch
// of one block per scheduled page (see meshlet-shadow-raster-wgsl.js).
const publishShadow = scratch => /* wgsl */ `
    ${addressing}
    uniform virtualPages: array<vec4f, ${MAX_SHADOW_REFRESHES}>;
    uniform virtualEpoch: f32;
    uniform shadowZ: vec4f;
    ${scratch ? 'var<storage, read> shadowScratch: array<u32>;' : 'var shadowDepth: texture_depth_2d;'}
    var virtualOutput: texture_storage_2d<r32float, write>;
    var<storage, read> shadowState: array<u32>;

    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let i = gid.z;
        let mask = shadowState[${R.ADMITTED_MASK}u + (i >> 5u)];
        if ((mask & (1u << (i & 31u))) == 0u) { return; }
        let page = uniform.virtualPages[i];
        let slot = u32(page.w);
        ${scratch ?
        `let z = bitcast<f32>(shadowScratch[i * ${R.TILE * R.TILE}u + gid.y * ${R.TILE}u + gid.x]);` :
        `let src = vec2u(i % ${R.GRID}u, i / ${R.GRID}u) * ${R.TILE}u + gid.xy;
        let z = textureLoad(shadowDepth, vec2i(src), 0);`}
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

const publishShadowWGSL = publishShadow(false);

const publishShadowScratchWGSL = publishShadow(true);

const virtualLookupWGSL = /* wgsl */ `
    ${addressing}
    var virtualDepth: texture_2d<uff>;
    uniform virtualRight: vec3f;
    uniform virtualUp: vec3f;
    uniform virtualSettings: vec4f;

    fn virtualSlot(tile: vec2f, l: u32) -> i32 {
        let wrapped = vec2u(vec2i(tile) & vec2i(${SHADOW_GRID - 1}));
        let id = l * ${SHADOW_PLANE}u + wrapped.y * ${SHADOW_GRID}u + wrapped.x;
        let entry = u32(textureLoad(virtualDepth, virtualTable(id), 0).x);
        if (entry == 0u) { return -1; }
        let slot = entry - 1u;
        let key = virtualKey(slot);
        // Validate both directions. A physical eviction can leave an old pointer,
        // and a rolling window can alias a different signed world coordinate.
        if (textureLoad(virtualDepth, key, 0).x != tile.x ||
            textureLoad(virtualDepth, key + vec2i(1, 0), 0).x != tile.y ||
            textureLoad(virtualDepth, key + vec2i(2, 0), 0).x != f32(id) ||
            textureLoad(virtualDepth, key + vec2i(3, 0), 0).x != uniform.virtualSettings.z) { return -1; }
        return i32(slot);
    }
`;

const virtualShadowWGSL = /* wgsl */ `
    ${virtualLookupWGSL}
    var virtualDepth_sampler: sampler;
    uniform virtualDirection: vec3f;

    #ifdef MESHLET_VIRTUAL_PCSS
        #ifndef SHADOW_KIND_PCSS
            ${pcssCommon}
        #endif
        #ifdef MESHLET_PCSS_TEMPORAL
            uniform blueNoiseJitter: vec4f;
        #endif
        uniform virtualSoftParams: vec4f;
        uniform virtualCasterBounds: vec4f;

        // Texel coordinates include the raster guard. Resolve a neighbour only when
        // a tap actually escapes that guard. A missing page contributes no weight.
        fn virtualTap(origin: vec2i, tile: vec2f, l: u32, pixel: vec2i, receiver: f32) -> vec2f {
            var address = origin + pixel;
            if (any(vec2u(pixel) >= vec2u(${R.TILE}u))) {
                let stepTile = vec2i(floor((vec2f(pixel) - ${(R.TILE - SHADOW_INTERIOR) / 2}.0) / ${SHADOW_INTERIOR}.0));
                let other = virtualSlot(tile + vec2f(stepTile) * vec2f(1.0, -1.0), l);
                if (other < 0) { return vec2f(0.0); }
                address = virtualTileOrigin(u32(other)) + pixel - stepTile * ${SHADOW_INTERIOR};
            }
            return vec2f(receiver - textureLoad(virtualDepth, address, 0).x, 1.0);
        }

        fn virtualPCSS(world: vec3f, origin: vec2i, tile: vec2f, l: u32, texel: vec2f, pitch: f32,
                       slope: vec2f, z: f32) -> f32 {
            let params = uniform.virtualSoftParams;
            let samples = max(i32(params.x), 1);
            let blockers = i32(params.y);
            // The view supplies zero jitter without TAA. Rotate independently to
            // avoid probing and filtering along the same spokes every frame.
            var seeds = vec2f(fractSinRand(pcPosition.xy));
            #ifdef MESHLET_PCSS_TEMPORAL
                seeds = fract(seeds + uniform.blueNoiseJitter.xy);
            #endif
            var disk: VogelDiskData;
            // Bound the footprint in texels. A full-world blocker search would
            // skip nearby occluders and touch many unrelated virtual pages.
            var radius = params.z / pitch;
            if (blockers > 0) {
                let bounds = uniform.virtualCasterBounds;
                let range = bounds.w;
                let search = min(radius * range, 6.0);
                // Bound the path towards the sun by the nearest box face. Expand
                // by the search disk plus the half-diagonal of a rounded texel.
                let dir = uniform.virtualDirection;
                let margin = pitch * (search + 0.71);
                let travel = (sign(dir) * world - bounds.xyz + margin) / max(abs(dir), vec3f(1e-8));
                let limit = min(travel.x, min(travel.y, travel.z));
                if (pcssPenumbra(limit, range, params.z, params.w) <= 1.5 * pitch) { return -1.0; }
                prepareDiskConstants(&disk, blockers, seeds.x);
                var sum = 0.0;
                var count = 0.0;
                for (var i = 0; i < blockers; i++) {
                    // Include the centre so thin contact shadows survive a sparse search.
                    let offset = select(generateDiskSample(&disk) * search, vec2f(0.0), i == 0);
                    let pixel = vec2i(floor(texel + offset + 0.5));
                    let receiver = z + min(dot(vec2f(pixel) - texel, slope), 0.0) * pitch;
                    let delta = virtualTap(origin, tile, l, pixel, receiver).x;
                    if (delta > 0.0) {
                        sum += delta;
                        count += 1.0;
                    }
                }
                if (count == 0.0) { return -1.0; }
                radius = pcssPenumbra(sum / count, range, params.z, params.w) / pitch;
            }

            // Use the existing subtexel tent for contact shadows.
            if (radius <= 1.5) { return -1.0; }
            radius = min(radius, 12.0);
            prepareDiskConstants(&disk, samples, seeds.y);
            var lit = 0.0;
            var weight = 0.0;
            for (var i = 0; i < samples; i++) {
                let pixel = vec2i(floor(texel + generateDiskSample(&disk) * radius + 0.5));
                let receiver = z + min(dot(vec2f(pixel) - texel, slope), 0.0) * pitch;
                let tap = virtualTap(origin, tile, l, pixel, receiver);
                lit += select(0.0, tap.y, tap.x <= 0.0);
                weight += tap.y;
            }
            return select(-1.0, lit / max(weight, 1.0), weight > 0.0);
        }
    #endif

    // A separable 1:2:1 tent with subtexel interpolation. Its four samples
    // along each axis fit the two guard texels even at a page boundary.
    fn virtualWeights(f: f32) -> vec4f {
        return vec4f(1.0 - f, 2.0 - f, 1.0 + f, f) * 0.25;
    }

    fn virtualShadow(world: vec3f, depth: f32) -> f32 {
        // Derivatives must precede divergent page lookups. Use the triangle plane,
        // since smooth vertex normals can differ sharply from the rasterised slope.
        // A visibility buffer resolve has it from the triangle itself: its quads straddle
        // triangles (see buildMeshletLitChunks).
        #ifdef MESHLET_VISBUFFER_RESOLVE
        let plane = meshletResolvePlane();
        #else
        let plane = cross(dpdx(world), dpdy(world));
        #endif
        let settings = uniform.virtualSettings;
        if (settings.w == 0.0 || depth > settings.y) { return 1.0; }
        let xy = vec2f(dot(world, uniform.virtualRight), dot(world, uniform.virtualUp));
        let level = u32(clamp(ceil(log2(depth * settings.x)), 0.0, settings.w - 1.0));
        for (var l = level; l < u32(settings.w); l++) {
            let pitch = ${SHADOW_PITCH} * f32(1u << l);
            let width = pitch * ${SHADOW_INTERIOR}.0;
            let tile = floor(xy / width);
            let slotIndex = virtualSlot(tile, l);
            if (slotIndex < 0) { continue; }
            let slot = u32(slotIndex);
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
            #ifdef MESHLET_VIRTUAL_PCSS
                let soft = virtualPCSS(world, virtualTileOrigin(slot), tile, l, texel, pitch, slope, z);
                if (soft >= 0.0) { return soft; }
            #endif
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

export { WIDTH, HEIGHT, publishShadowScratchWGSL, publishShadowWGSL, virtualLookupWGSL, virtualShadowWGSL };
