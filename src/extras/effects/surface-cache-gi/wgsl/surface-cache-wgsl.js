import {
    SC_DEFRAG_WINDOW, SC_LIGHT_RAYS, SC_MATERIAL_SIZE, SC_MATERIAL_TWO_SIDED, SC_MAX_DIRECTIONAL, SC_MAX_PUNCTUAL,
    SC_PROBE_RAYS
} from '../constants.js';
import {
    allocateWGSL, depthWGSL, emissiveWGSL, gridWGSL, lookupWGSL, mathWGSL, patchStructWGSL, patchesWGSL, skyWGSL, traceWGSL, viewWGSL
} from './surface-cache-common-wgsl.js';

// The compute passes of the surface cache, in the order they run each frame:
//
// - lamp probe: measures how much light leaves the lamps, when the scene changed.
// - ring: moves the tail of the ring past the patches which are gone, and writes the arguments of the
//   passes over the patches. Runs again each time the ring changed.
// - evict: removes the patches no longer in demand.
// - defragment: moves the gaps toward the tail of the ring.
// - allocate: creates the patches of the surfaces the camera sees, and picks the ray origins.
// - select: lists the patches to trace rays from.
// - lights: traces light rays from the punctual lights.
// - estimate: traces rays from the patches, and accumulates the light they bring back.
// - filter: blends the patches with their neighbors.
// - screen: gathers the patches around each pixel, at a low resolution.
// - denoise: an a-trous filter over the screen.

/**
 * Copies the maps of a material to a layer of the pool.
 *
 * @ignore
 */
export const materialPoolWGSL = /* wgsl */`
var scSource: texture_2d<f32>;
var scSourceSampler: sampler;
var scSourceOpacity: texture_2d<f32>;
var scSourceOpacitySampler: sampler;
var scMaps: texture_storage_2d_array<rgba8unorm, write>;
// x = the layer, y = the mip level to read, z = the channel of the opacity or -1, w = 1 when the
// colors are in gamma space
uniform scCopy: vec4f;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    var sum = vec4f(0.0);
    for (var i = 0u; i < 16u; i++) {
        let offset = (vec2f(vec2u(i & 3u, i >> 2u)) + 0.5) * 0.25;
        let uv = (vec2f(id.xy) + offset) / ${SC_MATERIAL_SIZE}.0;
        var color = textureSampleLevel(scSource, scSourceSampler, uv, uniform.scCopy.y).rgb;
        if (uniform.scCopy.w > 0.5) {
            color = pow(color, vec3f(2.2));
        }
        var opacity = 1.0;
        if (uniform.scCopy.z > -0.5) {
            opacity = textureSampleLevel(scSourceOpacity, scSourceOpacitySampler, uv, uniform.scCopy.y)[u32(uniform.scCopy.z)];
        }
        sum += vec4f(color, opacity);
    }
    sum /= 16.0;
    textureStore(scMaps, id.xy, u32(uniform.scCopy.x), vec4f(sqrt(saturate(sum.rgb)), sum.a));
}
`;

export const ringWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(false)}
var<storage, read_write> scRing: array<u32>;
// x = 1 for the first time in a frame
uniform scRingPass: vec4f;
var<storage, read_write> scArguments: array<u32>;
var<storage, read_write> scSelected: array<u32>;
var<storage, read_write> scSelectedArguments: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let head = scRing[0];
    var tail = scRing[1];
    for (var i = 0u; i < 4096u && tail != head; i++) {
        if (scPatches[tail & scRingMask()].cell != SC_INACTIVE) {
            break;
        }
        tail++;
    }
    scRing[1] = tail;
    scRing[2] = tail;
    if (uniform.scRingPass.x > 0.5) {
        scRing[4] = scRing[5];
        scRing[5] = 0u;
    }
    scRing[3] = head;

    // the passes over the patches
    scArguments[0] = (head - tail + 63u) / 64u;
    scArguments[1] = 1u;
    scArguments[2] = 1u;

    // The defragmentation, one window more for the shift of the windows. The more gaps there are, the more of
    // them a pass removes, so they are left alone until there are many, or little space is left
    let start = tail & ~(${SC_DEFRAG_WINDOW}u - 1u);
    let length = head - tail;
    let scarce = length > (scRingMask() + 1u) / 16u * 13u;
    let gaps = length > scRing[4] + length / select(4u, 16u, scarce);
    scArguments[3] = select(0u, (head - start + ${SC_DEFRAG_WINDOW}u - 1u) / ${SC_DEFRAG_WINDOW}u + 1u, gaps);
    scArguments[4] = 1u;
    scArguments[5] = 1u;

    // the selected patches, which the pass selecting them counts
    scSelected[0] = 0u;
    scSelectedArguments[0] = 0u;
    scSelectedArguments[1] = 1u;
    scSelectedArguments[2] = 1u;
}
`;

export const evictWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true)}
var<storage, read_write> scRing: array<atomic<u32>>;
var<storage, read_write> scLookup: array<u32>;
// x = the frames a patch stays without being in demand
uniform scEvict: vec4f;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let first = atomicLoad(&scRing[2]);
    if (id.x >= atomicLoad(&scRing[3]) - first) {
        return;
    }
    let slot = (first + id.x) & scRingMask();
    let cell = scPatches[slot].cell;
    if (cell == SC_INACTIVE) {
        return;
    }

    // Patches leave sooner as the buffer fills up. Gaps do not count, as the defragmentation is about to
    // remove them
    let free = 1.0 - f32(atomicLoad(&scRing[4])) / f32(scRingMask() + 1u);
    let age = uniform.scEvict.x * saturate(free * 2.0) + 2.0;
    let cascade = scVirtualCascade(cell);
    if (f32(scFrame() - scPatches[slot].demand) > age || !scCellInside(scCell(scPatches[slot].position, cascade), cascade)) {
        scPatches[slot].cell = SC_INACTIVE;
        scLookup[cell] = SC_NULL;
    } else {
        atomicAdd(&scRing[5], 1u);
    }
}
`;

/**
 * Sorts the slots of windows of the ring: gaps toward the tail, patches toward the head. The windows
 * move by half their size every other frame, so gaps travel from window to window until they reach the
 * tail, which then moves past them.
 *
 * @ignore
 */
export const defragmentWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true)}
var<storage, read> scRing: array<u32>;
var<storage, read_write> scLookup: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let window = ${SC_DEFRAG_WINDOW};
    let tail = scRing[2];
    let count = i32(scRing[3] - tail);

    // relative to the tail, which keeps the comparisons right when the counters overflow
    let start = i32(id.x) * window - i32(tail & u32(window - 1)) - i32(scFrame() & 1u) * (window / 2);
    var low = max(start, 0);
    var high = min(start + window, count) - 1;
    loop {
        while (low < high && scPatches[(tail + u32(low)) & scRingMask()].cell == SC_INACTIVE) {
            low++;
        }
        while (low < high && scPatches[(tail + u32(high)) & scRingMask()].cell != SC_INACTIVE) {
            high--;
        }
        if (low >= high) {
            break;
        }
        let source = (tail + u32(low)) & scRingMask();
        let destination = (tail + u32(high)) & scRingMask();
        scPatches[destination] = scPatches[source];
        scPatches[source].cell = SC_INACTIVE;
        scLookup[scPatches[destination].cell] = destination + 1u;
    }
}
`;

export const allocatePassWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true, true)}
${lookupWGSL(true)}
${allocateWGSL}
${viewWGSL}
${depthWGSL}

// x = the size of a block of pixels, yz = the number of blocks
uniform scScreenSize: vec4f;

// Element i of a pseudorandom permutation of 0..length (Kensler 2013).
fn scPermute(index: u32, length: u32, seed: u32) -> u32 {
    var w = length - 1u;
    w |= w >> 1u;
    w |= w >> 2u;
    w |= w >> 4u;
    w |= w >> 8u;
    w |= w >> 16u;
    var i = index;
    for (var k = 0u; k < 64u; k++) {
        i ^= seed;
        i *= 0xe170893du;
        i ^= seed >> 16u;
        i ^= (i & w) >> 4u;
        i ^= seed >> 8u;
        i *= 0x0929eb3fu;
        i ^= seed >> 23u;
        i ^= (i & w) >> 1u;
        i *= 1u | (seed >> 27u);
        i *= 0x6935fa69u;
        i ^= (i & w) >> 11u;
        i *= 0x74dcb303u;
        i ^= (i & w) >> 2u;
        i *= 0x9e501cc3u;
        i ^= (i & w) >> 2u;
        i *= 0xc860a3dfu;
        i &= w;
        i ^= i >> 5u;
        if (i < length) {
            break;
        }
    }
    return (i + seed) % length;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // a pixel out of every few blocks, as the smallest patches are far larger
    let size = (vec2u(uniform.scScreenSize.yz) + 1u) / 2u;
    let blockSize = uniform.scScreenSize.x * 2.0;
    if (any(id.xy >= size)) {
        return;
    }

    // Many pixels see the same patch, and the first of them to run gives it its ray origin. Which run
    // first is up to the GPU, typically the ones at the top, so each thread takes the place of another,
    // at random, for the origins to cover the patch.
    let seed = scHash(scFrame());
    let index = scPermute(id.y * size.x + id.x, size.x * size.y, seed);
    let block = vec2u(index % size.x, index / size.x);

    scRandomState = scHash(index ^ scHash(seed));
    let offset = vec2f(scRandom(), scRandom()) * blockSize;
    let pixel = min(vec2i(vec2f(block) * blockSize + offset), vec2i(textureDimensions(scDepth)) - 1);
    let z = scDepthAt(pixel);
    if (!scDepthIsSurface(z)) {
        return;
    }
    let position = scPixelPosition(pixel, z);
    let normal = scPixelNormal(pixel, z, position);
    let cascade = scCascade(position, scRandom());
    // the normal is not a number next to the edges of the depth
    if (cascade < 0 || !(dot(normal, normal) > 0.5)) {
        return;
    }

    let cell = scVirtual(position, normal, cascade);
    let slot = atomicLoad(&scLookup[cell]);
    if (slot == SC_NULL) {
        scAllocate(cell, cascade, position, normal, scFrame());
    } else if (slot != SC_PENDING) {
        if (atomicExchange(&scPatches[slot - 1u].demand, scFrame()) != scFrame()) {
            scPatches[slot - 1u].position = position;
            scPatches[slot - 1u].normal = scPackNormal(normal);
            scPatches[slot - 1u].seen = scFrame();
        }
    }
}
`;

/**
 * Lists the patches to trace rays from this frame. A list keeps the threads of the estimate pass busy,
 * where skipping patches there would leave most of them waiting for the few which trace.
 *
 * @ignore
 */
export const selectWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(false)}
var<storage, read> scRing: array<u32>;
// [0] = the number of slots which follow
var<storage, read_write> scSelected: array<atomic<u32>>;
// the arguments of the passes over them, apart from those the dispatch of this pass reads
var<storage, read_write> scSelectedArguments: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= scRing[3] - scRing[2]) {
        return;
    }
    let slot = (scRing[2] + id.x) & scRingMask();
    let cell = scPatches[slot].cell;
    if (cell == SC_INACTIVE) {
        return;
    }
    if ((scFrame() + scHash(cell)) % scInterval(scPatches[slot].count, scIsSeen(scPatches[slot].seen)) != 0u) {
        return;
    }
    let index = atomicAdd(&scSelected[0], 1u);
    atomicStore(&scSelected[index + 1u], slot);
    if ((index & 63u) == 0u) {
        atomicAdd(&scSelectedArguments[0], 1u);
    }
}
`;

/**
 * Counts the rays from the emissive triangles which leave the surroundings of the lamp, see
 * SurfaceCacheLampProbe.
 *
 * @ignore
 */
export const lampProbeWGSL = /* wgsl */`
${mathWGSL}
${traceWGSL(true)}
// x = the first triangle, y = the number of triangles, z = the length of the rays
uniform scProbe: vec4f;
var<storage, read_write> scOpenness: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    scThread = thread;
    let triangle = u32(uniform.scProbe.x) + id.x;
    if (triangle >= u32(uniform.scProbe.y)) {
        return;
    }
    let o = u32(uniform.scWorldLayout.w) + triangle * 4u;
    let corner = bitcast<vec3f>(scWorld[o].xyz);
    let e1 = bitcast<vec3f>(scWorld[o + 1u].xyz);
    let e2 = bitcast<vec3f>(scWorld[o + 2u].xyz);
    let twoSided = (u32(scGetMaterial(scWorld[o + 3u].y).flags) & ${SC_MATERIAL_TWO_SIDED}u) != 0u;
    let area = cross(e1, e2);
    let front = area / max(length(area), 1e-20);

    var open = 0u;
    for (var i = 0u; i < ${SC_PROBE_RAYS}u; i++) {
        let normal = select(front, -front, twoSided && (i & 1u) != 0u);
        let tangent = scTangent(normal);
        let p = scSequence(i, scHash(triangle));
        let r = sqrt(p.x);
        let position = corner + e1 * (r * (1.0 - p.y)) + e2 * (r * p.y);

        // over the hemisphere, by the cosine
        let u = scSequence(i, scHash(triangle ^ 0x5bd1e995u));
        let sine = sqrt(u.x);
        let phi = u.y * 2.0 * SC_PI;
        let direction = tangent * (cos(phi) * sine) + cross(normal, tangent) * (sin(phi) * sine) + normal * sqrt(1.0 - u.x);
        if (scVisible(position + direction * (uniform.scProbe.z * 1e-3), direction, uniform.scProbe.z)) {
            open++;
        }
    }
    scOpenness[triangle] = open;
}
`;

const LIGHT_SAMPLE = /* wgsl */`
struct ScLightSample {
    position: vec3f,
    normal: u32,
    // the light the surface reflects, multiplied by the area the sample stands for
    light: vec3f
}
`;

/**
 * Traces rays from the punctual lights, and stores the surfaces they light. The patches then trace
 * rays to those, so that the light of a narrow spot light is found however small the area it lights.
 *
 * The light a patch receives is an integral over the directions at the patch. The Jacobian
 * cos / distance^2 turns it into one over the area of the surfaces, and its inverse at the light into
 * one over the directions of the light, which is what is sampled here.
 *
 * @ignore
 */
export const lightsWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${traceWGSL(true)}
${LIGHT_SAMPLE}
var<storage, read_write> scLightSamples: array<ScLightSample>;

// for each light, [0] = xyz the position, w = the range; [1] = xyz the color, w = 1 for the inverse
// squared falloff; [2] = xyz the direction, w = the cosine of the outer angle, or -1 for an omni light;
// [3] = x the cosine of the inner angle
uniform scPunctual: array<vec4f, ${SC_MAX_PUNCTUAL * 4}>;
// x = the number of lights
uniform scPunctualCount: vec4f;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    scThread = thread;
    let lights = u32(uniform.scPunctualCount.x);
    let rays = ${SC_LIGHT_RAYS}u;
    scLightSamples[id.x].light = vec3f(0.0);

    let light = id.x % lights;
    let ray = id.x / lights;
    let raysPerLight = (rays - light + lights - 1u) / lights;
    let l0 = uniform.scPunctual[light * 4u];
    let l1 = uniform.scPunctual[light * 4u + 1u];
    let l2 = uniform.scPunctual[light * 4u + 2u];
    let l3 = uniform.scPunctual[light * 4u + 3u];

    // uniform over the cone, which for an omni light is the sphere
    let u = scSequence(scFrame() * raysPerLight + ray, scHash(light + 1u));
    let cosine = mix(1.0, l2.w, u.x);
    let sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    let phi = u.y * 2.0 * SC_PI;
    let tangent = scTangent(l2.xyz);
    let direction = tangent * (cos(phi) * sine) + cross(l2.xyz, tangent) * (sin(phi) * sine) + l2.xyz * cosine;

    let hit = scTrace(l0.xyz, direction, l0.w, false);
    if (hit.instance == SC_NO_HIT) {
        return;
    }
    let surface = scGetSurface(hit, l0.xyz, direction);
    if (surface.black) {
        return;
    }

    // the falloffs of the lit shaders
    let d2 = hit.t * hit.t;
    var falloff = max(1.0 - hit.t / l0.w, 0.0);
    if (l1.w > 0.5) {
        let window = saturate(1.0 - pow(d2 / (l0.w * l0.w), 2.0));
        falloff = 16.0 / (d2 + 1.0) * window * window;
    }
    if (l2.w > -1.0) {
        falloff *= smoothstep(l2.w, l3.x, cosine);
    }

    let solidAngle = 2.0 * SC_PI * (1.0 - l2.w);
    scLightSamples[id.x].position = surface.position;
    scLightSamples[id.x].normal = pack2x16snorm(scOctEncode(surface.normal));
    scLightSamples[id.x].light = surface.albedo * l1.rgb * (falloff * d2 * solidAngle / f32(raysPerLight));
}
`;

export const estimateWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true, true)}
${lookupWGSL(true)}
${allocateWGSL}
${traceWGSL(true)}
${emissiveWGSL}
${skyWGSL}
${LIGHT_SAMPLE}
var<storage, read> scLightSamples: array<ScLightSample>;
var<storage, read> scSelected: array<u32>;

// x = the rays of each patch, y = the frames of history, z = the largest luminance of a ray,
// w = 1 to allocate patches where the rays hit
uniform scEstimate: vec4f;
// x = the number of directional lights, y = 1 when there are light samples, z = the scale of the light
// the surfaces bounce
uniform scEstimateLights: vec4f;
// for each directional light, [0] = xyz the direction to it, [1] = xyz its color
uniform scDirectional: array<vec4f, ${SC_MAX_DIRECTIONAL * 2}>;

// The light gathered so far, as the coefficients scEvaluate takes. The light of a direction, over the
// solid angle it stands for, is projected onto the spherical harmonics, and convolved with the cosine
// lobe (Ramamoorthi and Hanrahan 2001).
var<private> scLight: array<vec4f, 3>;

// limits the light of a sample to what a ray over the hemisphere may bring
fn scLimit(light: vec3f) -> vec3f {
    let limit = uniform.scEstimate.z * (2.0 * SC_PI) / uniform.scEstimate.x;
    return light * min(limit / max(scLuminance(light), 1e-6), 1.0);
}

fn scAddLight(value: vec3f, direction: vec3f) {
    let basis = vec4f(1.0 / (4.0 * SC_PI), direction / (2.0 * SC_PI));
    scLight[0] += value.r * basis;
    scLight[1] += value.g * basis;
    scLight[2] += value.b * basis;
}

// What the cache holds of the light at a surface: its irradiance, and how much of the first two directional
// lights reaches it, negative when not known. A surface without a patch is taken to receive as much light as the
// patch whose ray hit it, as it would otherwise reflect none.
struct ScCached {
    light: vec3f,
    visibility: vec2f
}

fn scGetCached(surface: ScSurface, seen: bool, fallback: vec3f) -> ScCached {
    var cached = ScCached(fallback, vec2f(-1.0));
    let cascade = scCascade(surface.position, 0.0);
    if (cascade < 0) {
        return cached;
    }
    // the patches the camera sees keep the patches their rays hit alive, and create them. Those do not in
    // turn, or the patches would spread over the whole scene
    if (seen && uniform.scEstimate.w > 0.5) {
        let cell = scVirtual(surface.position, surface.normal, cascade);
        let slot = atomicLoad(&scLookup[cell]);
        if (slot == SC_NULL) {
            scAllocate(cell, cascade, surface.position, surface.normal, 0u);
        } else if (slot != SC_PENDING) {
            atomicStore(&scPatches[slot - 1u].demand, scFrame());
        }
    }
    let slot = scFindCoarse(surface.position, surface.normal, cascade);
    if (slot != 0u) {
        cached.light = scEvaluate(scPatches[slot - 1u].filtered, surface.normal) * uniform.scEstimateLights.z;
        cached.visibility = scPatches[slot - 1u].stats.zw;
    }
    return cached;
}

// the candidates picked from the light samples
const SC_CANDIDATES = 8u;

// What a light sample adds to the light of a patch: the light and its direction, with the cosine at the
// sample and the distance taken into account.
struct ScContribution {
    light: vec3f,
    direction: vec3f,
    distance: f32
}

fn scContribution(index: u32, origin: vec3f, normal: vec3f, size: f32) -> ScContribution {
    let toSample = scLightSamples[index].position - origin;
    let d2 = max(dot(toSample, toSample), 1e-8);
    let distance = sqrt(d2);
    let direction = toSample / distance;
    if (dot(direction, normal) <= 0.0) {
        return ScContribution(vec3f(0.0), direction, distance);
    }
    let facing = max(-dot(direction, scOctDecode(unpack2x16snorm(scLightSamples[index].normal))), 0.0);
    return ScContribution(scLightSamples[index].light * (facing / max(d2, size * size)), direction, distance);
}

// Samples the light of the punctual lights the surfaces reflect: out of a few light samples, picks the one
// which matters most by resampled importance sampling. Its shadow is left out.
fn scSampleReflected(origin: vec3f, normal: vec3f, size: f32) -> ScContribution {
    var picked = ScContribution(vec3f(0.0), normal, 0.0);
    var pickedLuminance = 0.0;
    var total = 0.0;
    for (var i = 0u; i < SC_CANDIDATES; i++) {
        let index = min(u32(scRandom() * ${SC_LIGHT_RAYS}.0), ${SC_LIGHT_RAYS - 1}u);
        let contribution = scContribution(index, origin, normal, size);
        let luminance = scLuminance(contribution.light);
        total += luminance;
        if (luminance > 0.0 && scRandom() * total < luminance) {
            picked = contribution;
            pickedLuminance = luminance;
        }
    }
    picked.light = scLimit(picked.light * (total * ${SC_LIGHT_RAYS}.0 / f32(SC_CANDIDATES) / max(pickedLuminance, 1e-20)));

    // the samples lie on the surfaces, which cast no shadow on them
    picked.distance -= scCellSize(0) * 0.02;
    return picked;
}

// what the ray a patch traces is for, in the order they are traced
const SC_STAGE_START = 0;
// the light from a direction
const SC_STAGE_GATHER = 1;
// whether a directional light reaches the surface that ray found
const SC_STAGE_SHADOW = 2;
// whether the sample of the lamps reaches the patch
const SC_STAGE_LAMP = 3;
// whether a directional light reaches the patch
const SC_STAGE_VISIBILITY = 4;

// The steps the rays take before the threads which are done with theirs continue.
const SC_STEPS = 24u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    scThread = thread;
    if (id.x >= scSelected[0]) {
        return;
    }
    let slot = scSelected[id.x + 1u];
    let cell = scPatches[slot].cell;
    let normal = scUnpackNormal(scPatches[slot].normal);
    let size = scCellSize(scVirtualCascade(cell));
    let origin = scPatches[slot].position + normal * (size * 0.02);
    let seen = scIsSeen(scPatches[slot].seen);
    let seed = scHash(cell);
    scRandomState = scHash(seed ^ scHash(scFrame()));

    let rays = u32(uniform.scEstimate.x);
    let lights = i32(uniform.scEstimateLights.x);
    let tangent = scTangent(normal);
    let bitangent = cross(normal, tangent);
    let fallback = scEvaluate(scPatches[slot].filtered, normal) * uniform.scEstimateLights.z;
    // the times the patch had its turn, so far
    let turn = (scFrame() + seed) / scInterval(scPatches[slot].count, seen);

    // The lamps and the light samples. The picks of the lamps are spread evenly over the frames, so each lamp
    // gets its share of them, which leaves little noise to their light, so it is not limited. A single ray
    // goes to one of the two, by the light they bring
    var sample = ScEmissiveSample(vec3f(0.0), normal, 0.0);
    if (uniform.scWorldEmissive.x > 0.5) {
        let pick = f32((scHash(seed) + turn * 2654435769u) >> 8u) / 16777216.0;
        sample = scSampleEmissive(origin, normal, pick, f32(rays));
    }
    if (uniform.scEstimateLights.y > 0.5) {
        let reflected = scSampleReflected(origin, normal, size * 0.5);
        let share = scLuminance(sample.light);
        let total = share + scLuminance(reflected.light);
        if (scRandom() * total >= share) {
            sample = ScEmissiveSample(reflected.light, reflected.direction, reflected.distance);
        }
        sample.light *= total / max(scLuminance(sample.light), 1e-20);
    }

    // Patches the camera does not see are updated less often, and their noise averages out over the rays
    // hitting them, so they keep a shorter history. The light of later bounces builds up sooner for it
    var count = min(scPatches[slot].count + 1.0, select(min(uniform.scEstimate.y, SC_UNSEEN_HISTORY), uniform.scEstimate.y, seen));
    var stats = scPatches[slot].stats;
    // The shadows of the directional lights move slower than the light converges, so the patches the
    // camera sees skip most of these rays. The others are updated rarely enough as it is
    let updateVisibility = !seen || count < 8.0 || scRandom() < 0.25;
    let visibilityRate = max(1.0 / count, 0.25);

    // All the rays of the patch, one after the other. The threads of a group run in lockstep, so if each kind
    // of ray had its own loop, all threads would wait for the longest ray of each. Here a thread continues
    // with its next ray while others are still on their last one
    var ray: ScRay;
    ray.done = true;
    var stage = SC_STAGE_START;
    var gathered = 0u;
    var index = 0;
    var direction = vec3f(0.0);
    var surface: ScSurface;
    var cached: ScCached;
    loop {
        if (ray.done) {
            // what the ray brought
            let missed = ray.hit.instance == SC_NO_HIT;
            if (stage == SC_STAGE_GATHER) {
                index = lights;
                surface.albedo = vec3f(0.0);
                surface.emissive = vec3f(0.0);
                if (missed) {
                    surface.emissive = scSkyLight(direction);
                } else {
                    surface = scGetSurface(ray.hit, origin, direction);
                    if (!surface.black) {
                        surface.emissive *= 1.0 - scEmissiveWeight(f32(rays), ray.hit.t * ray.hit.t, -dot(surface.normal, direction), surface.lampArea);
                        cached = scGetCached(surface, seen, fallback);
                        index = 0;
                    }
                }
            } else if (stage == SC_STAGE_SHADOW) {
                if (missed) {
                    cached.light += uniform.scDirectional[index * 2 + 1].rgb * dot(surface.normal, uniform.scDirectional[index * 2].xyz);
                }
                index++;
            } else if (stage == SC_STAGE_LAMP) {
                if (missed) {
                    scAddLight(sample.light, sample.direction);
                }
            } else if (stage == SC_STAGE_VISIBILITY) {
                stats[index + 2] = mix(stats[index + 2], select(0.0, 1.0, missed), visibilityRate);
                index++;
            }

            // the directional lights the surface reflects. A ray is only needed where no patch knows
            if (stage == SC_STAGE_GATHER || stage == SC_STAGE_SHADOW) {
                for (; index < lights; index++) {
                    let toLight = uniform.scDirectional[index * 2].xyz;
                    let cosine = dot(surface.normal, toLight);
                    if (cosine <= 0.0) {
                        continue;
                    }
                    if (index < 2 && cached.visibility[min(index, 1)] >= 0.0) {
                        cached.light += uniform.scDirectional[index * 2 + 1].rgb * (cosine * cached.visibility[min(index, 1)]);
                        continue;
                    }
                    stage = SC_STAGE_SHADOW;
                    scStartRay(&ray, surface.position + surface.normal * (scCellSize(0) * 0.02), toLight, SC_FAR, true);
                    break;
                }
                if (ray.done) {
                    let value = surface.albedo * cached.light + surface.emissive;
                    scAddLight(scLimit(value * (2.0 * SC_PI / f32(rays))), direction);
                }
            }

            // The sky, the directional lights and the emissive surfaces, by rays over the hemisphere. Uniform,
            // as projecting the light onto the spherical harmonics involves no cosine
            if (ray.done && stage < SC_STAGE_LAMP) {
                if (gathered < rays) {
                    let u = scSequence(turn * rays + gathered, seed);
                    let sine = sqrt(max(1.0 - u.x * u.x, 0.0));
                    let phi = u.y * 2.0 * SC_PI;
                    direction = tangent * (cos(phi) * sine) + bitangent * (sin(phi) * sine) + normal * u.x;
                    gathered++;
                    stage = SC_STAGE_GATHER;
                    scStartRay(&ray, origin, direction, SC_FAR, false);
                } else {
                    stage = SC_STAGE_LAMP;
                    index = 0;
                    if (any(sample.light > vec3f(0.0))) {
                        // the ray stops right before the lamp, for the socket or the shade around it to cast
                        // its shadow
                        scStartRay(&ray, origin, sample.direction, sample.distance * 0.9999, true);
                    }
                }
            }

            // the part of the time the first two directional lights reach the patch, which the rays hitting
            // it use
            if (ray.done) {
                stage = SC_STAGE_VISIBILITY;
                for (; index < min(lights, 2) && updateVisibility; index++) {
                    let toLight = uniform.scDirectional[index * 2].xyz;
                    if (dot(normal, toLight) > 0.0) {
                        scStartRay(&ray, origin, toLight, SC_FAR, true);
                        break;
                    }
                    stats[index + 2] = mix(stats[index + 2], 0.0, visibilityRate);
                }
                if (ray.done) {
                    break;
                }
            }
        }
        scAdvanceRay(&ray, SC_STEPS);
    }

    // Accumulate over the frames. The recent mean of the luminance, and how noisy it is given the
    // variance, tell when the light changed, and the history is then shortened to catch up. After
    // Stachowiak's multi-scale mean estimator.
    let luminance = scLuminance(vec3f(scLight[0].x, scLight[1].x, scLight[2].x));
    let rate = max(1.0 / count, 0.08);
    let delta = luminance - stats.x;
    stats.x += delta * rate;
    stats.y = (1.0 - rate) * (stats.y + rate * delta * delta);

    let light = scPatches[slot].light;
    let mean = scLuminance(vec3f(light[0].x, light[1].x, light[2].x));
    let noise = sqrt(stats.y * rate / (2.0 - rate));
    if (count > 12.0 && abs(stats.x - mean) > 3.0 * noise + 0.02 * mean) {
        count = max(count * 0.6, 6.0);
    }
    let blend = 1.0 / count;
    scPatches[slot].light = array<vec4f, 3>(
        mix(light[0], scLight[0], blend),
        mix(light[1], scLight[1], blend),
        mix(light[2], scLight[2], blend)
    );
    scPatches[slot].count = count;
    scPatches[slot].stats = stats;
}
`;

export const filterWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true)}
${lookupWGSL(false)}
var<storage, read> scRing: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= scRing[3] - scRing[2]) {
        return;
    }
    let slot = (scRing[2] + id.x) & scRingMask();
    let cell = scPatches[slot].cell;
    if (cell == SC_INACTIVE || scPatches[slot].count < 1.0) {
        return;
    }
    let cascade = scVirtualCascade(cell);
    let size = scCellSize(cascade);
    let position = scPatches[slot].position;
    let normal = scUnpackNormal(scPatches[slot].normal);
    let tangent = scTangent(normal);
    let bitangent = cross(normal, tangent);

    let own = scPatches[slot].light;
    var sum = own;
    var total = 1.0;
    for (var i = 0; i < 9; i++) {
        let offset = vec2f(f32(i % 3 - 1), f32(i / 3 - 1));
        if (i == 4) {
            continue;
        }
        let found = scFind(position + (tangent * offset.x + bitangent * offset.y) * size, normal, cascade);
        if (found == 0u || found - 1u == slot) {
            continue;
        }

        // patches on the same plane, trusted by their history
        let other = found - 1u;
        let otherNormal = scUnpackNormal(scPatches[other].normal);
        let plane = abs(dot(scPatches[other].position - position, normal)) / size;
        let count = scPatches[other].count;
        let weight = exp(-0.5 * dot(offset, offset)) * exp(-4.0 * plane * plane) * pow(saturate(dot(normal, otherNormal)), 8.0) * count / (count + 4.0);
        let light = scPatches[other].light;
        sum[0] += light[0] * weight;
        sum[1] += light[1] * weight;
        sum[2] += light[2] * weight;
        total += weight;
    }

    let blend = max(1.0 / scPatches[slot].count, 0.15);
    let previous = scPatches[slot].filtered;
    scPatches[slot].filtered = array<vec4f, 3>(
        mix(previous[0], sum[0] / total, blend),
        mix(previous[1], sum[1] / total, blend),
        mix(previous[2], sum[2] / total, blend)
    );
}
`;

// The layers of the screen textures: the light in the first three, as the coefficients scEvaluate
// takes, and in the last, xy = the octahedral normal, z = the linear depth, w = 1 when the pixel holds
// light.

export const screenWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(false)}
${lookupWGSL(false)}
${viewWGSL}
${depthWGSL}

// x = the size of a block of pixels, yz = the number of blocks
uniform scScreenSize: vec4f;
var scScreenOut: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= vec2u(uniform.scScreenSize.yz))) {
        return;
    }
    let block = i32(uniform.scScreenSize.x);
    let pixel = min(vec2i(id.xy) * block + block / 2, vec2i(textureDimensions(scDepth)) - 1);
    let z = scDepthAt(pixel);

    var sum = array<vec4f, 3>(vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var total = 0.0;
    var normal = vec3f(0.0, 0.0, 1.0);
    if (scDepthIsSurface(z)) {
        let position = scPixelPosition(pixel, z);
        let pixelNormal = scPixelNormal(pixel, z, position);
        if (dot(pixelNormal, pixelNormal) > 0.5) {
            normal = pixelNormal;
        }
        let tangent = scTangent(normal);
        let bitangent = cross(normal, tangent);

        // The patches around the pixel, at points spread over a disk. The points differ between the 16
        // pixels of a tile, which hides the borders of the patches, and the filter averages the tile.
        // They stay the same over the frames, so the image is still.
        let tile = id.xy & vec2u(3u);
        let bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
        let dither = (bayer[tile.y * 4u + tile.x] + 0.5) / 16.0;
        let cascade = scCascade(position, dither);
        if (cascade >= 0) {
            let size = scCellSize(cascade);
            for (var i = 0; i < 5; i++) {
                let radius = sqrt((f32(i) + dither) / 5.0);
                let angle = f32(i) * 2.39996 + dither * 2.0 * SC_PI;
                let offset = vec2f(cos(angle), sin(angle)) * radius * size;
                // the normal is spread as well, which blends the directions of a curved surface
                let spread = normalize(normal + (bitangent * offset.x - tangent * offset.y) * (0.35 / size));
                let found = scFind(position + tangent * offset.x + bitangent * offset.y, spread, cascade);
                if (found == 0u) {
                    continue;
                }
                let plane = dot(scPatches[found - 1u].position - position, normal) / size;
                let facing = saturate(dot(scUnpackNormal(scPatches[found - 1u].normal), normal));
                let weight = (exp(-4.0 * plane * plane) + 1e-3) * (facing * facing * facing * facing + 1e-3);
                let light = scPatches[found - 1u].filtered;
                sum[0] += light[0] * weight;
                sum[1] += light[1] * weight;
                sum[2] += light[2] * weight;
                total += weight;
            }
            if (total == 0.0) {
                let found = scFindCoarse(position, normal, cascade);
                if (found != 0u) {
                    sum = scPatches[found - 1u].filtered;
                    total = 1.0;
                }
            }
        }
    }

    let scale = 1.0 / max(total, 1e-6);
    textureStore(scScreenOut, id.xy, 0, sum[0] * scale);
    textureStore(scScreenOut, id.xy, 1, sum[1] * scale);
    textureStore(scScreenOut, id.xy, 2, sum[2] * scale);
    textureStore(scScreenOut, id.xy, 3, vec4f(scOctEncode(normal), select(0.0, z, scDepthIsSurface(z)), select(0.0, 1.0, total > 0.0)));
}
`;

const DENOISE = /* wgsl */`
#include "halfTypesCS"
${mathWGSL}
${viewWGSL}

// x = the size of a block of pixels, yz = the number of blocks
uniform scScreenSize: vec4f;
var scScreenIn: texture_2d_array<f32>;
var scScreenOut: texture_storage_2d_array<rgba16float, write>;

// The surface at a pixel, as far as comparing it to the ones around needs. The distance of those to its
// plane is linear in their depth and in their position on the screen, so they need no world position.
struct ScPlane {
    normal: vec3f,
    depth: f32,
    // the part of the normal along the view direction
    forward: f32,
    // the part of the normal along the ray through the pixel, and how it changes from pixel to pixel
    lateral: vec3f,
    offset: f32
}

fn scCreatePlane(pixel: vec2i, normal: vec3f, depth: f32) -> ScPlane {
    let size = uniform.scScreenSize.yz;
    let right = dot(normal, uniform.scView[2].xyz);
    let up = dot(normal, uniform.scView[3].xyz);
    let ndc = (vec2f(pixel) + 0.5) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    let lateral = right * (ndc.x + uniform.scView[2].w) + up * (ndc.y + uniform.scView[3].w);
    let forward = dot(normal, uniform.scView[1].xyz);
    let offset = forward * depth + lateral * scRayScale(depth);
    return ScPlane(normal, depth, forward, vec3f(lateral, 2.0 * right / size.x, -2.0 * up / size.y), offset);
}

fn scRayScale(depth: f32) -> f32 {
    return select(depth, 1.0, uniform.scView[1].w > 0.5);
}

// how well the surface at another pixel fits
fn scFit(plane: ScPlane, delta: vec2f, normal: vec3f, depth: f32) -> f32 {
    let lateral = plane.lateral.x + dot(plane.lateral.yz, delta);
    let distance = (plane.forward * depth + lateral * scRayScale(depth) - plane.offset) / (0.01 * plane.depth);
    var facing = saturate(dot(plane.normal, normal));
    facing *= facing;
    facing *= facing;
    facing *= facing;
    facing *= facing;

    // a sliver of a surface can lack a patch of its own, and light which does not fit is still closer
    // than that of the open sky
    let loose = 1e-4 * exp(-abs(depth - plane.depth) / (0.05 * plane.depth));
    return exp(-distance * distance) * facing + loose;
}

fn scStore(pixel: vec2i, light: array<half4, 3>, total: f32, guide: vec4f) {
    let valid = total > 1e-7;
    let scale = select(0.0, 1.0 / total, valid);
    textureStore(scScreenOut, pixel, 0, vec4f(light[0]) * scale);
    textureStore(scScreenOut, pixel, 1, vec4f(light[1]) * scale);
    textureStore(scScreenOut, pixel, 2, vec4f(light[2]) * scale);
    textureStore(scScreenOut, pixel, 3, vec4f(guide.xyz, select(0.0, 1.0, valid)));
}
`;

/**
 * The first pass of the denoiser. Its kernel, 1 2 2 2 1 along each axis, is the shortest one centered on
 * a pixel which averages every 4x4 pixels equally, so what the dithering of the screen pass adds
 * vanishes. The pixels a workgroup needs are read once, to workgroup memory.
 *
 * @ignore
 */
export const denoiseWGSL = /* wgsl */`
${DENOISE}
// the 8x8 pixels of the workgroup with a border of 2: xyz = the normal, w = the depth or 0, and the light
var<workgroup> scGuides: array<vec4f, 144>;
var<workgroup> scTile: array<array<half4, 3>, 144>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_id) local: vec3u,
    @builtin(local_invocation_index) index: u32
) {
    let size = vec2i(uniform.scScreenSize.yz);
    for (var i = index; i < 144u; i += 64u) {
        let q = vec2i(group.xy * 8u + vec2u(i % 12u, i / 12u)) - 2;
        var guide = vec4f(0.0);
        if (all(q >= vec2i(0)) && all(q < size)) {
            let other = textureLoad(scScreenIn, q, 3, 0);
            if (other.w > 0.0) {
                guide = vec4f(scOctDecode(other.xy), other.z);
                scTile[i] = array<half4, 3>(
                    half4(textureLoad(scScreenIn, q, 0, 0)),
                    half4(textureLoad(scScreenIn, q, 1, 0)),
                    half4(textureLoad(scScreenIn, q, 2, 0))
                );
            }
        }
        scGuides[i] = guide;
    }
    workgroupBarrier();

    let pixel = vec2i(id.xy);
    if (any(pixel >= size)) {
        return;
    }
    let guide = textureLoad(scScreenIn, pixel, 3, 0);
    var sum = array<half4, 3>(half4(0.0), half4(0.0), half4(0.0));
    var total = 0.0;
    if (guide.z > 0.0) {
        let plane = scCreatePlane(pixel, scOctDecode(guide.xy), guide.z);
        for (var y = 0; y < 5; y++) {
            for (var x = 0; x < 5; x++) {
                let i = (i32(local.y) + y) * 12 + i32(local.x) + x;
                let other = scGuides[i];
                if (other.w <= 0.0) {
                    continue;
                }
                let kernel = select(1.0, 2.0, x > 0 && x < 4) * select(1.0, 2.0, y > 0 && y < 4);
                let weight = kernel * scFit(plane, vec2f(vec2i(x, y) - 2), other.xyz, other.w) / 64.0;
                sum[0] += scTile[i][0] * half(weight);
                sum[1] += scTile[i][1] * half(weight);
                sum[2] += scTile[i][2] * half(weight);
                total += weight;
            }
        }
    }
    scStore(pixel, sum, total, guide);
}
`;

/**
 * The further passes of the denoiser, for a wider reach.
 *
 * @ignore
 */
export const denoiseWideWGSL = /* wgsl */`
${DENOISE}
// x = the distance between the samples
uniform scDenoise: vec4f;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(uniform.scScreenSize.yz);
    let pixel = vec2i(id.xy);
    if (any(pixel >= size)) {
        return;
    }
    let guide = textureLoad(scScreenIn, pixel, 3, 0);
    var sum = array<half4, 3>(half4(0.0), half4(0.0), half4(0.0));
    var total = 0.0;
    if (guide.z > 0.0) {
        let plane = scCreatePlane(pixel, scOctDecode(guide.xy), guide.z);
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let offset = vec2i(x, y) * i32(uniform.scDenoise.x);
                let q = pixel + offset;
                if (any(q < vec2i(0)) || any(q >= size)) {
                    continue;
                }
                let other = textureLoad(scScreenIn, q, 3, 0);
                if (other.w <= 0.0) {
                    continue;
                }
                let kernel = select(1.0, 2.0, x == 0) * select(1.0, 2.0, y == 0);
                let weight = kernel * scFit(plane, vec2f(offset), scOctDecode(other.xy), other.z) / 16.0;
                sum[0] += half4(textureLoad(scScreenIn, q, 0, 0)) * half(weight);
                sum[1] += half4(textureLoad(scScreenIn, q, 1, 0)) * half(weight);
                sum[2] += half4(textureLoad(scScreenIn, q, 2, 0)) * half(weight);
                total += weight;
            }
        }
    }
    scStore(pixel, sum, total, guide);
}
`;

/**
 * The litGiPS chunk: replaces the ambient light of a surface with the light of the surface cache.
 *
 * The low resolution pixels around are interpolated, weighted by how well they fit the surface, and
 * evaluated with the normal of the pixel, which retains the detail of normal maps. This happens in the
 * lit shader, as a forward renderer has no buffer of normals to do it with in a pass.
 *
 * @ignore
 */
export const litGiWGSL = /* wgsl */`
// x = the size of a block of pixels, y = the intensity, z = how much the reflections follow the light
uniform scLit: vec4f;
var scScreen: texture_2d_array<f32>;
${viewWGSL}
${mathWGSL}

var<private> dScReflectionOcclusion: f32 = 1.0;
// the light at the pixel, and how much of it the reflections take, 0 when there is none
var<private> dScLight: array<vec4f, 3>;
var<private> dScReflectionWeight: f32 = 0.0;

fn modifyAmbient(ambient: vec3f, worldNormal: vec3f) -> vec3f {
    let size = vec2i(textureDimensions(scScreen));
    let block = uniform.scLit.x;
    let p = (pcPosition.xy - floor(block * 0.5) - 0.5) / block;
    let base = floor(p);
    let f = p - base;
    let z = dot(vPositionW - uniform.scView[0].xyz, uniform.scView[1].xyz);

    var sum = array<vec4f, 3>(vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var total = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2i(i & 1, i >> 1u);
        let q = clamp(vec2i(base) + corner, vec2i(0), size - 1);
        let guide = textureLoad(scScreen, q, 3, 0);
        if (guide.w <= 0.0) {
            continue;
        }
        let bilinear = mix(1.0 - f, f, vec2f(corner));
        let normal = scOctDecode(guide.xy);
        let position = scViewPosition((vec2f(q) + 0.5) / vec2f(size), guide.z);
        let plane = dot(vPositionW - position, normal) / (0.01 * z);
        let fit = exp(-plane * plane) * pow(saturate(dot(normal, worldNormal)), 4.0);

        // a surface none of them fits still takes their light, rather than that of the open sky
        let weight = (bilinear.x * bilinear.y + 1e-3) * (fit + 1e-4);
        sum[0] += textureLoad(scScreen, q, 0, 0) * weight;
        sum[1] += textureLoad(scScreen, q, 1, 0) * weight;
        sum[2] += textureLoad(scScreen, q, 2, 0) * weight;
        total += weight;
    }
    if (total <= 0.0) {
        return ambient;
    }

    let scale = uniform.scLit.y / total;
    dScLight = array<vec4f, 3>(sum[0] * scale, sum[1] * scale, sum[2] * scale);
    dScReflectionWeight = uniform.scLit.z;
    let light = scEvaluate(dScLight, worldNormal);

    // the environment is not reflected where its light does not reach, whatever the intensity
    let reach = saturate(scLuminance(light) / max(scLuminance(ambient) * uniform.scLit.y, 1e-4));
    dScReflectionOcclusion = mix(1.0, reach, uniform.scLit.z);
    return light;
}

fn getReflectionOcclusion() -> f32 {
    return dScReflectionOcclusion;
}

// Rough surfaces reflect the light of the cache, which is as blurred as what they reflect, rather than the
// environment.
fn modifyReflection(reflection: vec3f, specularity: vec3f, gloss: f32, worldNormal: vec3f, viewDir: vec3f, reflDir: vec3f) -> vec3f {
    let roughness = 1.0 - gloss;
    let alpha = roughness * roughness;

    // The reflected lobe leans toward the normal. The harmonics hold the light convolved with a cosine, which
    // scaled their linear band by 2/3. That is undone, and the band scaled by the mean cosine of the lobe.
    let direction = normalize(mix(worldNormal, reflDir, (1.0 - alpha) * (sqrt(1.0 - alpha) + alpha)));
    let w = vec4f(1.0, direction * (1.5 - 0.555 * smoothstep(0.0, 1.0, roughness)));
    let light = max(vec3f(dot(dScLight[0], w), dot(dScLight[1], w), dot(dScLight[2], w)), vec3f(0.0));

    // the split sum approximation of the specular layer, by Karis. A black one reflects nothing.
    let r = roughness * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a = min(r.x * r.x, exp2(-9.28 * saturate(dot(worldNormal, viewDir)))) * r.x + r.y;
    let grazing = saturate(50.0 * max(specularity.r, max(specularity.g, specularity.b)));
    let reflectance = specularity * (r.z - 1.04 * a) + grazing * (r.w + 1.04 * a);

    return mix(reflection, light * reflectance, smoothstep(0.3, 0.5, roughness) * dScReflectionWeight);
}
`;

/**
 * The vertex shader of the debug view. The bindings are declared in both stages, and so their types
 * are needed in both.
 *
 * @ignore
 */
export const debugVertexWGSL = /* wgsl */`
${patchStructWGSL(false)}
#include "quadVS"
`;

export const debugWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(false)}
${lookupWGSL(false)}
${traceWGSL(false)}
${viewWGSL}
${depthWGSL}
var<storage, read> scRing: array<u32>;
var scScreen: texture_2d_array<f32>;
// x = the view, y = the size of a block of pixels
uniform scDebug: vec4f;
varying uv0: vec2f;

fn scDebugColor(seed: u32) -> vec3f {
    let h = scHash(seed);
    return vec3f(vec3u(h, h >> 8u, h >> 16u) & vec3u(255u)) / 255.0 * 0.8 + 0.1;
}

@fragment
fn fragmentMain(input: FragmentInput) -> FragmentOutput {
    var output: FragmentOutput;
    let pixel = vec2i(input.position.xy);
    let view = i32(uniform.scDebug.x);
    var color = vec3f(0.0);
    let dimensions = vec2f(textureDimensions(scDepth));
    let uv = (vec2f(pixel) + 0.5) / dimensions;

    if (view == 4) {
        // the scene as the rays see it
        let near = scViewPosition(uv, 0.0);
        let far = scViewPosition(uv, 1.0);
        let hit = scTrace(near, far - near, SC_FAR, false);
        if (hit.instance != SC_NO_HIT) {
            let surface = scGetSurface(hit, near, far - near);
            color = select(surface.albedo + surface.emissive, vec3f(1.0, 0.0, 1.0), surface.black);
        }
    } else {
        let z = scDepthAt(pixel);
        if (scDepthIsSurface(z)) {
            let position = scPixelPosition(pixel, z);
            let normal = scPixelNormal(pixel, z, position);
            let cascade = scCascade(position, 0.0);
            if (view == 3) {
                let q = pixel / i32(uniform.scDebug.y);
                color = scEvaluate(array<vec4f, 3>(textureLoad(scScreen, q, 0, 0), textureLoad(scScreen, q, 1, 0), textureLoad(scScreen, q, 2, 0)), normal);
            } else if (cascade >= 0) {
                let cell = scVirtual(position, normal, cascade);
                let slot = scFind(position, normal, cascade);
                if (slot != 0u) {
                    if (view == 1) {
                        color = scDebugColor(cell);
                    } else if (view == 2) {
                        color = scEvaluate(scPatches[slot - 1u].light, normal);
                    } else if (view == 5) {
                        color = scDebugColor(u32(cascade) + 7u) * (0.6 + 0.4 * scDebugColor(cell).x);
                    } else {
                        let history = saturate(scPatches[slot - 1u].count / 128.0);
                        color = mix(vec3f(1.0, 0.05, 0.0), vec3f(0.05, 1.0, 0.1), history);
                    }
                }
            }
        }
    }

    // the ring: patches in green, gaps in red, free slots in white
    if (view == 1 && uv.y > 0.97) {
        let slot = u32(uv.x * f32(scRingMask() + 1u));
        let used = ((slot - scRing[1]) & scRingMask()) < scRing[0] - scRing[1];
        color = select(vec3f(0.8), select(vec3f(0.1, 0.7, 0.1), vec3f(0.8, 0.05, 0.05), scPatches[slot].cell == SC_INACTIVE), used);
    }

    output.color = vec4f(color, 1.0);
    return output;
}
`;
