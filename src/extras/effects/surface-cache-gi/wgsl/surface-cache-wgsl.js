import {
    SC_AROUND_RAYS, SC_CHANGE_LIGHT, SC_CHANGE_SURFACE, SC_CHANGE_SWITCH, SC_DEFRAG_WINDOW, SC_LIGHT_RAYS, SC_MATERIAL_SIZE,
    SC_MATERIAL_TWO_SIDED, SC_MAX_CHANGES, SC_MAX_DIRECTIONAL, SC_MAX_PUNCTUAL, SC_PROBE_RAYS,
    SC_SWITCH_FRAMES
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
// - around: does so for those it would see if it turned.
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
    scSelected[1] = 0u;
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
// x = the frames a patch stays without being in demand, y = the same as long as there is room
uniform scEvict: vec4f;
// x = the part of the light of the sky and the directional lights which changed, y = the number of other changes
uniform scChanged: vec4f;
// for each of those, [0] = xyz the center, w = the square of the distance up to which it hardly falls off, [1] = x how
// much changed for a surface at a distance of 1, y = the kind
uniform scChanges: array<vec4f, ${SC_MAX_CHANGES * 4}>;

// The most history a patch may keep. The more of its light changed, the less, for the rest of what is gone to fade within
// a few turns. What changes all the time, such as the light around an object which moves, takes some to not be noisy.
// After a light was turned on or off, nothing is kept at first, but then the patches are told for as long as its light still
// bounces between them. They have least turns to average over by then, for that to not show as noise.
fn scRemembered(position: vec3f, luminance: f32, least: f32) -> f32 {
    var surfaces = 0.0;
    var lights = 0.0;
    var switched = 0.0;
    for (var i = 0u; i < u32(uniform.scChanged.y); i++) {
        let center = uniform.scChanges[i * 2u];
        let change = uniform.scChanges[i * 2u + 1u];
        let toCenter = center.xyz - position;
        let part = change.x / (dot(toCenter, toCenter) + center.w);
        surfaces += select(0.0, part, change.y == ${SC_CHANGE_SURFACE}.0);
        lights += select(0.0, part, change.y == ${SC_CHANGE_LIGHT}.0);
        switched += select(0.0, part, change.y == ${SC_CHANGE_SWITCH}.0);
    }
    // the light of the patch may still hold what is gone, or not yet what is new
    lights /= max(max(luminance, lights), 1e-6);
    switched = switched / max(max(luminance, switched), 1e-6) + uniform.scChanged.x;
    return min(
        max(0.25 / max(switched, 1e-6) - 0.2, least),
        min(max(0.25 / max(lights, 1e-6), 6.0), max(0.25 / max(surfaces, 1e-6), 4.0))
    );
}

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
    // those the camera never saw are the first to make room
    let room = saturate((free - select(0.12, 0.05, scPatches[slot].seen != 0u)) * 8.0);
    let cascade = scVirtualCascade(cell);
    if (f32(scFrame() - scPatches[slot].demand) > max(age, uniform.scEvict.y * room) || !scCellInside(scCell(scPatches[slot].position, cascade), cascade)) {
        scPatches[slot].cell = SC_INACTIVE;
        scLookup[cell] = SC_NULL;
    } else {
        atomicAdd(&scRing[5], 1u);
        if (any(uniform.scChanged.xy > vec2f(0.0))) {
            let light = scEvaluate(scPatches[slot].filtered, scUnpackNormal(scPatches[slot].normal));
            let forgot = scPatches[slot].shown.z;
            let again = forgot > 0.0 && f32(scFrame()) - forgot <= ${SC_SWITCH_FRAMES}.0;
            let most = scRemembered(scPatches[slot].position, scLuminance(light), select(0.05, 1.0, again));
            if (most < scPatches[slot].count) {
                scPatches[slot].count = most;
                scPatches[slot].shown.z = f32(scFrame());
            }
        }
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
 * Traces rays from the camera to all sides, and puts the patches they hit in demand, or creates them. They then gather
 * light like those the camera sees, only not as fast, so that most of it is there when the camera turns.
 *
 * @ignore
 */
export const aroundWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true, true)}
${lookupWGSL(true)}
${allocateWGSL}
${traceWGSL(true)}
${viewWGSL}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    scThread = thread;
    let u = scSequence(scFrame() * ${SC_AROUND_RAYS}u + id.x, 0u);
    let height = u.x * 2.0 - 1.0;
    let phi = u.y * 2.0 * SC_PI;
    let direction = vec3f(vec2f(cos(phi), sin(phi)) * sqrt(max(1.0 - height * height, 0.0)), height);
    let origin = uniform.scView[0].xyz;
    let hit = scTrace(origin, direction, SC_FAR, false);
    if (hit.instance == SC_NO_HIT) {
        return;
    }
    let surface = scGetSurface(hit, origin, direction);
    if (surface.black) {
        return;
    }

    scRandomState = scHash(id.x ^ scHash(scFrame()));
    let cascade = scCascade(surface.position, scRandom());
    if (cascade < 0) {
        return;
    }
    let cell = scVirtual(surface.position, surface.normal, cascade);
    let slot = atomicLoad(&scLookup[cell]);
    if (slot == SC_NULL) {
        scAllocate(cell, cascade, surface.position, surface.normal, 0u);
    } else if (slot != SC_PENDING) {
        atomicStore(&scPatches[slot - 1u].demand, scFrame());
        scPatches[slot - 1u].shown.y = f32(scFrame());
    }
}
`;

const SCHEDULE = /* wgsl */`
// x = the history of the patches at most, y = that of those out of view, z = 1 when nothing in the scene changes,
// w = the history at which the patches whose rays bring varied light slow down
uniform scHistory: vec4f;

// the history of patches the camera does not see at which their light is good enough to bounce
const SC_BOUNCE_HISTORY = 12.0;
// the history until which the patches the camera sees are noisy when their rays bring varied light
const SC_NOISY_HISTORY = 128.0;

// The frames from one turn of a patch to trace rays to the next. New patches trace every frame, so that their light
// settles soon, and the longer they did, the less often. Those with much noise slow down later.
fn scInterval(count: f32, seen: bool, varied: bool) -> u32 {
    if (count <= select(8.0, select(32.0, SC_NOISY_HISTORY, varied), seen)) {
        return 1u;
    }
    if (seen && count < select(64.0, uniform.scHistory.w, varied)) {
        return 2u;
    }
    if (seen) {
        return select(4u, 8u, count >= 512.0);
    }
    return select(4u, 8u, uniform.scHistory.z > 0.5 && count >= SC_BOUNCE_HISTORY);
}
`;

const NOISY = /* wgsl */`
// The camera arriving in a dark room is when noise shows the most: there is no history yet, and only few of the rays
// find the opening the light comes through. So the patches whose rays bring such varied light trace this many times
// the rays at first, and then half of it until they are not noisy anymore. A thread traces its rays one after the
// other, so many more would have the whole pass wait for the last few of these patches.
const SC_NOISY_RAYS = 4.0;
// the rays all noisy patches of a frame trace, about, for the cost to stay the same when the whole view is new
const SC_NOISY_BUDGET = 24576.0;
// The noisy patches there have to be to trace more rays than others, a group of threads. Some small ones are left in any
// view, and are not worth the wait.
const SC_NOISY_LEAST = 64u;
`;

/**
 * Lists the patches to trace rays from this frame. A list keeps the threads of the estimate pass busy,
 * where skipping patches there would leave most of them waiting for the few which trace. For the same reason, the
 * patches which trace more rays than others are listed apart from them.
 *
 * @ignore
 */
export const selectWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(false)}
${SCHEDULE}
${NOISY}
var<storage, read> scRing: array<u32>;
// [0] = the number of slots from [2] on, [1] = that of the noisy patches, which are listed backwards from the end
var<storage, read_write> scSelected: array<atomic<u32>>;
// the arguments of the pass over them, apart from those the dispatch of this pass reads
var<storage, read_write> scSelectedArguments: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= scRing[3] - scRing[2]) {
        return;
    }
    let slot = (scRing[2] + id.x) & scRingMask();
    let cell = scPatches[slot].cell;
    if (cell == SC_INACTIVE || scFrame() - scPatches[slot].demand > SC_RESTING) {
        return;
    }
    let count = scPatches[slot].count;
    let seen = scIsSeen(scPatches[slot].seen);
    let varied = scIsVaried(scPatches[slot].guideShape);
    let turn = scFrame() + scHash(cell);
    let gathers = !seen && scIsAround(scPatches[slot].shown.y) && count < select(32.0, SC_NOISY_HISTORY, varied);
    if (turn % select(scInterval(count, seen, varied), 2u, gathers) != 0u) {
        return;
    }
    // While nothing changes, a patch which only bounces light has a turn after a ray hit it, so those which matter the
    // most have the most
    if (uniform.scHistory.z > 0.5 && !seen && !gathers && count >= SC_BOUNCE_HISTORY && scFrame() - scPatches[slot].demand > 8u) {
        return;
    }
    let noisy = seen && count < SC_NOISY_HISTORY && varied;
    let index = atomicAdd(&scSelected[select(0u, 1u, noisy)], 1u);
    atomicStore(&scSelected[select(index + 2u, arrayLength(&scSelected) - 1u - index, noisy)], slot);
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

// x = the rays of each patch, z = the largest luminance of a ray,
// w = 1 to allocate patches where the rays hit
uniform scEstimate: vec4f;
// x = the number of directional lights, y = 1 when there are light samples, z = the scale of the light
// the surfaces bounce, w = 1 to aim rays at where the light comes from
uniform scEstimateLights: vec4f;
// for each directional light, [0] = xyz the direction to it, [1] = xyz its color
uniform scDirectional: array<vec4f, ${SC_MAX_DIRECTIONAL * 2}>;

// The light gathered so far, as the coefficients scEvaluate takes. The light of a direction, over the
// solid angle it stands for, is projected onto the spherical harmonics, and convolved with the cosine
// lobe (Ramamoorthi and Hanrahan 2001).
var<private> scLight: array<vec4f, 3>;
// the rays the patch traces
var<private> scRays: f32;

// limits the light of a sample to what a ray over the hemisphere may bring
fn scLimit(light: vec3f) -> vec3f {
    let limit = uniform.scEstimate.z * (2.0 * SC_PI) / scRays;
    return light * min(limit / max(scLuminance(light), 1e-6), 1.0);
}

// The harmonics are off for light from one side: a surface along it gets a quarter of what one facing it does. As the
// normal is known, the linear part is moved along it to where it gives what the cosine does.
fn scAddLight(value: vec3f, direction: vec3f, normal: vec3f) {
    let cosine = dot(direction, normal);
    let linear = direction * 2.0 + normal * (4.0 * max(cosine, 0.0) - 1.0 - 2.0 * cosine);
    let basis = vec4f(1.0, linear) / (4.0 * SC_PI);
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

// The directions of the aimed rays: a von Mises-Fisher distribution around an axis, the narrower the sharper.
//
// This is the Markov chain path guiding of Alber et al. 2025, with the patches as its grid. Each patch holds a single
// lobe, and picks one from its own and those of patches around it by the light they bring. A ray which brings light
// moves the lobe, or replaces it when the ray was not aimed, the more likely the more light it brings compared to the
// lobes. So bright and small openings, which uniform rays rarely hit, spread from patch to patch once one ray found them.
struct ScLobe {
    axis: vec3f,
    sharpness: f32
}

// The lobes a patch picks from, its own and those of patches around, how many patches away they are at most, and how much
// it prefers its own.
const SC_LOBES = 5;
const SC_LOBE_REACH = 2.5;
const SC_LOBE_OWN = 16.0;
// The light of the faintest lobe. Less loses its precision, and an invalid lobe would spread through the cache.
const SC_LOBE_LIGHT = 1e-8;

fn scGetLobe(guide: vec4f, shape: vec4f, origin: vec3f) -> ScLobe {
    // few samples tell little about how narrow it is
    let samples = shape.y * shape.y;
    let cosine = clamp(samples * shape.x / (samples + 0.1), 0.0, 0.9995);
    let toPoint = guide.xyz - origin;
    // Banerjee et al. 2005
    let sharpness = cosine * (3.0 - cosine * cosine) / (1.0 - cosine * cosine);
    return ScLobe(toPoint / max(length(toPoint), 1e-6), max(sharpness, 0.01));
}

// the probability density of a direction, by the solid angle
fn scLobeDensity(lobe: ScLobe, direction: vec3f) -> f32 {
    let k = lobe.sharpness;
    return k / (2.0 * SC_PI * (1.0 - exp(-2.0 * k))) * exp(k * (dot(lobe.axis, direction) - 1.0));
}

fn scLobeDirection(lobe: ScLobe, u: vec2f) -> vec3f {
    let k = lobe.sharpness;
    let cosine = clamp(1.0 + log(max(u.x + (1.0 - u.x) * exp(-2.0 * k), 1e-20)) / k, -1.0, 1.0);
    let sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    let phi = u.y * 2.0 * SC_PI;
    let tangent = scTangent(lobe.axis);
    return normalize(tangent * (cos(phi) * sine) + cross(lobe.axis, tangent) * (sin(phi) * sine) + lobe.axis * cosine);
}

${SCHEDULE}
${NOISY}
// The steps the rays take before the threads which are done with theirs continue.
const SC_STEPS = 24u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    scThread = thread;
    // the noisy patches are processed after the others, in groups of their own
    let start = (scSelected[0] + 63u) & ~63u;
    let noisy = id.x >= start;
    if (select(id.x >= scSelected[0], id.x - start >= scSelected[1], noisy)) {
        return;
    }
    let slot = scSelected[select(id.x + 2u, arrayLength(&scSelected) - 1u - (id.x - start), noisy)];
    let cell = scPatches[slot].cell;
    let normal = scUnpackNormal(scPatches[slot].normal);
    let size = scCellSize(scVirtualCascade(cell));
    // above the surface the camera sees, and that the rays do. Not by more than a part of the patch, as light
    // would leak through what is that thin
    let origin = scPatches[slot].position + normal * max(size * 0.02, min(uniform.scWorldEmissive.z, size * 0.2));
    let seen = scIsSeen(scPatches[slot].seen);
    let around = scIsAround(scPatches[slot].shown.y);
    let seed = scHash(cell);
    scRandomState = scHash(seed ^ scHash(scFrame()));

    var rays = u32(uniform.scEstimate.x);
    if (noisy && scSelected[1] >= SC_NOISY_LEAST) {
        let more = uniform.scEstimate.x * SC_NOISY_RAYS * mix(1.0, 0.5, saturate(scPatches[slot].count / 32.0));
        rays = max(rays, u32(min(more, min(SC_NOISY_BUDGET / f32(scSelected[1]), 64.0)) + 0.5));
    }
    scRays = f32(rays);
    let lights = i32(uniform.scEstimateLights.x);
    let tangent = scTangent(normal);
    let bitangent = cross(normal, tangent);
    let fallback = scEvaluate(scPatches[slot].filtered, normal) * uniform.scEstimateLights.z;
    // the times the patch had its turn, so far
    let turn = (scFrame() + seed) / scInterval(scPatches[slot].count, seen, scIsVaried(scPatches[slot].guideShape));

    // The lobes to aim half of the rays with: the own one, and those of patches around it, which may be writing theirs.
    // That does no harm: whatever the lobes are, the light is divided by their density
    let ownGuide = scPatches[slot].guide;
    var nextGuide = ownGuide;
    var nextShape = scPatches[slot].guideShape;
    var guides: array<vec4f, SC_LOBES>;
    var shapes: array<vec4f, SC_LOBES>;
    var lobes: array<ScLobe, SC_LOBES>;
    // the part of the rays which each lobe aims
    var shares: array<f32, SC_LOBES>;
    var picked = 0;
    var guideLight = 0.0;
    var aimed = 0u;
    if (uniform.scEstimateLights.w > 0.5 && rays > 1u) {
        var total = 0.0;
        for (var i = 0; i < SC_LOBES; i++) {
            var other = slot;
            if (i > 0) {
                let offset = (vec2f(scRandom(), scRandom()) * 2.0 - 1.0) * SC_LOBE_REACH * size;
                let found = scFind(scPatches[slot].position + tangent * offset.x + bitangent * offset.y, normal, scVirtualCascade(cell));
                if (found == 0u || found - 1u == slot) {
                    continue;
                }
                other = found - 1u;
            }
            let guide = scPatches[other].guide;
            let shape = scPatches[other].guideShape;
            guideLight += guide.w / f32(SC_LOBES);
            // Where the light comes from all over, the even spread of the uniform rays leaves less noise. Told by the
            // patch of the lobe, as this one may not have found the light yet
            if (!scIsVaried(shape) || guide.w <= SC_LOBE_LIGHT || shape.y <= 0.0 || distance(guide.xyz, origin) <= size * 0.01) {
                continue;
            }
            // by their samples too, as the first ones say little, and rather the own one: an opening is in another
            // direction from the patches around when what is behind it is far
            shares[i] = guide.w * shape.y * select(1.0, SC_LOBE_OWN, i == 0);
            total += shares[i];
            guides[i] = guide;
            shapes[i] = shape;
            lobes[i] = scGetLobe(guide, shape, origin);
            if (scRandom() * total < shares[i]) {
                picked = i;
            }
        }
        if (total > 0.0) {
            aimed = rays / 2u;
            for (var i = 0; i < SC_LOBES; i++) {
                shares[i] /= total;
            }
        }
    }
    let uniformRays = rays - aimed;
    let lobe = lobes[picked];
    // what a uniform ray brings, and its square
    var brings = vec2f(0.0);

    // The lamps and the light samples. The picks of the lamps are spread evenly over the frames, so each lamp
    // gets its share of them, which leaves little noise to their light, so it is not limited. A single ray
    // goes to one of the two, by the light they bring
    var sample = ScEmissiveSample(vec3f(0.0), normal, 0.0);
    if (uniform.scWorldEmissive.x > 0.5) {
        let pick = f32((scHash(seed) + turn * 2654435769u) >> 8u) / 16777216.0;
        sample = scSampleEmissive(origin, normal, pick, scRays);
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
    // hitting them, so they keep a shorter history. The light of later bounces builds up sooner for it. Not those it
    // saw recently: few pixels show the small ones, so they are only seen now and then, and would stay noisy
    let lastSeen = scPatches[slot].seen;
    let keepsHistory = around || (lastSeen != 0u && scFrame() - lastSeen < SC_RECENTLY_SEEN);
    // counts less than there were, which slowly forgets the first turns: the patches the rays hit were new as well
    let turns = select(1.0, 0.6, scPatches[slot].count > 16.0);
    // while nothing changes, a longer history from when the camera saw the patch stays valid
    let unseenHistory = select(uniform.scHistory.y, max(uniform.scHistory.y, scPatches[slot].count), uniform.scHistory.z > 0.5);
    var count = min(scPatches[slot].count + turns, select(unseenHistory, uniform.scHistory.x, keepsHistory));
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
    var rayLength = 0.0;
    var index = 0;
    var direction = vec3f(0.0);
    var isAimed = false;
    // the rays by the solid angle, in the direction
    var density = 1.0;
    var surface: ScSurface;
    var cached: ScCached;
    loop {
        if (ray.done) {
            // what the ray brought
            let missed = ray.hit.instance == SC_NO_HIT;
            if (stage == SC_STAGE_GATHER) {
                rayLength = ray.hit.t;
                index = lights;
                surface.albedo = vec3f(0.0);
                surface.emissive = vec3f(0.0);
                if (missed) {
                    surface.emissive = scSkyLight(direction);
                } else {
                    surface = scGetSurface(ray.hit, origin, direction);
                    if (!surface.black) {
                        surface.emissive *= 1.0 - scEmissiveWeight(scRays, ray.hit.t * ray.hit.t, -dot(surface.normal, direction), surface.lampArea);
                        cached = scGetCached(surface, seen || around, fallback);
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
                    scAddLight(sample.light, sample.direction, normal);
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
                    scStartRay(&ray, surface.position + surface.normal * (scCellSize(0) * 0.02), toLight, SC_FAR, true, false);
                    break;
                }
                if (ray.done) {
                    let value = surface.albedo * cached.light + surface.emissive;
                    let light = scLimit(value / density);
                    scAddLight(light, direction, normal);

                    // the density makes these the same whether the ray was aimed or not
                    let radiance = scLuminance(value);
                    brings += vec2f(radiance, radiance * radiance * 2.0 * SC_PI) / density;
                    if (uniform.scEstimateLights.w > 0.5) {
                        // teach the lobe
                        let brought = scLuminance(light) * dot(direction, normal) * scRays;
                        if (brought > SC_LOBE_LIGHT && scRandom() * guideLight < brought) {
                            var previous = vec4f(0.0);
                            var previousShape = vec4f(0.0);
                            var axis = direction;
                            // a uniform ray within the lobe is as good a sample of it
                            if (isAimed || (aimed > 0u && scLobeDensity(lobe, direction) > 1.0 / (2.0 * SC_PI))) {
                                previous = guides[picked];
                                previousShape = shapes[picked];
                                axis = lobe.axis;
                            }
                            let samples = min(previousShape.y + 1.0, 64.0);
                            let rate = max(1.0 / samples, 0.05);
                            let total = mix(previous.w, brought, rate);
                            // the sky is not infinitely far, for the mean of the points to stay precise
                            let point = origin + direction * min(rayLength, size * 256.0);
                            nextGuide = vec4f(mix(previous.xyz * previous.w, point * brought, rate) / total, total);
                            nextShape = vec4f(mix(previousShape.x * previous.w, dot(direction, axis) * brought, rate) / total, samples, nextShape.zw);
                        } else if (isAimed && picked == 0) {
                            // forget where no light comes from anymore
                            nextGuide.w = mix(ownGuide.w, brought, 0.05);
                        }
                    }
                }
            }

            // The sky, the directional lights and the emissive surfaces, by rays over the hemisphere. Uniform,
            // as projecting the light onto the spherical harmonics involves no cosine, but for the aimed ones
            if (ray.done && stage < SC_STAGE_LAMP) {
                var above = false;
                while (gathered < rays && !above) {
                    isAimed = gathered >= uniformRays;
                    if (isAimed) {
                        direction = scLobeDirection(lobe, vec2f(scRandom(), scRandom()));
                    } else {
                        var u = scSequence(turn * rays + gathered, seed);
                        if (aimed > 0u) {
                            // The sequence avoids where its last points were, which is what the lobe learned from.
                            // Weighted by the density of the lobe, that would add light
                            u = vec2f(scRandom(), scRandom());
                        }
                        let sine = sqrt(max(1.0 - u.x * u.x, 0.0));
                        let phi = u.y * 2.0 * SC_PI;
                        direction = tangent * (cos(phi) * sine) + bitangent * (sin(phi) * sine) + normal * u.x;
                    }
                    gathered++;
                    // the lobe may reach below the surface, where no light comes from
                    above = dot(direction, normal) > 0.0;
                }
                if (above) {
                    // both kinds of rays may take any direction, so each counts by the density of both together
                    density = f32(uniformRays) / (2.0 * SC_PI);
                    for (var i = 0; i < SC_LOBES && aimed > 0u; i++) {
                        if (shares[i] > 0.0) {
                            density += f32(aimed) * shares[i] * scLobeDensity(lobes[i], direction);
                        }
                    }
                    stage = SC_STAGE_GATHER;
                    scStartRay(&ray, origin, direction, SC_FAR, false, true);
                } else {
                    stage = SC_STAGE_LAMP;
                    index = 0;
                    if (any(sample.light > vec3f(0.0))) {
                        // the ray stops right before the lamp, for the socket or the shade around it to cast
                        // its shadow
                        scStartRay(&ray, origin, sample.direction, sample.distance * 0.9999, true, true);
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
                        scStartRay(&ray, origin, toLight, SC_FAR, true, true);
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
    var noise = sqrt(stats.y * rate / (2.0 - rate));
    var certainty = 3.0;
    let changed = scPatches[slot].shown.z > 0.0 && f32(scFrame()) - scPatches[slot].shown.z < 128.0;
    if (uniform.scHistory.z > 0.5 && !changed) {
        // Nothing should change, so this only looks for what the scene does not tell, such as a sky drawn anew. The
        // variance is often underestimated until a ray finds a small opening, which would start the history over each
        // time, so it is taken from how much the rays vary as well
        let moments = nextShape.zw;
        noise = max(noise, mean * sqrt(max(moments.y / max(moments.x * moments.x, 1e-20) - 1.0, 0.0) / scRays * rate / (2.0 - rate)));
        certainty = 5.0;
    }
    // what is left in the dark fades forever
    if (count > 12.0 && abs(stats.x - mean) > certainty * noise + 0.02 * mean + 1e-7) {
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
    scPatches[slot].guide = nextGuide;
    scPatches[slot].guideShape = vec4f(nextShape.xy, mix(nextShape.zw, brings, max(1.0 / count, 0.05)));
}
`;

export const filterWGSL = /* wgsl */`
${mathWGSL}
${gridWGSL}
${patchesWGSL(true)}
${lookupWGSL(false)}
var<storage, read> scRing: array<u32>;
// x = the rays of each patch
uniform scEstimate: vec4f;

// How alike the light of two patches is, 0-1. Next to each other on a plane they differ this much only when something
// between them stops the light, such as a wall on a floor. Until the light settled it can also be noise.
fn scSimilar(a: f32, b: f32, count: f32) -> f32 {
    let ratio = log((a + 1e-4) / (b + 1e-4)) * saturate(count / 32.0);
    return exp(-ratio * ratio);
}

// The sum of the constant and the linear part along the normal is the light a patch gets, see scAddLight, but where
// the light is focused, scEvaluate takes a narrower lobe. This moves the linear part further, for that to give the same.
fn scFocus(sh: vec4f, normal: vec3f) -> vec4f {
    let light = max(sh.x + dot(sh.yzw, normal), 0.0);
    var focused = sh;
    if (length(sh.yzw) <= sh.x) {
        return sh;
    }
    for (var i = 0; i < 4; i++) {
        let value = scEvaluateChannel(focused, normal);
        let step = sh.x * 0.05;
        let slope = (scEvaluateChannel(vec4f(focused.x, focused.yzw + normal * step), normal) - value) / step;
        focused += vec4f(0.0, normal * clamp((light - value) / max(slope, 0.25), -sh.x, sh.x));
    }
    return focused;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= scRing[3] - scRing[2]) {
        return;
    }
    let slot = (scRing[2] + id.x) & scRingMask();
    let cell = scPatches[slot].cell;
    if (cell == SC_INACTIVE || scPatches[slot].count < 1.0 || scFrame() - scPatches[slot].demand > SC_RESTING) {
        return;
    }
    // the camera would notice steps, but the others have new light every fourth frame at most, except for the first ones
    let skips = scPatches[slot].count >= 8.0 && !scIsSeen(scPatches[slot].seen);
    if (skips && ((scFrame() + scHash(cell)) & 3u) != 0u) {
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
    let luminance = scLuminance(vec3f(own[0].x, own[1].x, own[2].x));
    // the luminance of the brightest three patches, and the number of those around
    var brightest = vec3f(luminance, 0.0, 0.0);
    var around = 0;
    // the light to share, see below
    let history = scPatches[slot].count;
    let varied = scIsVaried(scPatches[slot].guideShape);
    var spread = own;
    var spreadMean = scPatches[slot].stats.x;
    var spreadTotal = 1.0;
    for (var i = 0; i < 9; i++) {
        let offset = vec2f(f32(i % 3 - 1), f32(i / 3 - 1));
        if (i == 4) {
            continue;
        }
        // The normals of a surface can be on both sides of a border between two directions of the patches. Those of the
        // other direction are only looked at for what follows the blend
        let across = tangent * offset.x + bitangent * offset.y;
        var found = scFind(position + across * size, normal, cascade);
        let blends = found != 0u && found - 1u != slot;
        for (var side = -1.0; side < 2.0 && (found == 0u || found - 1u == slot); side += 2.0) {
            found = scFind(position + across * size, normalize(normal + across * (0.3 * side)), cascade);
        }
        if (found == 0u || found - 1u == slot) {
            continue;
        }

        // patches on the same plane, trusted by their history
        let other = found - 1u;
        let otherNormal = scUnpackNormal(scPatches[other].normal);
        let plane = abs(dot(scPatches[other].position - position, normal)) / size;
        let count = scPatches[other].count;
        let light = scPatches[other].light;
        let coplanar = exp(-0.5 * dot(offset, offset)) * exp(-4.0 * plane * plane) * pow(saturate(dot(normal, otherNormal)), 8.0) * count / (count + 4.0);
        let otherLuminance = scLuminance(vec3f(light[0].x, light[1].x, light[2].x));
        // not those on another surface close behind this one, such as inside of a beam, where it is dark
        if (coplanar > 0.02 && plane < 0.4) {
            around++;
            if (otherLuminance > brightest.x) {
                brightest = vec3f(otherLuminance, brightest.xy);
            } else if (otherLuminance > brightest.y) {
                brightest = vec3f(brightest.x, otherLuminance, brightest.y);
            } else {
                brightest.z = max(brightest.z, otherLuminance);
            }
        }
        if (!blends) {
            continue;
        }
        if (varied || scIsVaried(scPatches[other].guideShape)) {
            // the longer history knows better
            let part = coplanar * scSimilar(luminance, otherLuminance, min(count, history) * 4.0) * 2.0 * count / (count + history);
            spread[0] += light[0] * part;
            spread[1] += light[1] * part;
            spread[2] += light[2] * part;
            spreadMean += scPatches[other].stats.x * part;
            spreadTotal += part;
        }
        let weight = coplanar * scSimilar(luminance, otherLuminance, min(count, history));
        sum[0] += light[0] * weight;
        sum[1] += light[1] * weight;
        sum[2] += light[2] * weight;
        total += weight;
    }

    // Where only few rays find the light, patches next to each other start out with very different light. So the new ones
    // share theirs, frame by frame with patches further away. This ends long before their history does, which then is
    // that of their own rays.
    let settled = history / 12.0;
    let share = 0.5 / (1.0 + settled * settled * settled);
    scPatches[slot].light = array<vec4f, 3>(
        mix(own[0], spread[0] / spreadTotal, share),
        mix(own[1], spread[1] / spreadTotal, share),
        mix(own[2], spread[2] / spreadTotal, share)
    );
    // or it would look as if the light changed
    scPatches[slot].stats.x = mix(scPatches[slot].stats.x, spreadMean / spreadTotal, share);

    var blend = max(1.0 / history, select(0.15, 0.48, skips));
    let forgot = scPatches[slot].shown.z;
    if (forgot > 0.0 && f32(scFrame()) - forgot < 16.0 && scIsSeen(scPatches[slot].seen)) {
        // fades over to the new light, which is noisy at first
        blend = min(blend, 0.4);
    }
    let previous = scPatches[slot].filtered;
    scPatches[slot].filtered = array<vec4f, 3>(
        mix(previous[0], scFocus(sum[0] / total, normal), blend),
        mix(previous[1], scFocus(sum[1] / total, normal), blend),
        mix(previous[2], scFocus(sum[2] / total, normal), blend)
    );

    // One of the first rays of a patch finding a small and bright opening makes it far brighter than it is, and it then
    // stands out as a bright square until it settles. So a patch is not shown much brighter than the third brightest
    // here, or the second one of few, until its history proves that it is. Two of them often are bright for the same
    // reason. All of the light still bounces, as a room may be lit by a single patch the sun shines on.
    var part = 1.0;
    if (around > 0) {
        let filtered = scPatches[slot].filtered;
        let most = max(select(brightest.y, brightest.z, around >= 3), 1e-4) * (1.0 + scPatches[slot].count / 64.0);
        part = min(most / max(scLuminance(vec3f(filtered[0].x, filtered[1].x, filtered[2].x)), 1e-20), 1.0);

        // or as far as its own rays agree on how bright it is
        let moments = scPatches[slot].guideShape.zw;
        let variance = max(moments.y / max(moments.x * moments.x, 1e-20) - 1.0, 0.0);
        part = max(part, saturate(1.0 - 3.0 * sqrt(variance / (uniform.scEstimate.x * history))));
    }
    // it disappears at once, and comes back slowly
    scPatches[slot].shown.x = min(mix(scPatches[slot].shown.x, part, max(1.0 / scPatches[slot].count, 0.1)), part);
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

var scScreenOut: texture_storage_2d_array<rgba16float, write>;

// the light of a patch, without what is likely noise
fn scShown(slot: u32) -> array<vec4f, 3> {
    let light = scPatches[slot].filtered;
    let part = scPatches[slot].shown.x;
    return array<vec4f, 3>(light[0] * part, light[1] * part, light[2] * part);
}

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

            // the light at the pixel itself. That of the patches around may be of the other side of a wall
            let own = scFind(position, normal, cascade);
            var luminance = 0.0;
            if (own != 0u) {
                let light = scShown(own - 1u);
                luminance = scLuminance(vec3f(light[0].x, light[1].x, light[2].x));
            }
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
                let light = scShown(found - 1u);
                var weight = (exp(-4.0 * plane * plane) + 1e-3) * (facing * facing * facing * facing + 1e-3);
                if (own != 0u) {
                    let ratio = log((scLuminance(vec3f(light[0].x, light[1].x, light[2].x)) + 1e-4) / (luminance + 1e-4));
                    weight *= exp(-ratio * ratio) + 1e-3;
                }
                sum[0] += light[0] * weight;
                sum[1] += light[1] * weight;
                sum[2] += light[2] * weight;
                total += weight;
            }
            if (total == 0.0) {
                let found = scFindCoarse(position, normal, cascade);
                if (found != 0u) {
                    sum = scShown(found - 1u);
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
// x = the intensity, y = how much the reflections follow the light, z = the distance along each axis at which the
// light has made way for the ambient light, or 0 when it does not
uniform scLit: vec4f;
// xy = the number of low resolution pixels the view spans, z = the offset of their centers
uniform scLitSize: vec4f;
var scScreen: texture_2d_array<f32>;
var scScreenSampler: sampler;
${viewWGSL}
${mathWGSL}

var<private> dScReflectionOcclusion: f32 = 1.0;
// the light at the pixel, and how much of it the reflections take, 0 when there is none
var<private> dScLight: array<vec4f, 3>;
var<private> dScTotal: f32 = 0.0;
var<private> dScReflectionWeight: f32 = 0.0;

// how well the surface of a low resolution pixel fits the one being lit, 0-1
fn scGuideFit(q: vec2i, guide: vec4f, worldNormal: vec3f, tolerance: f32) -> f32 {
    let normal = scOctDecode(guide.xy);
    let position = scViewPosition((vec2f(q) + 0.5) / vec2f(textureDimensions(scScreen)), guide.z);
    let plane = dot(vPositionW - position, normal) / tolerance;
    return select(0.0, exp(-plane * plane) * pow(saturate(dot(normal, worldNormal)), 4.0), guide.w > 0.0);
}

fn scAddTexel(q: vec2i, weight: f32) {
    dScLight[0] += textureLoad(scScreen, q, 0, 0) * weight;
    dScLight[1] += textureLoad(scScreen, q, 1, 0) * weight;
    dScLight[2] += textureLoad(scScreen, q, 2, 0) * weight;
    dScTotal += weight;
}

fn modifyAmbient(ambient: vec3f, worldNormal: vec3f) -> vec3f {
    let size = vec2i(textureDimensions(scScreen));

    // where the view the light was gathered for saw the surface
    let toSurface = vPositionW - uniform.scView[0].xyz;
    let z = max(dot(toSurface, uniform.scView[1].xyz), 1e-4);
    let right = uniform.scView[2];
    let up = uniform.scView[3];
    let lateral = vec2f(dot(toSurface, right.xyz) / dot(right.xyz, right.xyz), dot(toSurface, up.xyz) / dot(up.xyz, up.xyz));
    let ndc = lateral / select(z, 1.0, uniform.scView[1].w > 0.5) - vec2f(right.w, up.w);
    let p = clamp((ndc * vec2f(0.5, -0.5) + 0.5) * uniform.scLitSize.xy - uniform.scLitSize.z, vec2f(-1.0), vec2f(size));
    let base = floor(p);
    let f = p - base;

    var fits = 0.0;
    var weights = vec4f(0.0);
    for (var i = 0; i < 4; i++) {
        let corner = vec2i(i & 1, i >> 1u);
        let q = clamp(vec2i(base) + corner, vec2i(0), size - 1);
        let bilinear = mix(1.0 - f, f, vec2f(corner));
        let guide = textureLoad(scScreen, q, 3, 0);
        let fit = scGuideFit(q, guide, worldNormal, 0.01 * z);

        // a surface none of them fits still takes their light, rather than that of the open sky
        weights[i] = select(0.0, (bilinear.x * bilinear.y + 1e-3) * (fit + 1e-4), guide.w > 0.0);
        fits += bilinear.x * bilinear.y * fit;
    }

    // the sampler blends the light of the two texels of each row, which takes half of the reads
    dScTotal = dot(weights, vec4f(1.0));
    if (dScTotal > 0.0) {
        let rows = vec2f(weights.x + weights.y, weights.z + weights.w);
        let across = weights.yw / max(rows, vec2f(1e-9));
        let first = (base + vec2f(across.x, 0.0) + 0.5) / vec2f(size);
        let second = (base + vec2f(across.y, 1.0) + 0.5) / vec2f(size);
        for (var i = 0; i < 3; i++) {
            dScLight[i] = textureSampleLevel(scScreen, scScreenSampler, first, i, 0.0) * rows.x +
                textureSampleLevel(scScreen, scScreenSampler, second, i, 0.0) * rows.y;
        }
    }

    // something else was in front of the surface, or it was out of view. Often the same surface is found
    // a bit further.
    if (fits < 0.02) {
        for (var i = 0; i < 8 && fits < 0.02; i++) {
            let distance = select(20, 6, i < 4) * select(-1, 1, (i & 1) == 0);
            let q = vec2i(base) + select(vec2i(0, distance), vec2i(distance, 0), (i & 2) == 0);
            if (all(q >= vec2i(0)) && all(q < size)) {
                let fit = scGuideFit(q, textureLoad(scScreen, q, 3, 0), worldNormal, 0.02 * z);
                if (fit > 0.1) {
                    scAddTexel(q, fit);
                    fits = fit;
                }
            }
        }
    }

    // The light fades out toward the end of the last cascade. On average, the surfaces of a large scene hide about a
    // fifth of the sky from each other
    let span = max(abs(toSurface.x), max(abs(toSurface.y), abs(toSurface.z)));
    let fade = select(0.0, saturate(span / max(uniform.scLit.z, 1e-4) * 4.0 - 3.0), uniform.scLit.z > 0.0);
    let distant = ambient * mix(1.0, 0.8, fade);
    if (dScTotal <= 0.0 || fade == 1.0) {
        return distant;
    }

    let scale = uniform.scLit.x / dScTotal;
    dScLight = array<vec4f, 3>(dScLight[0] * scale, dScLight[1] * scale, dScLight[2] * scale);
    dScReflectionWeight = uniform.scLit.y * (1.0 - fade);
    let light = scEvaluate(dScLight, worldNormal);

    // the environment is not reflected where its light does not reach, whatever the intensity
    let reach = saturate(scLuminance(light) / max(scLuminance(ambient) * uniform.scLit.x, 1e-4));
    dScReflectionOcclusion = mix(1.0, reach, dScReflectionWeight);
    return mix(light, distant, fade);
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
var<storage, read> scRing: array<u32>;
var scScreen: texture_2d_array<f32>;
// x = the view, yz = the size of the image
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
    let uv = (vec2f(pixel) + 0.5) / uniform.scDebug.yz;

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
        // the surfaces as the screen pass found them
        let q = vec2i(uv * vec2f(textureDimensions(scScreen)));
        let guide = textureLoad(scScreen, q, 3, 0);
        if (guide.z > 0.0) {
            let position = scViewPosition(uv, guide.z);
            let normal = scOctDecode(guide.xy);
            let cascade = scCascade(position, 0.0);
            if (view == 3) {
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
