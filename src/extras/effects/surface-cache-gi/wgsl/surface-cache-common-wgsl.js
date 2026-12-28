import {
    SC_EMPTY, SC_LEAF, SC_MATERIAL_ALBEDO_MAP, SC_MATERIAL_BAKED, SC_MATERIAL_EMISSIVE_MAP, SC_MATERIAL_TWO_SIDED, SC_STACK
} from '../constants.js';

/**
 * Math shared by the shaders of the surface cache.
 *
 * @ignore
 */
export const mathWGSL = /* wgsl */`
const SC_PI: f32 = 3.14159265359;

fn scLuminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// a normal to the octahedral map, -1..1
fn scOctEncode(n: vec3f) -> vec2f {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let s = select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
    return select((1.0 - abs(p.yx)) * s, p, n.z >= 0.0);
}

fn scOctDecode(e: vec2f) -> vec3f {
    var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n = vec3f(n.xy - select(vec2f(-t), vec2f(t), n.xy >= vec2f(0.0)), n.z);
    return normalize(n);
}

// two directions perpendicular to a normal and to each other (Duff et al. 2017)
fn scTangent(n: vec3f) -> vec3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    return vec3f(1.0 + s * n.x * n.x * a, s * n.x * n.y * a, -s * n.x);
}

fn scHash(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

var<private> scRandomState: u32;

fn scRandom() -> f32 {
    scRandomState = scHash(scRandomState);
    return f32(scRandomState >> 8u) / 16777216.0;
}

// point i of a low discrepancy sequence (Roberts' R2), offset by a seed. The fixed point arithmetic
// keeps its precision however large the index is.
fn scSequence(i: u32, seed: u32) -> vec2f {
    let p = vec2u(seed, scHash(seed)) + i * vec2u(3242174889u, 2447445414u);
    return vec2f(p >> vec2u(8u)) / 16777216.0;
}

// Irradiance divided by PI, which is what the lit shaders call the ambient light, as L1 spherical
// harmonics: a vec4 for each color channel, scaled so that a dot product evaluates them.
//
// That is exact for the light of the whole sky, but the light from a single direction, as of a lamp, is
// spread too wide: a surface facing it gets three quarters of the light, and one along it still a quarter.
// How focused the light is shows in the length of the linear part, and a lobe which gets narrower with it
// takes over, as in Geomerics' reconstruction of the irradiance.
fn scEvaluateChannel(sh: vec4f, n: vec3f) -> f32 {
    let linear = max(sh.x + dot(sh.yzw, n), 0.0);
    let strength = length(sh.yzw);
    let focus = min(strength / max(2.0 * sh.x, 1e-6), 1.0);
    if (focus <= 0.5) {
        return linear;
    }
    let q = 0.5 + 0.5 * dot(sh.yzw, n) / strength;
    let p = 1.0 + 2.0 * focus;
    let a = (1.0 - focus) / (1.0 + focus);
    let lobe = sh.x * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 0.0), p));
    return mix(linear, lobe, 2.0 * focus - 1.0);
}

fn scEvaluate(sh: array<vec4f, 3>, n: vec3f) -> vec3f {
    return vec3f(scEvaluateChannel(sh[0], n), scEvaluateChannel(sh[1], n), scEvaluateChannel(sh[2], n));
}
`;

/**
 * The spatial structure of the surface cache: maps a position and a normal to a patch.
 *
 * Space is divided into cascades of cubic cells around the camera, each cascade with cells twice the
 * size of the previous one, and directions into the 4x4 texels of an octahedral map. The cell and
 * the texel together form the virtual index of a patch, which the lookup buffer maps to its slot in
 * the patch buffer. The cells are fixed in the world: their coordinates wrap around the lookup
 * buffer, so moving the camera moves no data.
 *
 * @ignore
 */
export const gridWGSL = /* wgsl */`
const SC_NULL: u32 = 0u;
const SC_PENDING: u32 = 0xffffffffu;
const SC_INACTIVE: u32 = 0xffffffffu;

// xyz = the position of the camera, w = the size of the cells of the finest cascade
uniform scGrid: vec4f;
// x = the number of cells along each axis, a power of two, y = the number of cascades,
// z = the number of patches, a power of two, less one, w = the frame
uniform scGridSize: vec4f;

fn scFrame() -> u32 {
    return u32(uniform.scGridSize.w);
}

// For how many frames patches which left the view keep the history of those in view.
const SC_RECENTLY_SEEN = 256u;
// After how many frames out of demand patches rest: they keep their light, but trace no rays.
const SC_RESTING = 128u;

// Whether what the uniform rays of a patch bring varies much relative to its mean, given ScPatch.guideShape. Its light
// then comes from few directions, or none of its rays found any yet. Otherwise it comes from all over.
fn scIsVaried(guideShape: vec4f) -> bool {
    return guideShape.w >= 4.0 * guideShape.z * guideShape.z;
}

// Whether the camera sees a patch, given the frame it was last found at a pixel. The passes only look at
// some of the pixels, so that is not every frame.
fn scIsSeen(seen: u32) -> bool {
    return seen != 0u && scFrame() - seen < 16u;
}

// Whether the camera would see a patch if it turned, given that frame. See aroundWGSL.
fn scIsAround(around: f32) -> bool {
    return around > 0.0 && f32(scFrame()) - around < 128.0;
}

fn scRingMask() -> u32 {
    return u32(uniform.scGridSize.z);
}

fn scCellSize(cascade: i32) -> f32 {
    return uniform.scGrid.w * f32(1u << u32(cascade));
}

// The grid is offset, as scenes tend to have surfaces at round coordinates. A surface lying on the
// border between two layers of cells would flicker between their patches.
fn scCell(position: vec3f, cascade: i32) -> vec3i {
    return vec3i(floor(position / scCellSize(cascade) + vec3f(0.4142, 0.3719, 0.4327)));
}

fn scCellInside(cell: vec3i, cascade: i32) -> bool {
    let local = cell - scCell(uniform.scGrid.xyz, cascade) + i32(uniform.scGridSize.x) / 2;
    return all(local >= vec3i(0)) && all(local < vec3i(i32(uniform.scGridSize.x)));
}

// The finest cascade around a position, or -1. The dither, 0-1, moves the border between the
// cascades, which blends them.
fn scCascade(position: vec3f, dither: f32) -> i32 {
    let d = abs(position - uniform.scGrid.xyz);
    let reach = max(d.x, max(d.y, d.z)) / ((uniform.scGridSize.x * 0.5 - 1.0) * uniform.scGrid.w * (1.0 - 0.25 * dither));
    let cascade = max(i32(ceil(log2(max(reach, 1e-6)))), 0);
    return select(-1, cascade, cascade < i32(uniform.scGridSize.y));
}

// The texel of the octahedral map a normal falls on. The rotation takes the axes, which are what most
// normals are close to, far from the borders of the texels, where they would be without it.
fn scAngle(normal: vec3f) -> u32 {
    let n = vec3f(
        dot(vec3f(0.29966, 0.23491, 0.92467), normal),
        dot(vec3f(-0.93493, 0.26536, 0.23557), normal),
        dot(vec3f(-0.19003, -0.93509, 0.29914), normal)
    );
    let t = min(vec2u((scOctEncode(n) * 0.5 + 0.5) * 4.0), vec2u(3u));
    return t.y * 4u + t.x;
}

fn scVirtualCell(cell: vec3i, cascade: i32, angle: u32) -> u32 {
    let res = u32(uniform.scGridSize.x);
    let c = vec3u(cell & vec3i(i32(res) - 1));
    return (((u32(cascade) * res + c.z) * res + c.y) * res + c.x) * 16u + angle;
}

fn scVirtual(position: vec3f, normal: vec3f, cascade: i32) -> u32 {
    return scVirtualCell(scCell(position, cascade), cascade, scAngle(normal));
}

fn scVirtualCascade(index: u32) -> i32 {
    let res = u32(uniform.scGridSize.x);
    return i32(index / (res * res * res * 16u));
}
`;

/**
 * The layout of a patch, SC_PATCH_WORDS long.
 *
 * @param {boolean} atomic - Whether the shader uses the frame of the patches atomically.
 * @returns {string} The declaration.
 * @ignore
 */
export const patchStructWGSL = atomic => /* wgsl */`
struct ScPatch {
    // a point of the patch, which its rays start from. Another point is picked every frame the camera
    // sees the patch, so over time they cover it. The others keep the point a ray first hit
    position: vec3f,
    // the virtual index, or SC_INACTIVE
    cell: u32,
    // the geometric normal at the point
    normal: u32,
    // the frame the patch was last in demand
    demand: ${atomic ? 'atomic<u32>' : 'u32'},
    // the frame the camera last saw the patch
    seen: u32,
    // the frames of history
    count: f32,
    // the light, accumulated over the frames
    light: array<vec4f, 3>,
    // the light, blended with that of the patches around
    filtered: array<vec4f, 3>,
    // x = the recent mean of the luminance of the light, y = its variance, zw = how much of the first two
    // directional lights reaches the patch
    stats: vec4f,
    // where much of the light comes from, which rays are aimed at: xyz = the mean of the points it came from, w = the
    // light, 0 when not known. See ScLobe
    guide: vec4f,
    // x = the mean cosine between the light and the direction to the point, y = the number of samples, z = the recent
    // mean of what a uniform ray brings, w = that of its square
    guideShape: vec4f,
    // x = the part of the filtered light which is shown, less than 1 where it is likely noise. All of it bounces. y = the
    // frame a ray from the camera last found the patch, whichever way the camera looks, 0 for never. z = the frame it last
    // forgot light because something changed, 0 for never
    shown: vec4f
}
`;

/**
 * Declares the patch buffer.
 *
 * @param {boolean} write - Whether the shader writes the patches.
 * @param {boolean} [atomic] - Whether it uses their frame atomically.
 * @returns {string} The declaration.
 * @ignore
 */
export const patchesWGSL = (write, atomic = false) => /* wgsl */`
${patchStructWGSL(atomic)}
var<storage, ${write ? 'read_write' : 'read'}> scPatches: array<ScPatch>;

fn scPackNormal(n: vec3f) -> u32 {
    return pack2x16snorm(scOctEncode(n));
}

fn scUnpackNormal(p: u32) -> vec3f {
    return scOctDecode(unpack2x16snorm(p));
}
`;

/**
 * Declares the lookup buffer, and the lookup of the light at a surface.
 *
 * @param {boolean} atomic - Whether the shader allocates patches.
 * @returns {string} The declaration.
 * @ignore
 */
export const lookupWGSL = atomic => /* wgsl */`
// the slot of each virtual patch in the patch buffer plus one, or SC_NULL
var<storage, ${atomic ? 'read_write' : 'read'}> scLookup: array<${atomic ? 'atomic<u32>' : 'u32'}>;

fn scFindVirtual(index: u32) -> u32 {
    return ${atomic ? 'atomicLoad(&scLookup[index])' : 'scLookup[index]'};
}

// the slot of the patch at a surface plus one, or 0. A patch which has gathered no light yet does not
// count.
fn scFind(position: vec3f, normal: vec3f, cascade: i32) -> u32 {
    let cell = scCell(position, cascade);
    if (!scCellInside(cell, cascade)) {
        return 0u;
    }
    let slot = scFindVirtual(scVirtualCell(cell, cascade, scAngle(normal)));
    if (slot == SC_NULL || slot == SC_PENDING) {
        return 0u;
    }
    return select(0u, slot, scPatches[slot - 1u].count > 0.0);
}

// the slot of the patch at a surface plus one, or that of a coarser cascade, or 0
fn scFindCoarse(position: vec3f, normal: vec3f, first: i32) -> u32 {
    for (var c = first; c < min(first + 3, i32(uniform.scGridSize.y)); c++) {
        let slot = scFind(position, normal, c);
        if (slot != 0u) {
            return slot;
        }
    }
    return 0u;
}
`;

/**
 * Allocation of patches from the ring. The head only moves forward when patches are allocated, and
 * the tail when the patches at it are gone, so both are plain counters, and the slots their values
 * modulo the size of the ring.
 *
 * @ignore
 */
export const allocateWGSL = /* wgsl */`
// [0] = the head, [1] = the tail, [2] and [3] = the range of the patches to process, [4] = the number
// of patches in the range which are not gaps, as of the last frame, [5] = the same, being counted
var<storage, read_write> scRing: array<atomic<u32>>;

// Creates the patch of a virtual index when no other thread does, starting from the light of the patch
// of a coarser or a finer cascade there. Does nothing when the ring is full.
fn scAllocate(index: u32, cascade: i32, position: vec3f, normal: vec3f, seen: u32) {
    if (!atomicCompareExchangeWeak(&scLookup[index], SC_NULL, SC_PENDING).exchanged) {
        return;
    }
    let head = atomicAdd(&scRing[0], 1u);
    // the last part is for the patches the camera sees
    let limit = select(scRingMask(), scRingMask() / 8u * 7u, seen == 0u);
    if (head - atomicLoad(&scRing[1]) > limit) {
        atomicSub(&scRing[0], 1u);
        atomicStore(&scLookup[index], SC_NULL);
        return;
    }

    let slot = head & scRingMask();
    var light = array<vec4f, 3>(vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var source = 0u;
    if (cascade + 1 < i32(uniform.scGridSize.y)) {
        source = scFind(position, normal, cascade + 1);
    }
    if (source == 0u && cascade > 0) {
        source = scFind(position, normal, cascade - 1);
    }
    var count = 0.0;
    var stats = vec4f(0.0);
    var guide = vec4f(0.0);
    var guideShape = vec4f(0.0);
    if (source != 0u) {
        guide = scPatches[source - 1u].guide;
        guideShape = scPatches[source - 1u].guideShape;
        // without what is likely noise, which would spread to all patches made from this one
        let part = scPatches[source - 1u].shown.x;
        light = scPatches[source - 1u].filtered;
        light = array<vec4f, 3>(light[0] * part, light[1] * part, light[2] * part);
        stats = scPatches[source - 1u].stats;
        stats.y = 0.0;
        count = 4.0;
    }

    scPatches[slot].position = position;
    scPatches[slot].cell = index;
    scPatches[slot].normal = scPackNormal(normal);
    atomicStore(&scPatches[slot].demand, scFrame());
    scPatches[slot].seen = seen;
    scPatches[slot].count = count;
    scPatches[slot].light = light;
    scPatches[slot].filtered = light;
    scPatches[slot].stats = stats;
    scPatches[slot].guide = guide;
    scPatches[slot].guideShape = guideShape;
    scPatches[slot].shown = vec4f(1.0, 0.0, 0.0, 0.0);
    atomicStore(&scLookup[index], slot + 1u);
}
`;

/**
 * The world the rays trace, see SurfaceCacheWorld.
 *
 * @param {boolean} compute - True for a compute shader, with groups of 64 threads. The stack of the traversal is
 * then in the memory of the group, which is on the chip, and many times faster than an array of a thread.
 * The shader sets scThread to the index of the thread in the group.
 * @returns {string} The code.
 * @ignore
 */
export const traceWGSL = compute => /* wgsl */`
${compute ? `
var<private> scThread: u32;
var<workgroup> scStack: array<u32, ${SC_STACK * 64}>;
fn scStackIndex(top: u32) -> u32 {
    return top * 64u + scThread;
}
` : `
var<private> scStack: array<u32, ${SC_STACK}>;
fn scStackIndex(top: u32) -> u32 {
    return top;
}
`}
const SC_LEAF: u32 = ${SC_LEAF}u;
const SC_SENTINEL: u32 = 0xffffffffu;
const SC_FAR: f32 = 1e30;
const SC_NO_HIT: u32 = 0xffffffffu;

// the offsets of the leaves of the top level, the instances, the materials and the emissive triangles in
// scWorld
uniform scWorldLayout: vec4f;
// x = the number of emissive triangles, y = the offset of the tree over them in scWorld, z = how far the
// triangles can be off the surfaces the camera sees
uniform scWorldEmissive: vec4f;

// all of the world, see SurfaceCacheWorld for the layout
var<storage, read> scWorld: array<vec4u>;
var scMaterialMaps: texture_2d_array<f32>;
var scMaterialMapsSampler: sampler;

struct ScHit {
    t: f32,
    instance: u32,
    // the offset of the triangle in scWorld
    triangle: u32,
    barycentric: vec2f,
    back: bool
}

struct ScMaterial {
    albedo: vec3f,
    cutoff: f32,
    emissive: vec3f,
    // the flags, with the reflectance of the specular layer as the fraction
    flags: f32,
    layers: vec4f,
    transform: vec4f
}

struct ScSurface {
    position: vec3f,
    // facing the ray
    normal: vec3f,
    albedo: vec3f,
    emissive: vec3f,
    // the area of the lamp the surface is a part of, see scEmissiveWeight, 0 when it is not sampled
    // explicitly
    lampArea: f32,
    // whether the ray hit the back of a one sided surface, which reflects nothing
    black: bool
}

fn scGetMaterial(index: u32) -> ScMaterial {
    let o = u32(uniform.scWorldLayout.z) + index * 4u;
    let a = bitcast<vec4f>(scWorld[o]);
    let b = bitcast<vec4f>(scWorld[o + 1u]);
    return ScMaterial(a.xyz, a.w, b.xyz, b.w, bitcast<vec4f>(scWorld[o + 2u]), bitcast<vec4f>(scWorld[o + 3u]));
}

fn scTriangleUv(triangle: u32, barycentric: vec2f) -> vec2f {
    let a = unpack2x16float(scWorld[triangle].w);
    let b = unpack2x16float(scWorld[triangle + 1u].w);
    let c = unpack2x16float(scWorld[triangle + 2u].w);
    return a + (b - a) * barycentric.x + (c - a) * barycentric.y;
}

fn scMaterialUv(m: ScMaterial, uv: vec2f) -> vec2f {
    return vec2f(dot(m.transform.xy, uv), dot(m.transform.zw, uv)) + m.layers.zw;
}

// the pool stores the square roots of the colors
fn scMaterialMap(uv: vec2f, layer: f32) -> vec4f {
    let texel = textureSampleLevel(scMaterialMaps, scMaterialMapsSampler, uv, i32(layer), 0.0);
    return vec4f(texel.rgb * texel.rgb, texel.a);
}

fn scIsBaked(m: ScMaterial) -> bool {
    return (u32(m.flags) & ${SC_MATERIAL_BAKED}u) != 0u;
}

fn scUnpackRgb9e5(word: u32) -> vec3f {
    return vec3f((vec3u(word) >> vec3u(0u, 9u, 18u)) & vec3u(511u)) * exp2(f32(word >> 27u) - 24.0);
}

fn scMaterialEmissive(m: ScMaterial, uv: vec2f) -> vec3f {
    if ((u32(m.flags) & ${SC_MATERIAL_EMISSIVE_MAP}u) != 0u) {
        return m.emissive * scMaterialMap(uv, m.layers.y).rgb;
    }
    return m.emissive;
}

// Whether the opacity map of an instance cuts a point of a triangle out. A baked triangle only knows how much
// of it is left, so it stops that share of the rays.
fn scIsCutOut(instance: u32, triangle: u32, barycentric: vec2f) -> bool {
    let m = scGetMaterial(scWorld[u32(uniform.scWorldLayout.y) + instance * 4u + 3u].z);
    if (scIsBaked(m)) {
        let random = scHash(bitcast<u32>(barycentric.x) ^ scHash(bitcast<u32>(barycentric.y)));
        return random % 255u >= scWorld[triangle].w >> 24u;
    }
    return scMaterialMap(scMaterialUv(m, scTriangleUv(triangle, barycentric)), m.layers.x).a < m.cutoff;
}

// A ray on its way through the world
struct ScRay {
    origin: vec3f,
    direction: vec3f,
    inverse: vec3f,

    // the same in the space of what is being traced, the world or an instance
    localOrigin: vec3f,
    localDirection: vec3f,
    localInverse: vec3f,

    // the closest surface so far
    hit: ScHit,
    // whether any surface will do
    anyHit: bool,
    // whether it starts at a patch, see scStartRay
    leaving: bool,
    done: bool,

    // the entries on the stack, and the node or leaf to visit next
    top: u32,
    node: u32,

    // the instance being traced
    inside: bool,
    instance: u32,
    cutout: bool,
    // how far the ray passes through its backs
    passed: f32,
    nodeBase: u32,
    triangleBase: u32
}

// Starts a ray, looking for the closest surface along it, or with anyHit any surface. The distance of the
// hit is in lengths of the direction, tMax when there is none.
//
// The patches are on the surfaces the camera sees, and the coarse triangles which stand for those in large scenes can
// be in front of them. So a ray leaving a patch passes through the backs of triangles which are about as close
// as those are inaccurate.
fn scStartRay(ray: ptr<function, ScRay>, origin: vec3f, direction: vec3f, tMax: f32, anyHit: bool, leaving: bool) {
    let safe = select(direction, vec3f(1e-8), abs(direction) < vec3f(1e-8));
    ray.origin = origin;
    ray.direction = safe;
    ray.inverse = 1.0 / safe;
    ray.localOrigin = origin;
    ray.localDirection = safe;
    ray.localInverse = 1.0 / safe;
    ray.hit = ScHit(tMax, SC_NO_HIT, 0u, vec2f(0.0), false);
    ray.anyHit = anyHit;
    ray.leaving = leaving;
    ray.done = false;
    ray.top = 0u;
    ray.node = 0u;
    ray.inside = false;
    ray.nodeBase = 0u;
}

// Takes a ray a number of steps further, or until it is done. A step visits a node, enters an instance, or
// tests a triangle. The threads of a group run in lockstep while their rays are at different kinds of
// steps, so for all of them to wait for the memory just once, each kind reads the same four vectors.
fn scAdvanceRay(ray: ptr<function, ScRay>, steps: u32) {
    let entries = u32(uniform.scWorldLayout.x);
    for (var i = 0u; i < steps; i++) {
        let leaf = (ray.node & SC_LEAF) != 0u;
        let index = ray.node & 0x0fffffffu;
        let o = select(ray.nodeBase + index * 4u, select(entries + index * 4u, ray.triangleBase + index * 3u, ray.inside), leaf);
        let w0 = scWorld[o];
        let w1 = scWorld[o + 1u];
        let w2 = scWorld[o + 2u];
        let w3 = scWorld[o + 3u];

        var pop = false;
        if (!leaf) {
            // the distances to the planes of the four boxes, see WideBvh for the layout
            let exponents = (vec3u(w0.w) >> vec3u(0u, 8u, 16u)) & vec3u(255u);
            let scale = bitcast<vec3f>(exponents << vec3u(23u)) * ray.localInverse;
            let start = (bitcast<vec3f>(w0.xyz) - ray.localOrigin) * ray.localInverse;
            let x0 = vec4f(unpack4xU8(w1.x)) * scale.x + start.x;
            let y0 = vec4f(unpack4xU8(w1.y)) * scale.y + start.y;
            let z0 = vec4f(unpack4xU8(w1.z)) * scale.z + start.z;
            let x1 = vec4f(unpack4xU8(w1.w)) * scale.x + start.x;
            let y1 = vec4f(unpack4xU8(w2.x)) * scale.y + start.y;
            let z1 = vec4f(unpack4xU8(w2.y)) * scale.z + start.z;
            let near = max(max(min(x0, x1), min(y0, y1)), max(min(z0, z1), vec4f(0.0)));
            let far = min(min(max(x0, x1), max(y0, y1)), min(max(z0, z1), vec4f(ray.hit.t)));

            // the margin keeps the rounding from missing the flat boxes of planes
            var refs = w3;
            var t = select(vec4f(SC_FAR), near, (near <= far * 1.000001) & (refs != vec4u(${SC_EMPTY}u)));

            // sort the children, the closest last
            if (t.x < t.y) { t = t.yxzw; refs = refs.yxzw; }
            if (t.z < t.w) { t = t.xywz; refs = refs.xywz; }
            if (t.x < t.z) { t = t.zyxw; refs = refs.zyxw; }
            if (t.y < t.w) { t = t.xwzy; refs = refs.xwzy; }
            if (t.y < t.z) { t = t.xzyw; refs = refs.xzyw; }

            if (t.w == SC_FAR) {
                pop = true;
            } else {
                // the closest first, the others later
                ray.node = refs.w;
                if (t.x != SC_FAR && ray.top < ${SC_STACK}u) {
                    scStack[scStackIndex(ray.top)] = refs.x;
                    ray.top++;
                }
                if (t.y != SC_FAR && ray.top < ${SC_STACK}u) {
                    scStack[scStackIndex(ray.top)] = refs.y;
                    ray.top++;
                }
                if (t.z != SC_FAR && ray.top < ${SC_STACK}u) {
                    scStack[scStackIndex(ray.top)] = refs.z;
                    ray.top++;
                }
            }
        } else if (!ray.inside) {
            if (ray.top >= ${SC_STACK}u) {
                // no room to find the way back
                pop = true;
            } else {
                // continue in the space of the instance, at a part of its mesh. The direction is not
                // normalized, so distances along the ray stay the same
                let r0 = bitcast<vec4f>(w0);
                let r1 = bitcast<vec4f>(w1);
                let r2 = bitcast<vec4f>(w2);
                let p = vec4f(ray.origin, 1.0);
                ray.localOrigin = vec3f(dot(r0, p), dot(r1, p), dot(r2, p));
                ray.localDirection = vec3f(dot(r0.xyz, ray.direction), dot(r1.xyz, ray.direction), dot(r2.xyz, ray.direction));
                ray.localInverse = 1.0 / select(ray.localDirection, vec3f(1e-8), abs(ray.localDirection) < vec3f(1e-8));
                ray.instance = w3.x & 0x7fffffu;
                ray.cutout = (w3.x & 0x80000000u) != 0u;
                let code = (w3.x >> 23u) & 255u;
                ray.passed = select(0.0, exp2((f32(code) - 1.0) / 8.0 - 10.0), ray.leaving && code != 0u);
                ray.node = w3.y;
                ray.nodeBase = w3.z;
                ray.triangleBase = w3.w;
                ray.inside = true;
                scStack[scStackIndex(ray.top)] = SC_SENTINEL;
                ray.top++;
            }
        } else {
            let e1 = bitcast<vec3f>(w1.xyz);
            let e2 = bitcast<vec3f>(w2.xyz);
            let h = cross(ray.localDirection, e2);
            let det = dot(e1, h);
            let s = ray.localOrigin - bitcast<vec3f>(w0.xyz);
            let q = cross(s, e1);
            let uvt = vec3f(dot(s, h), dot(ray.localDirection, q), dot(e2, q)) / det;
            if (det != 0.0 && uvt.x >= 0.0 && uvt.y >= 0.0 && uvt.x + uvt.y <= 1.0 && uvt.z > select(0.0, ray.passed, det < 0.0) && uvt.z < ray.hit.t) {
                if (!ray.cutout || !scIsCutOut(ray.instance, o, uvt.xy)) {
                    ray.hit = ScHit(uvt.z, ray.instance, o, uvt.xy, det < 0.0);
                    if (ray.anyHit) {
                        ray.done = true;
                        return;
                    }
                }
            }

            // the next triangle of the leaf
            if ((ray.node & 0x70000000u) != 0u) {
                ray.node = ray.node - 0x10000000u + 1u;
            } else {
                pop = true;
            }
        }

        if (pop) {
            if (ray.top == 0u) {
                ray.done = true;
                return;
            }
            ray.top--;
            ray.node = scStack[scStackIndex(ray.top)];
            if (ray.node == SC_SENTINEL) {
                ray.inside = false;
                ray.nodeBase = 0u;
                ray.localOrigin = ray.origin;
                ray.localDirection = ray.direction;
                ray.localInverse = ray.inverse;
                if (ray.top == 0u) {
                    ray.done = true;
                    return;
                }
                ray.top--;
                ray.node = scStack[scStackIndex(ray.top)];
            }
        }
    }
}

fn scTrace(origin: vec3f, direction: vec3f, tMax: f32, anyHit: bool) -> ScHit {
    var ray: ScRay;
    scStartRay(&ray, origin, direction, tMax, anyHit, false);
    scAdvanceRay(&ray, 4096u);
    return ray.hit;
}

fn scVisible(origin: vec3f, direction: vec3f, tMax: f32) -> bool {
    return scTrace(origin, direction, tMax, true).instance == SC_NO_HIT;
}

fn scGetSurface(hit: ScHit, origin: vec3f, direction: vec3f) -> ScSurface {
    let o = u32(uniform.scWorldLayout.y) + hit.instance * 4u;
    let info = scWorld[o + 3u];
    let m = scGetMaterial(info.z);

    // the normal takes the inverse transpose of the transform to world space
    let e1 = bitcast<vec3f>(scWorld[hit.triangle + 1u].xyz);
    let e2 = bitcast<vec3f>(scWorld[hit.triangle + 2u].xyz);
    let n = cross(e1, e2);
    let normal = normalize(bitcast<vec3f>(scWorld[o].xyz) * n.x + bitcast<vec3f>(scWorld[o + 1u].xyz) * n.y + bitcast<vec3f>(scWorld[o + 2u].xyz) * n.z);

    var surface: ScSurface;
    surface.position = origin + direction * hit.t;
    surface.normal = select(normal, -normal, dot(normal, direction) > 0.0);
    surface.black = hit.back && (u32(m.flags) & ${SC_MATERIAL_TWO_SIDED}u) == 0u;
    if (surface.black) {
        return surface;
    }

    surface.lampArea = bitcast<f32>(info.w);
    if (scIsBaked(m)) {
        let color = unpack4x8unorm(scWorld[hit.triangle].w).rgb;
        surface.albedo = min(color * color, vec3f(0.95));
        surface.emissive = scUnpackRgb9e5(scWorld[hit.triangle + 1u].w);
        return surface;
    }

    let uv = scMaterialUv(m, scTriangleUv(hit.triangle, hit.barycentric));
    surface.albedo = m.albedo;
    if ((u32(m.flags) & ${SC_MATERIAL_ALBEDO_MAP}u) != 0u) {
        surface.albedo *= scMaterialMap(uv, m.layers.x).rgb;
    }
    // the specular layer reflects its share, white, and lets the rest through. The cache cannot tell where to.
    surface.albedo = mix(surface.albedo, vec3f(1.0), fract(m.flags));
    // light bounces between surfaces reflecting all of it forever
    surface.albedo = min(surface.albedo, vec3f(0.95));
    surface.emissive = scMaterialEmissive(m, uv);
    return surface;
}
`;

/**
 * Sampling of the emissive triangles, by the tree over them, see SurfaceCacheLightTree.
 *
 * @ignore
 */
export const emissiveWGSL = /* wgsl */`
// How far the surroundings of a lamp reach, which stop the light of those in a housing
uniform scLampReach: f32;

// The light from a node of the tree a point may receive, up to scale: its power over the squared distance,
// with the largest cosines at both ends the bounds of the node allow. The cosine at the point is the
// response of the spherical harmonics, which also collect light along the surface.
fn scLightImportance(o: u32, position: vec3f, normal: vec3f) -> f32 {
    let sphere = bitcast<vec4f>(scWorld[o]);
    let info = scWorld[o + 1u];
    let toLight = sphere.xyz - position;
    let d2 = dot(toLight, toLight);
    let near = sphere.w + uniform.scLampReach;
    let power = bitcast<f32>(select(info.y, info.x, d2 < near * near));
    let r2 = max(sphere.w * sphere.w, 1e-12);
    if (d2 <= r2) {
        return power / r2;
    }

    // the angle the sphere takes up
    let direction = toLight * inverseSqrt(d2);
    let sin2 = r2 / d2;
    let sinBound = sqrt(sin2);
    let cosBound = sqrt(1.0 - sin2);

    let cosSurface = dot(normal, direction);
    var received = 1.0;
    if (cosSurface < cosBound) {
        received = cosSurface * cosBound + sqrt(max(1.0 - cosSurface * cosSurface, 0.0)) * sinBound;
        if (received <= 0.0) {
            return 0.0;
        }
    }

    // the cone of the normals, widened by that angle
    let axis = vec2f(vec2u(info.z, info.z >> 11u) & vec2u(2047u)) / 2047.0 * 2.0 - 1.0;
    let cosCone = f32(info.z >> 22u) / 1023.0 * 2.0 - 1.0;
    let cosAxis = -dot(scOctDecode(axis), direction);
    var emitted = 1.0;
    if (cosAxis < cosCone) {
        let sinCone = sqrt(max(1.0 - cosCone * cosCone, 0.0));
        let sinAxis = sqrt(max(1.0 - cosAxis * cosAxis, 0.0));
        let cosine = cosAxis * cosCone + sinAxis * sinCone;
        if (cosine < cosBound) {
            let sine = sinAxis * cosCone - cosAxis * sinCone;
            emitted = cosine * cosBound + sine * sinBound;
            if (emitted <= 0.0) {
                return 0.0;
            }
        }
    }
    return power * (1.0 + 2.0 * received) * emitted / (3.0 * d2);
}

// Picks an emissive triangle for a point, given a number from 0 to 1. Returns its index, and the
// probability of picking it, 0 when none may light the point.
fn scPickEmissive(position: vec3f, normal: vec3f, random: f32, probability: ptr<function, f32>) -> u32 {
    let base = u32(uniform.scWorldEmissive.y);
    var u = random;
    var node = 0u;
    *probability = 1.0;
    for (var i = 0u; i < 64u; i++) {
        let o = base + node * 4u;
        let first = scLightImportance(o, position, normal);
        let total = first + scLightImportance(o + 2u, position, normal);
        if (total <= 0.0) {
            break;
        }
        let split = first / total;
        let second = u >= split;
        let part = select(split, 1.0 - split, second);
        u = min(select(u, u - split, second) / part, 0.99999994);
        *probability *= part;
        node = scWorld[o + select(1u, 3u, second)].w;
        if ((node & SC_LEAF) != 0u) {
            return node & 0x0fffffffu;
        }
    }
    *probability = 0.0;
    return 0u;
}

// Rays over the hemisphere and samples of the lamps both find an emissive surface, so the two share it:
// close to a large lamp the rays are the better ones, and further away the samples. Any split is correct
// as long as both agree on it, so instead of the actual densities, those of the rays are compared to
// sampling the one lamp evenly, by the power heuristic. This is the share of the samples, which is none for
// what is not sampled.
fn scEmissiveWeight(rays: f32, d2: f32, cosine: f32, lampArea: f32) -> f32 {
    let ratio = rays / (2.0 * SC_PI) * cosine * lampArea / d2;
    return select(1.0 / (1.0 + ratio * ratio), 0.0, lampArea <= 0.0);
}

struct ScEmissiveSample {
    // the light over the area the sample stands for, by the cosine at the lamp and the distance, which
    // makes it the light by the solid angle
    light: vec3f,
    direction: vec3f,
    distance: f32
}

// A sample of the light of the lamps at a point, without their shadows.
fn scSampleLamp(position: vec3f, normal: vec3f, random: vec3f, rays: f32) -> ScEmissiveSample {
    var probability: f32;
    let triangle = scPickEmissive(position, normal, random.x, &probability);
    if (probability <= 0.0) {
        return ScEmissiveSample(vec3f(0.0), normal, 0.0);
    }

    let o = u32(uniform.scWorldLayout.w) + triangle * 4u;
    let a = scWorld[o];
    let b = scWorld[o + 1u];
    let c = scWorld[o + 2u];
    let d = scWorld[o + 3u];
    let e1 = bitcast<vec3f>(b.xyz);
    let e2 = bitcast<vec3f>(c.xyz);
    let r = sqrt(random.y);
    let barycentric = vec2f(r * (1.0 - random.z), r * random.z);

    let toLight = bitcast<vec3f>(a.xyz) + e1 * barycentric.x + e2 * barycentric.y - position;
    let d2 = max(dot(toLight, toLight), 1e-8);
    let distance = sqrt(d2);
    let direction = toLight / distance;
    let m = scGetMaterial(d.y);

    // twice the area of the triangle, by the cosine
    var facing = -dot(cross(e1, e2), direction);
    if ((u32(m.flags) & ${SC_MATERIAL_TWO_SIDED}u) != 0u) {
        facing = abs(facing);
    }
    if (facing <= 0.0 || dot(direction, normal) <= 0.0) {
        return ScEmissiveSample(vec3f(0.0), direction, distance);
    }

    var emissive: vec3f;
    if (scIsBaked(m)) {
        emissive = scUnpackRgb9e5(d.x);
    } else {
        let uv0 = unpack2x16float(d.x);
        let uv = uv0 + (unpack2x16float(b.w) - uv0) * barycentric.x + (unpack2x16float(c.w) - uv0) * barycentric.y;
        emissive = scMaterialEmissive(m, scMaterialUv(m, uv));
    }
    let weight = scEmissiveWeight(rays, d2, facing / length(cross(e1, e2)), bitcast<f32>(a.w));
    return ScEmissiveSample(emissive * (facing * 0.5 / (d2 * probability) * weight), direction, distance);
}

// The same, picked out of a few by the light they bring. This evens out what the bounds of the tree leave,
// for a fraction of the cost of tracing more rays. The number from 0 to 1 decides on the lamps.
fn scSampleEmissive(position: vec3f, normal: vec3f, random: f32, rays: f32) -> ScEmissiveSample {
    const count = 4;
    var picked = ScEmissiveSample(vec3f(0.0), normal, 0.0);
    var pickedWeight = 0.0;
    var total = 0.0;
    for (var i = 0; i < count; i++) {
        let lamp = scSampleLamp(position, normal, vec3f((f32(i) + random) / f32(count), scRandom(), scRandom()), rays);
        let weight = scLuminance(lamp.light) * (1.0 + 2.0 * dot(lamp.direction, normal));
        total += weight;
        if (weight > 0.0 && scRandom() * total < weight) {
            picked = lamp;
            pickedWeight = weight;
        }
    }
    picked.light *= total / (f32(count) * max(pickedWeight, 1e-20));
    return picked;
}
`;

/**
 * The view of the camera, and the surfaces its depth holds.
 *
 * @ignore
 */
export const viewWGSL = /* wgsl */`
// [0] = xyz the position of the camera, w = the far clip distance; [1] = xyz its forward direction,
// w = 1 when orthographic; [2] and [3] = xyz its right and up directions scaled to the edge of the
// view, w = the offset of the center of the view. It is the view the depth was rendered with, which for
// the lit materials can be that of the last frame.
uniform scView: array<vec4f, 4>;

fn scViewPosition(uv: vec2f, z: f32) -> vec3f {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let lateral = uniform.scView[2].xyz * (ndc.x + uniform.scView[2].w) + uniform.scView[3].xyz * (ndc.y + uniform.scView[3].w);
    return uniform.scView[0].xyz + uniform.scView[1].xyz * z + lateral * select(z, 1.0, uniform.scView[1].w > 0.5);
}
`;

/**
 * The surfaces the depth of the prepass holds.
 *
 * @ignore
 */
export const depthWGSL = /* wgsl */`
var scDepth: texture_2d<uff>;
// x = the size of a block of pixels, yz = the number of blocks, w = 1 when the depth is stored as its
// reciprocal
uniform scScreenSize: vec4f;

fn scDepthAt(pixel: vec2i) -> f32 {
    let depth = textureLoad(scDepth, clamp(pixel, vec2i(0), vec2i(textureDimensions(scDepth)) - 1), 0).r;
    return select(depth, 1.0 / max(depth, 1e-12), uniform.scScreenSize.w > 0.5);
}

fn scDepthIsSurface(z: f32) -> bool {
    return z > 0.0 && z < uniform.scView[0].w * 0.999;
}

fn scPixelPosition(pixel: vec2i, z: f32) -> vec3f {
    return scViewPosition((vec2f(pixel) + 0.5) / vec2f(textureDimensions(scDepth)), z);
}

// The offset between a pixel and its neighbor along an axis, on the side which is on the same surface:
// the one whose depths extrapolate to that of the pixel. The reciprocal of the depth of a plane is
// linear on the screen.
fn scPixelDelta(pixel: vec2i, axis: vec2i, z: f32, position: vec3f) -> vec3f {
    let a1 = scDepthAt(pixel - axis);
    let a2 = scDepthAt(pixel - axis * 2);
    let b1 = scDepthAt(pixel + axis);
    let b2 = scDepthAt(pixel + axis * 2);
    let ea = abs(2.0 / a1 - 1.0 / a2 - 1.0 / z);
    let eb = abs(2.0 / b1 - 1.0 / b2 - 1.0 / z);
    if (ea < eb) {
        return position - scPixelPosition(pixel - axis, a1);
    }
    return scPixelPosition(pixel + axis, b1) - position;
}

// the geometric normal at a pixel, facing the camera
fn scPixelNormal(pixel: vec2i, z: f32, position: vec3f) -> vec3f {
    let dx = scPixelDelta(pixel, vec2i(1, 0), z, position);
    let dy = scPixelDelta(pixel, vec2i(0, 1), z, position);
    let n = normalize(cross(dy, dx));
    let toCamera = select(uniform.scView[0].xyz - position, -uniform.scView[1].xyz, uniform.scView[1].w > 0.5);
    return select(-n, n, dot(n, toCamera) > 0.0);
}
`;

/**
 * The light of the sky.
 *
 * @ignore
 */
export const skyWGSL = /* wgsl */`
// x = 1 to sample the environment atlas, y = its encoding, z = its intensity
uniform scSky: vec4f;
// the light of the sky without an atlas
uniform scSkyColor: vec4f;
uniform scSkyRotation: mat3x3f;
var scSkyAtlas: texture_2d<f32>;
var scSkyAtlasSampler: sampler;

fn scDecodeSky(raw: vec4f) -> vec3f {
    switch (i32(uniform.scSky.y)) {
        case 1: {
            return pow(raw.rgb, vec3f(2.2));
        }
        case 2: {
            let c = (8.0 * raw.a) * raw.rgb;
            return c * c;
        }
        case 3: {
            let c = raw.rgb * (-raw.a * 7.0 + 8.0);
            return c * c;
        }
        case 4: {
            return select(vec3f(0.0), raw.rgb * exp2(raw.a * 255.0 - 128.0), raw.a != 0.0);
        }
        default: {
            return raw.rgb;
        }
    }
}

// The light from a direction. The atlas holds the sky for reflections of increasing roughness, and this takes a
// slightly rough one: smoother ones make the rays noisier, and rougher ones spread the light of the sky below
// the horizon.
fn scSkyLight(direction: vec3f) -> vec3f {
    if (uniform.scSky.x < 0.5) {
        return uniform.scSkyColor.rgb;
    }
    let d = normalize(direction * uniform.scSkyRotation) * vec3f(-1.0, 1.0, 1.0);
    let angle = select(0.0, atan2(d.x, d.z), any(d.xz != vec2f(0.0)));
    let uv = vec2f(angle / (2.0 * SC_PI) + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) / SC_PI);
    let level = 1.0 / 4.0;
    let seam = 1.0 / 512.0;
    let rect = vec4f(0.0, 1.0 - level, level, level * 0.5);
    let atlasUv = mix(rect.xy + seam, rect.xy + rect.zw - seam, uv);
    return scDecodeSky(textureSampleLevel(scSkyAtlas, scSkyAtlasSampler, atlasUv, 0.0)) * uniform.scSky.z;
}
`;
