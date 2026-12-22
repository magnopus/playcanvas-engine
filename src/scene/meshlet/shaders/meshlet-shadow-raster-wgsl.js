import {
    CUT_BUDGET, INDIRECT_DRAW_U32S, MESHLET_COUNTER as C, MESHLET_COUNTER_U32S, MESHLET_CULL_SLICE, MESHLET_MAX_DRAW_VERTICES,
    MESHLET_GPU_COUNT_BITS, OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS, SHADOW_RASTER as R
} from '../constants.js';
import { meshletDispatchArgsWGSL, meshletDispatchGroupWGSL, meshletStridedMainWGSL } from './meshlet-cull-common-wgsl.js';
import {
    meshletDecodeDrawIndexWGSL, meshletFetchVertexWGSL, meshletObjectDataWGSL, meshletPageLayoutWGSL,
    meshletRecordPoolWGSL, meshletRecordsWGSL, meshletStructsWGSL
} from './meshlet-page-wgsl.js';
import { MAX_SHADOW_REFRESHES } from './meshlet-shadow-probe-wgsl.js';

// First words are read back once per batch. Each page then has its record and triangle
// costs, the next index to emit, and the first index for the current world's draw.
const pageState = /* wgsl */ `
    var<storage, read_write> shadowState : array<atomic<u32>>;
    fn pageRow(i: u32) -> u32 { return ${R.HEADER_WORDS}u + ${R.PAGE_WORDS}u * i; }
`;

export const shadowMaskWGSL = /* wgsl */ `
    ${pageState}
    var<storage, read_write> shadowMasks : array<vec2u>;
`;

// The probe has already copied every world's traversal counters into the readback buffer.
// Reject the batch if a cut was incomplete. Otherwise admit whole pages in receiver order.
export const shadowAdmitWGSL = /* wgsl */ `
    ${pageState}
    var<storage, read> shadowCuts : array<u32>;
    uniform worldCount: u32;
    uniform shadowCount: u32;
    uniform triangleLimit: u32;
    uniform copyLimit: u32;

    @compute @workgroup_size(1)
    fn main() {
        for (var w = 0u; w < uniform.worldCount; w++) {
            let b = w * ${MESHLET_COUNTER_U32S}u;
            if ((shadowCuts[b + ${C.ROOT_UNREADY_INSTANCES}u] | shadowCuts[b + ${C.ROOT_REJECTED_INSTANCES}u] |
                 shadowCuts[b + ${C.CUT_QUEUE_REJECTED}u] | shadowCuts[b + ${CUT_BUDGET.REJECTED_RECORDS}u] |
                 shadowCuts[b + ${C.RECORD_DEMAND}u]) != 0u) { return; }
        }
        var copies = 0u;
        var triangles = 0u;
        var pages = 0u;
        for (var i = 0u; i < uniform.shadowCount; i++) {
            let row = pageRow(i);
            let n = atomicLoad(&shadowState[row]);
            let t = atomicLoad(&shadowState[row + 1u]);
            if (n <= uniform.copyLimit - copies && t <= uniform.triangleLimit - triangles) {
                // One-based cursors distinguish a rejected page from index zero.
                atomicStore(&shadowState[row + 2u], triangles * 3u + 1u);
                atomicStore(&shadowState[row + 3u], triangles * 3u + 1u);
                atomicOr(&shadowState[${R.ADMITTED_MASK}u + (i >> 5u)], 1u << (i & 31u));
                copies += n;
                triangles += t;
                pages++;
            }
        }
        atomicStore(&shadowState[${R.PAGES}u], pages);
        atomicStore(&shadowState[${R.COPIES}u], copies);
        atomicStore(&shadowState[${R.TRIANGLES}u], triangles);
    }
`;

export const shadowEmitWGSL = /* wgsl */ `
    ${meshletStructsWGSL}
    ${meshletRecordPoolWGSL}
    ${meshletRecordsWGSL('read_write')}
    ${pageState}
    ${meshletDispatchGroupWGSL}
    var<storage, read> shadowMasks : array<vec2u>;
    var<storage, read> selectedMeshlets : array<vec2u>;
    var<storage, read> shadowSelection : array<u32>;
    var<storage, read_write> counters : array<atomic<u32>>;

    fn meshletItemGroups() -> u32 {
        return (shadowSelection[${C.SELECTED}u] + ${MESHLET_CULL_SLICE - 1}u) / ${MESHLET_CULL_SLICE}u;
    }
    ${meshletStridedMainWGSL(MESHLET_CULL_SLICE)}

    fn meshletItem(group: vec3u, lane: vec3u) {
        let j = meshletGroupIndex(group) * ${MESHLET_CULL_SLICE}u + lane.x;
        if (j >= shadowSelection[${C.SELECTED}u] || j >= arrayLength(&shadowMasks)) { return; }
        let mask = shadowMasks[j];
        if (all(mask == vec2u(0u))) { return; }
        let selected = selectedMeshlets[j];
        let count = meshletTriangleCount(selected.y) * 3u;
        for (var halfIndex = 0u; halfIndex < 2u; halfIndex++) {
            var bits = mask[halfIndex];
            while (bits != 0u) {
                let tile = halfIndex * 32u + firstTrailingBit(bits);
                bits &= bits - 1u;
                let cursor = pageRow(tile) + 2u;
                if (atomicLoad(&shadowState[cursor]) != 0u) {
                    let offset = atomicAdd(&shadowState[cursor], count) - 1u;
                    let record = atomicAdd(&counters[${C.RECORDS}u], 1u);
                    // The depth-only variant uses the bucket word for the tile index.
                    records[record] = MeshletRecord(selected.x, selected.y, offset, tile);
                }
            }
        }
    }
`;

export const shadowDrawArgsWGSL = /* wgsl */ `
    ${pageState}
    uniform shadowCount: u32;
    uniform firstSlot: u32;
    var<storage, read_write> indirectDraw : array<u32>;
    @compute @workgroup_size(${MAX_SHADOW_REFRESHES})
    fn main(@builtin(local_invocation_index) i: u32) {
        if (i >= uniform.shadowCount) { return; }
        let row = pageRow(i);
        let start = atomicLoad(&shadowState[row + 3u]);
        let end = atomicLoad(&shadowState[row + 2u]);
        let base = (uniform.firstSlot + i) * ${INDIRECT_DRAW_U32S}u;
        indirectDraw[base] = end - start;
        indirectDraw[base + 1u] = 1u;
        indirectDraw[base + 2u] = max(start, 1u) - 1u;
        indirectDraw[base + 3u] = 0u;
        indirectDraw[base + 4u] = 0u;
        atomicStore(&shadowState[row + 3u], end);
        atomicAdd(&shadowState[${R.INDICES}u], end - start);
    }
`;

export const shadowDepthVS = /* wgsl */ `
    ${meshletStructsWGSL}
    uniform pageSizeWords : u32;
    uniform shadowTiles: array<vec4f, ${MAX_SHADOW_REFRESHES}>;
    uniform shadowRight: vec3f;
    uniform shadowUp: vec3f;
    uniform shadowZ: vec4f;
    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}
    var<storage, read> pagePool : array<u32>;
    ${meshletDecodeDrawIndexWGSL}
    ${meshletPageLayoutWGSL}
    ${meshletFetchVertexWGSL}

    @vertex
    fn vertexMain(input: VertexInput) -> VertexOutput {
        let v = meshletFetchVertex(input.vertexIndex, uniform.pageSizeWords);
        let local = meshletPagePosition(v.pageLayout, v.vertex, v.primitive.gridOrigin, v.primitive.gridStep);
        let p = meshletInstanceMatrix(v.instance) * vec4f(local, 1.0);
        let tile = uniform.shadowTiles[records[input.vertexIndex >> 8u].bucket];
        let xy = vec2f(dot(p.xyz, uniform.shadowRight), dot(p.xyz, uniform.shadowUp));
        var output: VertexOutput;
        // Apply the same correction as directional shadow draws. The length
        // of the depth gradient converts metres to normalized scratch depth.
        let z = dot(p, uniform.shadowZ) + meshletShadowOffset(v) * length(uniform.shadowZ.xyz);
        output.position = vec4f((xy - tile.xy) / tile.z, z, 1.0);
        return output;
    }
`;

export const shadowDepthPS = /* wgsl */ `
    ${meshletStructsWGSL}
    @fragment
    fn fragmentMain(input: FragmentInput) -> FragmentOutput {
        var output: FragmentOutput;
        output.color = vec4f(0.0);
        return output;
    }
`;

// Sample the scratch atlas on an eight-texel grid after all worlds. Keep validation
// separate from the raster timestamp. A rejected or unused page must still be clear.
export const shadowCheckWGSL = /* wgsl */ `
    ${pageState}
    var shadowDepth: texture_depth_2d;
    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) id: vec3u) {
        let xy = id.xy * 8u + 4u;
        let tile = xy.x / ${R.TILE}u + (xy.y / ${R.TILE}u) * ${R.GRID}u;
        if (textureLoad(shadowDepth, vec2i(xy), 0) < 1.0) {
            let rejected = atomicLoad(&shadowState[pageRow(tile) + 2u]) == 0u;
            atomicAdd(&shadowState[select(${R.DEPTH_SAMPLES}u, ${R.STRAY_SAMPLES}u, rejected)], 1u);
        }
    }
`;

// ---------------------------------------------------------------------------------------------
// Compute raster (MeshletShadowRaster#rasterMode 'compute'). Instead of expanding indices into an
// arena and drawing each page through its own viewport, one workgroup per (meshlet, page) record
// rasterizes the meshlet's triangles straight into a u32 scratch: one 128x128 block of
// light-space depth bits per scheduled page, in batch order, with the rows of the hardware
// path's RENDERTARGET_ORIGIN_BOTTOM atlas (row 0 is the page's +up edge). Depth is positive, so
// its bits order like the depth and atomicMin keeps the nearest, as the hardware LESSEQUAL test
// does. The publish and validation passes read the scratch in place of the depth texture.
// ---------------------------------------------------------------------------------------------

const PAGE_TEXELS = R.TILE * R.TILE;
// the bits of depth 1.0, the cleared (empty) value, as the hardware path clears its depth to 1
const EMPTY_DEPTH = 0x3F800000;
// a triangle covering more pixel centres than this is rasterized by the whole workgroup
const LARGE_TRIANGLE_PIXELS = 64;
const MAX_TRIANGLES = (1 << MESHLET_GPU_COUNT_BITS) - 1;

/**
 * Clears the scratch blocks of the batch's scheduled pages to the empty depth. Dispatched
 * (PAGE_TEXELS / 256, shadowCount).
 *
 * @ignore
 */
export const shadowScratchClearWGSL = /* wgsl */ `
    uniform shadowCount: u32;
    var<storage, read_write> shadowScratch: array<u32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) id: vec3u) {
        if (id.y >= uniform.shadowCount) { return; }
        shadowScratch[id.y * ${PAGE_TEXELS}u + id.x] = ${EMPTY_DEPTH}u;
    }
`;

/**
 * One workgroup per record the emit pass wrote for the current world.
 *
 * @ignore
 */
export const shadowComputeArgsWGSL = /* wgsl */ `
    uniform dispatchSlot: u32;
    uniform copyLimit: u32;
    var<storage, read> counters: array<u32>;
    var<storage, read_write> indirectDispatch: array<u32>;
    ${meshletDispatchArgsWGSL}

    @compute @workgroup_size(1)
    fn main() {
        meshletWriteDispatch(uniform.dispatchSlot, min(counters[${C.RECORDS}u], uniform.copyLimit));
    }
`;

/**
 * The compute micro-rasterizer. The lanes transform the meshlet's vertices into the page's pixel
 * space (snapped to 1/256 pixel, as the hardware snaps to its sub-pixel grid) and its normalized
 * depth, with the hardware path's error offset away from the light. Each lane then takes one
 * triangle: a small one it rasterizes alone over its bounding box; a large one (a coarse caster
 * can cover the whole page) it queues, and the workgroup rasterizes the queue together, a row per
 * lane, walking only the span of the row the edges leave. Both sides are drawn, without depth
 * bias, like the hardware draw. A sample keeps the nearest depth with atomicMin.
 *
 * Edges are evaluated in floating point from a canonical endpoint order: two triangles sharing an
 * edge compute the same value for it with opposite signs, so with the top-left rule deciding the
 * samples exactly on it, each sample on a shared edge goes to exactly one of them - at any
 * triangle size, where a fixed-point edge function would need more than 32 bits.
 *
 * @ignore
 */
export const shadowComputeRasterWGSL = /* wgsl */ `
    ${meshletStructsWGSL}
    uniform pageSizeWords: u32;
    uniform copyLimit: u32;
    uniform shadowTiles: array<vec4f, ${MAX_SHADOW_REFRESHES}>;
    uniform shadowRight: vec3f;
    uniform shadowUp: vec3f;
    uniform shadowZ: vec4f;
    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}
    var<storage, read> pagePool: array<u32>;
    var<storage, read> counters: array<u32>;
    var<storage, read_write> shadowScratch: array<atomic<u32>>;
    ${meshletPageLayoutWGSL}
    ${meshletDispatchGroupWGSL}

    var<workgroup> wgRecord: u32;
    var<workgroup> wgPosition: array<vec2f, ${MESHLET_MAX_DRAW_VERTICES}>;
    var<workgroup> wgDepth: array<f32, ${MESHLET_MAX_DRAW_VERTICES}>;
    var<workgroup> wgLargeCount: atomic<u32>;
    var<workgroup> wgLargeTotal: u32;
    var<workgroup> wgLarge: array<u32, ${MAX_TRIANGLES + 1}>;

    fn pageByte(byteIndex: u32) -> u32 {
        return (pagePool[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
    }

    // An edge function a * x + b * y + c, built from the edge's endpoints in a canonical order and
    // then signed for the triangle's direction: the two triangles sharing the edge hold exact
    // negations of the same coefficients and evaluate them with the same operations.
    struct ShadowEdge {
        abc: vec3f,
        topLeft: bool   // whether a sample exactly on the edge is covered
    };

    // edge p -> q of a triangle whose interior is where every edge function is positive (y down)
    fn shadowEdge(p: vec2f, q: vec2f) -> ShadowEdge {
        let d = q - p;
        let swap = q.x < p.x || (q.x == p.x && q.y < p.y);
        let o = select(p, q, swap);
        let cd = select(d, -d, swap);
        var e: ShadowEdge;
        // value(s) = cd.x * (s.y - o.y) - cd.y * (s.x - o.x). Every product-sum on the edge path is
        // an explicit fma: the triangles sharing an edge may take different call sites (a lane's
        // small triangle, the workgroup's queue), and a compiler contracting a * b + c at one of
        // them but not the other would round differently and open a pinhole on the edge.
        e.abc = vec3f(-cd.y, cd.x, fma(cd.y, o.x, -(cd.x * o.y))) * select(1.0, -1.0, swap);
        e.topLeft = d.y < 0.0 || (d.y == 0.0 && d.x > 0.0);
        return e;
    }

    struct ShadowTriangle {
        lo: vec2i,
        size: vec2i,    // pixel centres covered by the bounding box, clamped to the page
        e0: ShadowEdge,
        e1: ShadowEdge,
        e2: ShadowEdge,
        depth: vec3f    // the depth plane: z = depth.x * x + depth.y * y + depth.z
    };

    // returns a zero size for a triangle without area or outside the page
    fn shadowTriangle(i0: u32, i1: u32, i2: u32) -> ShadowTriangle {
        var t: ShadowTriangle;
        let a = wgPosition[i0];
        var b = wgPosition[i1];
        var c = wgPosition[i2];
        let za = wgDepth[i0];
        var zb = wgDepth[i1];
        var zc = wgDepth[i2];
        var area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        t.size = vec2i(0);
        if (area == 0.0) { return t; }
        if (area < 0.0) {
            let tb = b;
            b = c;
            c = tb;
            let tz = zb;
            zb = zc;
            zc = tz;
            area = -area;
        }
        // pixel centres x + 0.5 inside the box, clamped to the page
        let lo = clamp(ceil(min(a, min(b, c)) - 0.5), vec2f(0.0), vec2f(${R.TILE}.0));
        let hi = clamp(floor(max(a, max(b, c)) - 0.5), vec2f(-1.0), vec2f(${R.TILE - 1}.0));
        t.lo = vec2i(lo);
        t.size = max(vec2i(hi) - t.lo + 1, vec2i(0));
        t.e0 = shadowEdge(b, c);
        t.e1 = shadowEdge(c, a);
        t.e2 = shadowEdge(a, b);
        let db = b - a;
        let dc = c - a;
        let invArea = 1.0 / area;
        let gradient = vec2f((zb - za) * dc.y - (zc - za) * db.y, (zc - za) * db.x - (zb - za) * dc.x) * invArea;
        t.depth = vec3f(gradient, za - dot(gradient, a));
        return t;
    }

    fn shadowCovered(e: ShadowEdge, x: f32, row: f32) -> bool {
        let value = fma(e.abc.x, x, row);
        return value > 0.0 || (value == 0.0 && e.topLeft);
    }

    // Narrows a row's pixel range [lo, hi] to the samples the edge can cover, with a margin over
    // the root's rounding error. Only an optimization: every sample is still tested exactly.
    fn shadowSpan(e: ShadowEdge, row: f32, sy: f32, lo: ptr<function, f32>, hi: ptr<function, f32>) {
        let a = e.abc.x;
        if (abs(a) < 1e-12) { return; }
        let root = -row / a - 0.5;
        let margin = 1.0 + 1e-6 * (abs(a) * 512.0 + abs(row) + abs(e.abc.y * sy) + abs(e.abc.z)) / abs(a);
        if (a < 0.0) {
            *hi = min(*hi, floor(root + margin));
        } else {
            *lo = max(*lo, ceil(root - margin));
        }
    }

    // One row of a triangle: the edge functions and depth are affine in x along it. A large
    // triangle walks only the span its edges leave.
    fn shadowRow(t: ShadowTriangle, y: i32, span: bool, pageBase: u32) {
        let sy = f32(y) + 0.5;
        let r0 = fma(t.e0.abc.y, sy, t.e0.abc.z);
        let r1 = fma(t.e1.abc.y, sy, t.e1.abc.z);
        let r2 = fma(t.e2.abc.y, sy, t.e2.abc.z);
        let rz = t.depth.y * sy + t.depth.z;
        var lo = f32(t.lo.x);
        var hi = f32(t.lo.x + t.size.x - 1);
        if (span) {
            shadowSpan(t.e0, r0, sy, &lo, &hi);
            shadowSpan(t.e1, r1, sy, &lo, &hi);
            shadowSpan(t.e2, r2, sy, &lo, &hi);
        }
        let rowBase = pageBase + u32(y) * ${R.TILE}u;
        for (var x = i32(lo); x <= i32(hi); x++) {
            let sx = f32(x) + 0.5;
            if (!shadowCovered(t.e0, sx, r0) || !shadowCovered(t.e1, sx, r1) || !shadowCovered(t.e2, sx, r2)) { continue; }
            let z = t.depth.x * sx + rz;
            // the hardware clips depth to [0, 1]; the mask folds -0 to the bits of 0
            if (z < 0.0 || z > 1.0) { continue; }
            let bits = bitcast<u32>(z) & 0x7FFFFFFFu;
            // no atomicLoad test first: on Caldera's terrain most samples win, and the extra
            // load cost ~25%; on Zorah it made no difference
            atomicMin(&shadowScratch[rowBase + u32(x)], bits);
        }
    }

    @compute @workgroup_size(${R.COMPUTE_WORKGROUP})
    fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
        if (lane == 0u) {
            let index = meshletGroupIndex(group);
            wgRecord = select(0xFFFFFFFFu, index, index < min(counters[${C.RECORDS}u], uniform.copyLimit));
            atomicStore(&wgLargeCount, 0u);
        }
        let recordIndex = workgroupUniformLoad(&wgRecord);
        if (recordIndex == 0xFFFFFFFFu) { return; }

        let record = records[recordIndex];
        let instance = record.instance;
        let mref = record.mref;
        // the emit pass stores the page's index in the batch in the bucket word
        let tile = uniform.shadowTiles[record.bucket];
        let pageBase = record.bucket * ${PAGE_TEXELS}u;
        let primitive = meshletPrimitiveData(instance);
        let flags = objectData[instance].flags;
        let pageLayout = meshletPageLayout(meshletRefSlot(mref) * uniform.pageSizeWords,
            (flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u, primitive.uvFloatsPerVertex, (flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u);
        let worldMatrix = meshletInstanceMatrix(instance);
        // the hardware draw's offset of a simplified cluster away from the light
        let offset = meshletClusterError(mref) * objectData[instance].maxScale * length(uniform.shadowZ.xyz);

        let vertexCount = min(meshletVertexCount(mref), ${MESHLET_MAX_DRAW_VERTICES}u);
        let verticesOffset = meshletVerticesOffset(mref);
        for (var v = lane; v < vertexCount; v += ${R.COMPUTE_WORKGROUP}u) {
            var pageVertex = verticesOffset + v;
            if (!pageLayout.compact) {
                pageVertex = pagePool[pageLayout.meshletVertexBase + pageVertex];
            }
            let local = meshletPagePosition(pageLayout, pageVertex, primitive.gridOrigin, primitive.gridStep);
            let p = worldMatrix * vec4f(local, 1.0);
            let ndc = (vec2f(dot(p.xyz, uniform.shadowRight), dot(p.xyz, uniform.shadowUp)) - tile.xy) / tile.z;
            let pixel = vec2f(ndc.x + 1.0, 1.0 - ndc.y) * ${R.TILE / 2}.0;
            wgPosition[v] = round(clamp(pixel, vec2f(-4194304.0), vec2f(4194304.0)) * 256.0) / 256.0;
            wgDepth[v] = dot(p, uniform.shadowZ) + offset;
        }
        workgroupBarrier();

        let triangleByte = pageLayout.triangleByteBase + meshletTriangleOffset(mref);
        let triangleCount = meshletTriangleCount(mref);
        for (var i = lane; i < triangleCount; i += ${R.COMPUTE_WORKGROUP}u) {
            let corner = triangleByte + i * 3u;
            let t = shadowTriangle(pageByte(corner), pageByte(corner + 1u), pageByte(corner + 2u));
            if (t.size.x * t.size.y > ${LARGE_TRIANGLE_PIXELS}) {
                wgLarge[atomicAdd(&wgLargeCount, 1u)] = i;
                continue;
            }
            for (var row = 0; row < t.size.y; row++) {
                shadowRow(t, t.lo.y + row, false, pageBase);
            }
        }
        workgroupBarrier();
        if (lane == 0u) { wgLargeTotal = atomicLoad(&wgLargeCount); }
        let large = workgroupUniformLoad(&wgLargeTotal);
        for (var j = 0u; j < large; j++) {
            let corner = triangleByte + wgLarge[j] * 3u;
            let t = shadowTriangle(pageByte(corner), pageByte(corner + 1u), pageByte(corner + 2u));
            for (var row = i32(lane); row < t.size.y; row += ${R.COMPUTE_WORKGROUP}) {
                shadowRow(t, t.lo.y + row, true, pageBase);
            }
        }
    }
`;

/**
 * {@link shadowCheckWGSL} on the compute raster's scratch: only the batch's pages have one.
 *
 * @ignore
 */
export const shadowCheckScratchWGSL = /* wgsl */ `
    ${pageState}
    uniform shadowCount: u32;
    var<storage, read> shadowScratch: array<u32>;
    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) id: vec3u) {
        let xy = id.xy * 8u + 4u;
        let tile = xy.x / ${R.TILE}u + (xy.y / ${R.TILE}u) * ${R.GRID}u;
        if (tile >= uniform.shadowCount) { return; }
        let local = xy % vec2u(${R.TILE}u);
        if (bitcast<f32>(shadowScratch[tile * ${PAGE_TEXELS}u + local.y * ${R.TILE}u + local.x]) < 1.0) {
            let rejected = atomicLoad(&shadowState[pageRow(tile) + 2u]) == 0u;
            atomicAdd(&shadowState[select(${R.DEPTH_SAMPLES}u, ${R.STRAY_SAMPLES}u, rejected)], 1u);
        }
        // The INDICES stat the hardware args pass keeps: the indices the emit passes reserved, here
        // over all worlds at once, since nothing moves a page's first-index word in compute mode.
        if (all(id.xy == vec2u(0u))) {
            var indices = 0u;
            for (var i = 0u; i < uniform.shadowCount; i++) {
                let row = pageRow(i);
                indices += atomicLoad(&shadowState[row + 2u]) - atomicLoad(&shadowState[row + 3u]);
            }
            atomicStore(&shadowState[${R.INDICES}u], indices);
        }
    }
`;

export { PAGE_TEXELS as SHADOW_PAGE_TEXELS };
