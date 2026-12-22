/**
 * WGSL of the hybrid (software) meshlet rasterizer - see MeshletDirector#rasterMode. The cull
 * sends small clusters to a per-view software work list (MESHLET_SW_LIST) instead of the index
 * buffer; these shaders rasterize them into the camera's visibility buffer, one 64-bit word per
 * pixel written with `atomicStoreMax` (WebGPU's atomic-vec2u-min-max feature):
 *
 * - high word (`.y`, compared first): `bitcast<u32>(1 / w_clip)` - positive, larger is nearer, 0
 *   is empty, and affine in screen space, so one plane per triangle interpolates it exactly
 * - low word (`.x`): `(worldBase + record) << MESHLET_SW_TRI_BITS | triangle` - worldBase offsets
 *   each world's records into one camera-wide space; at equal depth the larger payload wins
 *
 * The buffer is cleared once a frame before phase 1; phase 2 adds to it.
 *
 * @ignore
 */

import {
    INDIRECT_DRAW_U32S, OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS, MESHLET_SW_LIST, MESHLET_SW_MAX_TRIANGLE_PIXELS, MESHLET_SW_RASTER_WORKGROUP, MESHLET_SW_SUBPIXEL_BITS,
    MESHLET_SW_TRI_BITS
} from '../constants.js';
import { meshletDispatchArgsWGSL, meshletDispatchGroupWGSL } from './meshlet-cull-common-wgsl.js';
import {
    meshletObjectDataWGSL, meshletPageLayoutWGSL, meshletRecordPoolWGSL, meshletRecordsWGSL, meshletStructsWGSL
} from './meshlet-page-wgsl.js';

// An edge function evaluated at a point of the triangle's bounding box is twice the area of a
// triangle inside that box, so its magnitude is at most the box's area in fixed-point units -
// whatever its intermediate products, which wrap (WGSL integer arithmetic is two's complement).
// At full precision that fits 31 bits for a box up to 2^15 square pixels (about 181 x 181);
// one bit less fits any triangle the rasterizer walks (MESHLET_SW_MAX_TRIANGLE_PIXELS). Clusters
// the cull sends (at most 128 pixels across) stay at full precision throughout, so the edges
// their triangles share snap alike and the top-left rule partitions their pixels exactly.
const FULL_PRECISION_BOX_AREA = 0x7FFFFFFF;
const COARSE_SUBPIXEL_BITS = MESHLET_SW_SUBPIXEL_BITS - 1;

/**
 * The software raster's indirect dispatch: one workgroup per software cluster of the phase.
 * Phase 1 also records where its clusters end in the list (MESHLET_SW_LIST.PHASE1), so phase 2
 * dispatches only the ones its cull appended after. It also writes the indirect draw of the
 * phase's full-screen resolves (the depth export and the shade, or the debug resolve): one
 * instance of the full-screen triangle when the phase has software clusters, else none, so a
 * phase with nothing to resolve costs no full-screen pass. One thread.
 *
 * @ignore
 */
export const meshletSwRasterArgsWGSL = /* wgsl */ `
    uniform phase : u32;
    uniform dispatchSlot : u32;
    uniform drawSlot : u32;
    uniform listCapacity : u32;

    var<storage, read_write> swList : array<u32>;
    var<storage, read_write> indirectDispatch : array<u32>;
    var<storage, read_write> indirectDraw : array<u32>;

    ${meshletDispatchArgsWGSL}

    @compute @workgroup_size(1)
    fn main() {
        let count = min(swList[${MESHLET_SW_LIST.COUNT}u], uniform.listCapacity);
        var start = 0u;
        if (uniform.phase == 2u) {
            start = min(swList[${MESHLET_SW_LIST.PHASE1}u], count);
        } else {
            swList[${MESHLET_SW_LIST.PHASE1}u] = count;
        }
        meshletWriteDispatch(uniform.dispatchSlot, count - start);

        // the resolves' full-screen triangle (indexed, 3 indices)
        let base = uniform.drawSlot * ${INDIRECT_DRAW_U32S}u;
        indirectDraw[base + 0u] = 3u;
        indirectDraw[base + 1u] = select(0u, 1u, count > start);
        indirectDraw[base + 2u] = 0u;
        indirectDraw[base + 3u] = 0u;
        indirectDraw[base + 4u] = 0u;
    }
`;

/**
 * The software rasterizer: one workgroup per software cluster. The lanes first transform the
 * cluster's vertices (at most 256) to fixed-point pixel positions and 1/w in workgroup memory,
 * with the frame's exact view-projection (jitter included), then each lane rasterizes
 * triangles: back faces culled for the culled bucket, the bounding box walked with integer
 * edge functions under the top-left fill rule, and every covered pixel centre `atomicStoreMax`'d
 * into the visibility buffer.
 *
 * @ignore
 */
export const meshletSwRasterWGSL = /* wgsl */ `
    ${meshletStructsWGSL}

    uniform viewProj : mat4x4f;
    // width, height in pixels; front-face sign (1, or -1 when the target is flipped); phase
    uniform viewport : vec4f;
    // the scene depth of 1/w as depthParams.x + depthParams.y / w: pixels past the far plane
    // are dropped as the hardware clips them
    uniform depthParams : vec4f;
    uniform worldBase : u32;
    uniform pageSizeWords : u32;
    uniform listCapacity : u32;

    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}
    var<storage, read> pagePool : array<u32>;
    var<storage, read> swList : array<u32>;
    var<storage, read_write> visBuffer : array<atomic<vec2u>>;

    ${meshletPageLayoutWGSL}
    ${meshletDispatchGroupWGSL}

    var<workgroup> wgSlot : u32;
    var<workgroup> wgPosition : array<vec2i, 256>;
    var<workgroup> wgInvW : array<f32, 256>;

    fn pageByte(byteIndex : u32) -> u32 {
        return (pagePool[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
    }

    // the edge function of edge a -> b at the relative origin, its steps per pixel in x and y,
    // and the top-left bias folded in: a sample on the edge is covered only when the edge is a
    // top or a left one (y down, the interior where every edge function is positive)
    fn edgeSetup(a : vec2i, b : vec2i, one : i32) -> vec3i {
        let d = b - a;
        let topLeft = d.y < 0 || (d.y == 0 && d.x > 0);
        let e = d.x * (-a.y) - d.y * (-a.x) - select(1, 0, topLeft);
        return vec3i(e, -d.y * one, d.x * one);
    }

    fn rasterTriangle(p0 : vec2i, p1 : vec2i, p2 : vec2i, w0 : f32, w1 : f32, w2 : f32, payload : u32, cullBack : bool) {
        var b = p1;
        var c = p2;
        var wb = w1;
        var wc = w2;
        let width = i32(uniform.viewport.x);
        let height = i32(uniform.viewport.y);

        // the unclamped extent decides the precision; a triangle larger than any cluster the
        // cull sends here (a near-plane straddler cannot be one) is skipped
        let minP = min(p0, min(b, c));
        let maxP = max(p0, max(b, c));
        let extent = (maxP - minP) >> vec2u(${MESHLET_SW_SUBPIXEL_BITS}u);
        if (max(extent.x, extent.y) >= ${MESHLET_SW_MAX_TRIANGLE_PIXELS}) { return; }

        // pixel centres x + 0.5 inside the box, clamped to the viewport
        let half = 1 << ${MESHLET_SW_SUBPIXEL_BITS - 1}u;
        let pixMin = max((minP - vec2i(half) + vec2i((1 << ${MESHLET_SW_SUBPIXEL_BITS}u) - 1)) >> vec2u(${MESHLET_SW_SUBPIXEL_BITS}u), vec2i(0));
        let pixMax = min((maxP - vec2i(half)) >> vec2u(${MESHLET_SW_SUBPIXEL_BITS}u), vec2i(width - 1, height - 1));
        if (pixMin.x > pixMax.x || pixMin.y > pixMax.y) { return; }

        // coordinates relative to the first pixel centre, at full precision unless the box is
        // too large for it (each side under 2^16 units here, so the product fits a u32)
        let box = vec2u(maxP - minP);
        let coarse = box.x * box.y >= ${FULL_PRECISION_BOX_AREA}u;
        let bits = select(${MESHLET_SW_SUBPIXEL_BITS}u, ${COARSE_SUBPIXEL_BITS}u, coarse);
        let shift = ${MESHLET_SW_SUBPIXEL_BITS}u - bits;
        let one = 1 << bits;
        let origin = (pixMin << vec2u(bits)) + vec2i(one >> 1u);
        let a = (p0 >> vec2u(shift)) - origin;
        var rb = (b >> vec2u(shift)) - origin;
        var rc = (c >> vec2u(shift)) - origin;

        // y down: the front face (counter-clockwise in NDC) has a negative area here
        var area = (rb.x - a.x) * (rc.y - a.y) - (rb.y - a.y) * (rc.x - a.x);
        if (area == 0) { return; }
        let front = (area < 0) == (uniform.viewport.z > 0.0);
        if (cullBack && !front) { return; }
        if (area < 0) {
            let t = rb;
            rb = rc;
            rc = t;
            let tw = wb;
            wb = wc;
            wc = tw;
            area = -area;
        }

        // edge functions opposite each vertex, their per pixel steps, and the 1/w plane
        let e0 = edgeSetup(rb, rc, one);
        let e1 = edgeSetup(rc, a, one);
        let e2 = edgeSetup(a, rb, one);
        let invArea = 1.0 / f32(area);
        let dwb = (wb - w0) * invArea;
        let dwc = (wc - w0) * invArea;

        var row = vec3i(e0.x, e1.x, e2.x);
        let stepX = vec3i(e0.y, e1.y, e2.y);
        let stepY = vec3i(e0.z, e1.z, e2.z);
        for (var y = pixMin.y; y <= pixMax.y; y++) {
            var e = row;
            var index = u32(y * width + pixMin.x);
            for (var x = pixMin.x; x <= pixMax.x; x++) {
                if (min(e.x, min(e.y, e.z)) >= 0) {
                    // barycentrics of b and c are the edge functions opposite them
                    let invW = w0 + dwb * f32(e.y) + dwc * f32(e.z);
                    if (uniform.depthParams.x + uniform.depthParams.y * invW <= 1.0) {
                        atomicStoreMax(&visBuffer[index], vec2u(payload, bitcast<u32>(invW)));
                    }
                }
                e += stepX;
                index++;
            }
            row += stepY;
        }
    }

    @compute @workgroup_size(${MESHLET_SW_RASTER_WORKGROUP})
    fn main(@builtin(workgroup_id) group : vec3u, @builtin(local_invocation_index) lane : u32) {
        if (lane == 0u) {
            let count = min(swList[${MESHLET_SW_LIST.COUNT}u], uniform.listCapacity);
            let start = select(0u, min(swList[${MESHLET_SW_LIST.PHASE1}u], count), uniform.viewport.w > 1.5);
            let slot = start + meshletGroupIndex(group);
            wgSlot = select(0xFFFFFFFFu, slot, slot < count);
        }
        let slot = workgroupUniformLoad(&wgSlot);
        if (slot == 0xFFFFFFFFu) {
            return;
        }

        let recordIndex = swList[${MESHLET_SW_LIST.HEADER}u + slot];
        let instance = records[recordIndex].instance;
        let mref = records[recordIndex].mref;
        let bucket = records[recordIndex].bucket;
        let primitive = meshletPrimitiveData(instance);
        let flags = objectData[instance].flags;
        let pageLayout = meshletPageLayout(meshletRefSlot(mref) * uniform.pageSizeWords,
            (flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u, primitive.uvFloatsPerVertex, (flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u);
        let worldMatrix = meshletInstanceMatrix(instance);
        let mvp = uniform.viewProj * worldMatrix;
        let size = uniform.viewport.xy;

        // vertices: fixed-point pixel position and 1/w. The cull only sends clusters wholly
        // beyond the near plane, so w is positive.
        let vertexCount = meshletVertexCount(mref);
        let verticesOffset = meshletVerticesOffset(mref);
        for (var v = lane; v < vertexCount; v += ${MESHLET_SW_RASTER_WORKGROUP}u) {
            let meshletVertex = verticesOffset + v;
            var pageVertex = meshletVertex;
            if (!pageLayout.compact) {
                pageVertex = pagePool[pageLayout.meshletVertexBase + meshletVertex];
            }
            let local = meshletPagePosition(pageLayout, pageVertex, primitive.gridOrigin, primitive.gridStep);
            let clip = mvp * vec4f(local, 1.0);
            let invW = 1.0 / max(clip.w, 1e-6);
            let pixel = vec2f(clip.x * invW * 0.5 + 0.5, 0.5 - clip.y * invW * 0.5) * size;
            wgPosition[v] = vec2i(round(clamp(pixel, vec2f(-4194304.0), vec2f(4194304.0)) * ${1 << MESHLET_SW_SUBPIXEL_BITS}.0));
            wgInvW[v] = invW;
        }
        workgroupBarrier();

        // triangles, corners rotated for a mirrored instance as the index write does, so the
        // winding (and with it the facing) matches the hardware path
        let mirrored = dot(cross(worldMatrix[0].xyz, worldMatrix[1].xyz), worldMatrix[2].xyz) < 0.0;
        let cornerB = select(1u, 2u, mirrored);
        let cornerC = select(2u, 1u, mirrored);
        let triangleByte = pageLayout.triangleByteBase + meshletTriangleOffset(mref);
        let triangleCount = meshletTriangleCount(mref);
        let payloadBase = (uniform.worldBase + recordIndex) << ${MESHLET_SW_TRI_BITS}u;
        let cullBack = bucket == 0u;
        for (var t = lane; t < triangleCount; t += ${MESHLET_SW_RASTER_WORKGROUP}u) {
            let corner = triangleByte + t * 3u;
            let i0 = pageByte(corner);
            let i1 = pageByte(corner + cornerB);
            let i2 = pageByte(corner + cornerC);
            rasterTriangle(wgPosition[i0], wgPosition[i1], wgPosition[i2], wgInvW[i0], wgInvW[i1], wgInvW[i2],
                           payloadBase | t, cullBack);
        }
    }
`;
