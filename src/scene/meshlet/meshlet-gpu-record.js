import { Debug } from '../../core/debug.js';
import {
    MESHLET_DATA as M, MESHLET_DATA_U32S, MESHLET_GPU as G, MESHLET_GPU_COUNT_BITS, MESHLET_GPU_FLAGS_SHIFT,
    MESHLET_GPU_U32S, MESHLET_MAX_DRAW_VERTICES
} from './constants.js';

const COUNT_MAX = (1 << MESHLET_GPU_COUNT_BITS) - 1;

// relative f32 rounding of a reconstructed apex coordinate, with a margin
const F32_SLACK = 2 ** -21;

// the cull pass tests against the baked cutoff plus this (see meshletCullWGSL)
const CULL_CUTOFF_MARGIN = 1e-3;

/**
 * The cone apex as a distance back along the axis from the sphere centre, conservative for the
 * cull's apex test. The bake puts the apex on the axis line through the centre to within f32
 * rounding; moving it back along the axis by `s` keeps the set of camera positions the test
 * culls inside the original one as long as `s >= offAxis / tan(theta)`, theta the half-angle
 * of that set (acos of the tested cutoff). The shader's own f32 reconstruction adds a little.
 *
 * @param {Float32Array} f - The baked records as floats.
 * @param {number} b - The record's first word.
 * @returns {number} The distance (0 when the record has no cone).
 */
function apexDistance(f, b) {
    const cutoff = f[b + M.CONE_CUTOFF];
    if (!(cutoff < 1)) return 0;
    const cx = f[b + M.SPHERE], cy = f[b + M.SPHERE + 1], cz = f[b + M.SPHERE + 2];
    const ax = f[b + M.CONE_AXIS], ay = f[b + M.CONE_AXIS + 1], az = f[b + M.CONE_AXIS + 2];
    const dx = cx - f[b + M.CONE_APEX], dy = cy - f[b + M.CONE_APEX + 1], dz = cz - f[b + M.CONE_APEX + 2];
    const t = dx * ax + dy * ay + dz * az;
    const slack = (Math.abs(cx) + Math.abs(cy) + Math.abs(cz) + Math.abs(t)) * F32_SLACK;
    const offAxis = Math.hypot(dx - ax * t, dy - ay * t, dz - az * t) + slack;
    const c = Math.min(Math.max(cutoff + CULL_CUTOFF_MARGIN, 0), 1);
    const sin = Math.sqrt(1 - c * c);
    // a cutoff of 1 culls nothing, so any apex is sound
    const back = sin > 0 ? offAxis * c / sin : 0;
    return t + back + slack;
}

/**
 * Repacks baked meshlet records ({@link MESHLET_DATA}) into the GPU layout
 * ({@link MESHLET_GPU}).
 *
 * @param {Uint32Array} src - Baked records, `count` of them.
 * @param {Uint32Array} dst - Receives `count` GPU records.
 * @param {number} count - Records to pack.
 * @param {number} [first] - Primitive-local index of the first record.
 * @ignore
 */
function packMeshletRecords(src, dst, count, first = 0) {
    const sf = new Float32Array(src.buffer, src.byteOffset, count * MESHLET_DATA_U32S);
    const df = new Float32Array(dst.buffer, dst.byteOffset, count * MESHLET_GPU_U32S);
    for (let m = 0; m < count; m++) {
        const b = m * MESHLET_DATA_U32S;
        const o = m * MESHLET_GPU_U32S;
        const vertices = src[b + M.VERTICES_OFFSET], corners = src[b + M.TRIANGLE_OFFSET];
        const triangles = src[b + M.TRIANGLE_COUNT], vertexCount = src[b + M.VERTEX_COUNT];
        if (vertices > 0xFFFF || corners > 0xFFFF || triangles > COUNT_MAX || vertexCount > COUNT_MAX) {
            throw new Error('MeshletWorld: a meshlet record exceeds the GPU record ranges (page-local offsets 16 bits, counts 9 bits).');
        }
        // a drawn index addresses the meshlet's vertices in its low 8 bits (see MESHLET_DRAW_VERTEX_BITS)
        Debug.assert(vertexCount <= MESHLET_MAX_DRAW_VERTICES, 'MeshletWorld: a meshlet has more vertices than a drawn index addresses (256).');
        dst[o + G.SPHERE] = src[b + M.SPHERE];
        dst[o + G.SPHERE + 1] = src[b + M.SPHERE + 1];
        dst[o + G.SPHERE + 2] = src[b + M.SPHERE + 2];
        dst[o + G.SPHERE + 3] = src[b + M.SPHERE + 3];
        dst[o + G.CONE_AXIS] = src[b + M.CONE_AXIS];
        dst[o + G.CONE_AXIS + 1] = src[b + M.CONE_AXIS + 1];
        dst[o + G.CONE_AXIS + 2] = src[b + M.CONE_AXIS + 2];
        dst[o + G.CONE_CUTOFF] = src[b + M.CONE_CUTOFF];
        df[o + G.CONE_APEX_T] = apexDistance(sf, b);
        dst[o + G.OFFSETS] = vertices | (corners << 16);
        dst[o + G.COUNTS] = (triangles | (vertexCount << MESHLET_GPU_COUNT_BITS) | (src[b + M.FLAGS] << MESHLET_GPU_FLAGS_SHIFT)) >>> 0;
        dst[o + G.UV_EXTENT] = src[b + M.UV_EXTENT];
        dst[o + G.CLUSTER_ERROR] = src[b + M.CLUSTER_ERROR];
        dst[o + G.MESHLET] = first + m;
    }
}

export { packMeshletRecords };
