import { CUT_BUDGET, INDIRECT_DRAW_U32S, MESHLET_COUNTER as C, MESHLET_COUNTER_U32S, MESHLET_CULL_SLICE, SHADOW_RASTER as R } from '../constants.js';
import { meshletDispatchGroupWGSL, meshletStridedMainWGSL } from './meshlet-cull-common-wgsl.js';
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
