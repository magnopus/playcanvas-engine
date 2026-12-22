/**
 * WGSL compute shaders for the GPU-driven meshlet pipeline. All shaders use the engine's
 * simplified auto-reflected syntax (loose `uniform` declarations and unattributed
 * `var<storage>` resources).
 *
 * The world's buffers are read through the typed views in meshlet-page-wgsl.js
 * (`objectData[instance].flags`, `meshletSphere(mref)`, ...); their layouts are the
 * OBJECT_DATA / MESHLET_GPU enums in constants.js. The remaining raw buffers:
 * - counters: MESHLET_COUNTER.* — records, then per-bucket cursors, committed
 *   ends and unclamped demand (the CPU grows the index buffer from the demand). Bucket order is
 *   opaque, opaque-two-sided, masked (MESHLET_BUCKET_*). Phase 2 appends its records and index
 *   ranges after phase 1's (PHASE1_* snapshot where it starts), so a record index is unique
 *   for the whole frame.
 * - cullParams: a uniform array<vec4f>, rows CULL_PARAMS.* (planes, camera, LOD, view-projection,
 *   streaming, view direction). orthoScale > 0 selects the orthographic LOD projection (shadow
 *   cascades); CULL_FLAG_NO_TEXEL_RATE suppresses the texture-mip feedback.
 *   All are float-encoded and read back through u32() where integral, matching the mipCount
 *   convention.
 * - residency: page -> pool slot (PAGE_NOT_RESIDENT when absent); requests: page marks then
 *   texel-rate marks; claimBits / visBits: one bit per (instance, meshlet) pair.
 * - drawn index format: (recordIndex << 8) | meshletLocalVertexIndex
 *
 * @ignore
 */

import {
    CULL_FLAG_NO_TEXEL_RATE, CULL_PARAMS, CUT_BUDGET, INDIRECT_DRAW_U32S, MESHLET_BUCKET_COUNT, MESHLET_BUCKET_MASKED,
    MESHLET_BUCKET_OPAQUE, MESHLET_CELL_CULL_WORKGROUP, MESHLET_COUNTER, MESHLET_CULL_SLICE, MESHLET_INDEX_WRITE_WORKGROUP,
    MESHLET_INDEX_WRITE_RECORDS, MESHLET_SW_LIST, MESHLET_SW_MAX_TRIANGLE_PIXELS, MESHLET_SW_RECORD, MESHLET_VISIBLE_CELLS_BASE, OBJECT_FLAG_HAS_TANGENTS,
    OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HOVERED, OBJECT_FLAG_LIGHTMAPPED, OBJECT_FLAG_OUTLINED, SHADOW_PROBE_COUNTER,
    TEXEL_RATE_PER_MIP
} from '../constants.js';
import {
    meshletBucketWGSL, meshletCullParamsWGSL, meshletCullVolumeWGSL, meshletDispatchArgsWGSL, meshletDispatchGroupWGSL,
    meshletHzbVisibleWGSL, meshletStridedMainWGSL
} from './meshlet-cull-common-wgsl.js';
import {
    meshletObjectDataWGSL, meshletPageLayoutWGSL, meshletRecordPoolWGSL, meshletRecordsWGSL, meshletStructsWGSL
} from './meshlet-page-wgsl.js';

// instances the hybrid raster keeps on the hardware rasterizer whatever their size
const MESHLET_SW_HARDWARE_FLAGS = OBJECT_FLAG_LIGHTMAPPED | OBJECT_FLAG_OUTLINED | OBJECT_FLAG_HOVERED;

/**
 * Cell culling: one thread per spatial cell (see MeshletCells). Appends the cells whose
 * bounding sphere touches the frustum to the view's visible-cell list, which the per-instance
 * and per-task passes then dispatch over - one workgroup per visible cell.
 */
export const cellCullWGSL = /* wgsl */ `
    ${meshletCullVolumeWGSL}
    ${meshletDispatchGroupWGSL}
    uniform cellCount : u32;

    var<storage, read> cellBounds : array<vec4f>;
    // per cell, the radius of its largest member
    var<storage, read> cellMaxRadius : array<f32>;
    ${meshletCullParamsWGSL}
    var<storage, read_write> counters : array<atomic<u32>>;

    @compute @workgroup_size(${MESHLET_CELL_CULL_WORKGROUP})
    fn main(@builtin(workgroup_id) group : vec3u, @builtin(local_invocation_id) lane : vec3u) {
        let cell = meshletGroupIndex(group) * ${MESHLET_CELL_CULL_WORKGROUP}u + lane.x;
        if (cell >= uniform.cellCount) {
            return;
        }
        let sphere = cellBounds[cell];
        if (!meshletInCullVolume(sphere.xyz, sphere.w)) {
            return;
        }
        // Root classification drops an instance smaller on screen than its bucket's size cut (a
        // fraction of it for one admitted last frame). Every member lies inside the cell sphere and
        // is no larger than its largest, so if that one at the cell's nearest point is under the
        // smallest such cut, classification would drop them all.
        let bands = uniform.cullParams[${CULL_PARAMS.ROOT_BANDS}u];
        if (bands.w > 0.0) {
            let priority = uniform.cullParams[${CULL_PARAMS.ROOT_PRIORITY}u];
            let gap = max(distance(sphere.xyz, priority.xyz) - sphere.w, 1e-4);
            if (cellMaxRadius[cell] * priority.w / gap < bands.w * uniform.cullParams[${CULL_PARAMS.BUCKET_ROOT}u].w) {
                return;
            }
        }
        let slot = atomicAdd(&counters[${MESHLET_COUNTER.VISIBLE_CELLS}u], 1u);
        atomicStore(&counters[${MESHLET_VISIBLE_CELLS_BASE}u + slot], cell);
    }
`;

/**
 * Writes indirect dispatch args from a counter and the number of items per workgroup.
 * Uses a 2D grid to stay within the per-dimension limit. One thread.
 */
export const dispatchArgsWGSL = /* wgsl */ `
    uniform dispatchSlot : u32;
    uniform itemCapacity : u32;
    uniform counterIndex : u32;
    uniform groupSize : u32;

    var<storage, read_write> counters : array<atomic<u32>>;
    var<storage, read_write> indirectDispatch : array<u32>;

    ${meshletDispatchArgsWGSL}

    @compute @workgroup_size(1)
    fn main() {
        let items = min(atomicLoad(&counters[uniform.counterIndex]), uniform.itemCapacity);
        meshletWriteDispatch(uniform.dispatchSlot, (items + uniform.groupSize - 1u) / uniform.groupSize);
    }
`;

/**
 * Meshlet culling: one thread per meshlet in the compacted resident cut. Tests the frustum
 * sphere, cone backface and occlusion. Survivors reserve an index range in their bucket and
 * append a record.
 */
export const meshletCullWGSL = /* wgsl */ `
    ${meshletCullVolumeWGSL}
    ${meshletStructsWGSL}

    uniform recordCapacity : u32;
    uniform phase : u32; // 0 = single-phase (no occlusion), 1 = draw prev-visible, 2 = newly-visible vs HZB
    ${meshletBucketWGSL}
    ${meshletDispatchGroupWGSL}

    // at most eight storage buffers, the WebGPU guaranteed per-stage minimum (the shader tests check it)
    ${meshletObjectDataWGSL}
    ${meshletRecordPoolWGSL}
    // (instance, meshlet ref) per meshlet of the cut
    var<storage, read> selectedMeshlets : array<vec2u>;
    #ifdef MESHLET_SHADOW_BOUNDS
    ${meshletPageLayoutWGSL}
    #include "shadowBoundsCS"
    #endif
    #ifndef MESHLET_SHADOW_PROBE
    ${meshletRecordsWGSL('read_write')}
    #endif

    ${meshletCullParamsWGSL}
    var<storage, read_write> counters : array<atomic<u32>>;
    #ifdef MESHLET_SHADOW_RASTER
    #include "shadowMaskCS"
    #else
    var<storage, read_write> requests : array<atomic<u32>>;
    #endif
    var<storage, read_write> visBits : array<atomic<u32>>;
    var hzbTexture : texture_2d<f32>;
    #ifdef MESHLET_SW_RASTER
    // hybrid raster: clusters at most swMaxPixels across go to the software work list (see
    // meshlet-sw-raster-wgsl.js); swStats counts the triangles sent each way. swCountDemand
    // marks the dispatch that meters the hardware subset's index demand: phase 2 of a two-phase
    // frame, or the single phase. A frame whose pyramid is not valid yet runs phase 0 and then
    // phase 2 anyway, and only the first of those counts.
    uniform swMaxPixels : f32;
    uniform swStats : u32;
    uniform swCountDemand : u32;
    var<storage, read_write> swList : array<atomic<u32>>;

    fn swAppend(recordIndex : u32, instance : u32, mref : u32, bucket : u32, triangleCount : u32) {
        records[recordIndex] = MeshletRecord(instance, mref, ${MESHLET_SW_RECORD}u, bucket);
        let slot = atomicAdd(&swList[${MESHLET_SW_LIST.COUNT}u], 1u);
        atomicStore(&swList[${MESHLET_SW_LIST.HEADER}u + slot], recordIndex);
        if (uniform.swStats != 0u) {
            atomicAdd(&swList[${MESHLET_SW_LIST.TRIANGLES}u], triangleCount);
        }
    }
    #endif

    fn viewProj() -> mat4x4f {
        return mat4x4f(uniform.cullParams[${CULL_PARAMS.VIEW_PROJ}u], uniform.cullParams[${CULL_PARAMS.VIEW_PROJ + 1}u], uniform.cullParams[${CULL_PARAMS.VIEW_PROJ + 2}u], uniform.cullParams[${CULL_PARAMS.VIEW_PROJ + 3}u]);
    }

    ${meshletHzbVisibleWGSL}

    // conservative occlusion test of a world-space sphere against the max-depth HZB, from this
    // frame's camera. Returns true when potentially visible.
    fn hzbVisible(center : vec3f, radius : f32, camPos : vec3f) -> bool {
        return hzbVisibleFrom(viewProj(), camPos, uniform.cullParams[${CULL_PARAMS.VIEW_DIR}u].xyz, center, radius);
    }

    fn meshletItemGroups() -> u32 {
        let count = min(atomicLoad(&counters[${MESHLET_COUNTER.SELECTED}u]), uniform.recordCapacity);
        return (count + ${MESHLET_CULL_SLICE - 1}u) / ${MESHLET_CULL_SLICE}u;
    }

    ${meshletStridedMainWGSL(MESHLET_CULL_SLICE)}

    fn meshletItem(workgroupId : vec3u, localId : vec3u) {
        let selectedIndex = meshletGroupIndex(workgroupId) * ${MESHLET_CULL_SLICE}u + localId.x;
        if (selectedIndex >= min(atomicLoad(&counters[${MESHLET_COUNTER.SELECTED}u]), uniform.recordCapacity)) { return; }
        #ifdef MESHLET_SHADOW_RASTER
        // Early cone and volume rejects must not retain the previous batch's mask.
        shadowMasks[selectedIndex] = vec2u(0u);
        #endif
        let selected = selectedMeshlets[selectedIndex];
        let instance = selected.x;
        let mref = selected.y;
        let primitive = meshletPrimitiveData(instance);

        let worldMatrix = meshletInstanceMatrix(instance);
        let maxScale = objectData[instance].maxScale;
        let camPos = uniform.cullParams[${CULL_PARAMS.CAMERA}u].xyz;
        let projScale = uniform.cullParams[${CULL_PARAMS.CAMERA}u].w;
        let orthoScale = uniform.cullParams[${CULL_PARAMS.STREAMING}u].y;
        let cullFlags = u32(uniform.cullParams[${CULL_PARAMS.STREAMING}u].z);

        // frustum: world-space meshlet bounding sphere
        let localSphere = meshletSphere(mref);
        let radius = localSphere.w * maxScale;
        let center = (worldMatrix * vec4f(localSphere.xyz, 1.0)).xyz;
        #ifndef MESHLET_SHADOW_PROBE
        if (!meshletInCullVolume(center, radius)) {
            return;
        }

        #endif
        // the primitive's material sets the bucket (see OBJECT_BUCKET_SHIFT)
        let bucket = meshletBucket(objectData[instance].flags);

        // cone backface culling - only sound when the bucket actually culls back faces, and
        // only for instances whose transform keeps angles (rotation, uniform scale, mirroring):
        // non-uniform scale or shear bends the normals, so the baked cone no longer bounds them
        if (bucket == ${MESHLET_BUCKET_OPAQUE}u) {
            let coneCutoff = meshletConeCutoff(mref);
            let m0 = worldMatrix[0].xyz;
            let m1 = worldMatrix[1].xyz;
            let m2 = worldMatrix[2].xyz;
            let l0 = dot(m0, m0);
            let l1 = dot(m1, m1);
            let l2 = dot(m2, m2);
            let lMax = max(l0, max(l1, l2));
            let conformal = lMax <= min(l0, min(l1, l2)) * 1.002 &&
                            abs(dot(m0, m1)) + abs(dot(m1, m2)) + abs(dot(m2, m0)) <= lMax * 1e-3;
            if (coneCutoff < 1.0 && conformal) {
                let apex = (worldMatrix * vec4f(meshletConeApex(mref), 1.0)).xyz;
                let axis = normalize((worldMatrix * vec4f(meshletConeAxis(mref), 0.0)).xyz);
                // under ortho every ray is parallel, and apex - camPos would be a catastrophic
                // ~1e6 subtraction anyway - use the view direction directly
                let view = select(apex - camPos, uniform.cullParams[${CULL_PARAMS.VIEW_DIR}u].xyz, orthoScale > 0.0);
                if (dot(normalize(view), axis) >= coneCutoff + 1e-3 && dot(view, view) > 1e-10) {
                    return;
                }
            }
        }

        #ifdef MESHLET_SHADOW_PROBE
        let point = lightPoint(center);
        #ifdef MESHLET_SHADOW_BOUNDS
        // Avoid decoding geometry for selected dependencies outside the dirty tiles.
        if (!meshletInCullVolume(center, radius)) { return; }
        let bounds = projectedBounds(instance, mref, worldMatrix, primitive);
        #endif
        let triangles = meshletTriangleCount(mref);
        #ifdef MESHLET_SHADOW_RASTER
        if (triangles == 0u) { return; }
        var hits = vec2u(0u);
        #endif
        var copies = 0u;
        var scales = 0u;
        for (var i = 0u; i < uniform.shadowCount; i++) {
            let tile = uniform.shadowTiles[i];
            if (touchesTile(point, radius, tile)) {
                #ifdef MESHLET_SHADOW_BOUNDS
                if (!boundsTouchTile(bounds, tile)) { continue; }
                #endif
                #ifdef MESHLET_SHADOW_RASTER
                hits[i >> 5u] |= 1u << (i & 31u);
                atomicAdd(&shadowState[pageRow(i)], 1u);
                atomicAdd(&shadowState[pageRow(i) + 1u], triangles);
                #endif
                copies++;
                // Each pitch is a power of two. The low five exponent bits distinguish all
                // eight levels, so repeated tiles at one level share the same bit.
                scales |= 1u << ((bitcast<u32>(tile.w) >> 23u) & 31u);
            }
        }
        #ifdef MESHLET_SHADOW_RASTER
        shadowMasks[selectedIndex] = hits;
        #endif
        if (copies > 0u && triangles > 0u) {
            // The probe clears its private pair bits once per batch, across all levels.
            let pairBit = objectData[instance].firstPairBit + meshletLocalIndex(mref);
            let mask = 1u << (pairBit & 31u);
            let first = (atomicOr(&visBits[pairBit >> 5u], mask) & mask) == 0u;
            #ifdef MESHLET_SPHERE_REFERENCE
            if (first) {
                atomicAdd(&counters[${SHADOW_PROBE_COUNTER.SPHERE_TRIANGLES}u], triangles);
            }
            atomicAdd(&counters[${SHADOW_PROBE_COUNTER.SPHERE_PER_LEVEL}u], triangles * countOneBits(scales));
            atomicAdd(&counters[${SHADOW_PROBE_COUNTER.SPHERE_EMITTED}u], triangles * copies);
            #else
            if (first) {
                atomicAdd(&counters[${SHADOW_PROBE_COUNTER.MESHLETS}u], 1u);
                atomicAdd(&counters[${SHADOW_PROBE_COUNTER.TRIANGLES}u], triangles);
            }
            atomicAdd(&counters[${SHADOW_PROBE_COUNTER.COPIES}u], copies);
            atomicAdd(&counters[${SHADOW_PROBE_COUNTER.PER_LEVEL}u], triangles * countOneBits(scales));
            atomicAdd(&counters[${SHADOW_PROBE_COUNTER.EMITTED}u], triangles * copies);
            #endif
        }
        #else
        #ifdef MESHLET_SW_RASTER
        // Software if the bucket needs no alpha test, the instance has no lightmap (the resolve
        // has no lightmap path) and is not outlined (the outline redraws the hardware draws), the
        // cluster is wholly beyond the near plane (every vertex projects with a positive w) and
        // small on screen - measured like the texel rate, from the cluster's near edge.
        let nearPlane = uniform.cullParams[${CULL_PARAMS.PLANES + 5}u];
        let swEligible = uniform.swMaxPixels > 0.0 && bucket != ${MESHLET_BUCKET_MASKED}u &&
                         (objectData[instance].flags & ${MESHLET_SW_HARDWARE_FLAGS}u) == 0u &&
                         dot(nearPlane.xyz, center) + nearPlane.w > radius;
        let toCenter = center - camPos;
        let centerDist = length(toCenter);
        let clusterPx = 2.0 * radius * projScale / max(centerDist - radius, 1e-4);
        // clusterPx is the size on the view axis. Off axis a sphere projects up to 1 / cos^2 of
        // its angle to the axis larger (along the radial direction), 2.5x in a 16:9 60 degree
        // frustum's corner: the software raster's triangle limit is held against that size
        let axisCos = select(dot(toCenter, uniform.cullParams[${CULL_PARAMS.VIEW_DIR}u].xyz) / max(centerDist, 1e-4), 1.0, orthoScale > 0.0);
        let swScreenPx = clusterPx / max(axisCos * axisCos, 1e-2);
        let swFits = swEligible && swScreenPx <= ${MESHLET_SW_MAX_TRIANGLE_PIXELS / 2}.0;
        let swSized = swFits && clusterPx <= uniform.swMaxPixels;
        // The hardware subset's index demand, which the view sizes its index buffer to: every
        // hardware-sized cluster of the cut in the frustum, visible or not, so occlusion cannot
        // shrink the buffer under next frame's disocclusions. Phase 2 tests the whole cut again,
        // so it counts alone; a single-phase view counts in its only phase (see swCountDemand).
        if (!swSized && uniform.swCountDemand != 0u) {
            atomicAdd(&counters[${MESHLET_COUNTER.HW_DEMAND_BASE}u + bucket], meshletTriangleCount(mref) * 3u);
        }
        #endif
        // two-phase occlusion via the persistent visibility bit of this (instance, meshlet)
        // pair. Phase 1 draws what the bit says was visible; phase 2 tests survivors against the
        // HZB built from phase 1's depth, draws only the newly visible remainder and updates the
        // bit. Phase 0 is the single-phase path with no occlusion.
        //
        // The bit means "visible the last time this pair was tested", not "visible last frame":
        // a pair that leaves the frustum or the LOD cut keeps its bit untouched, so it draws in
        // phase 1 the moment it comes back (no HZB round trip) at the cost of one possibly
        // occluded draw until phase 2 clears it again.
        let pairBit = objectData[instance].firstPairBit + meshletLocalIndex(mref);
        let pairMask = 1u << (pairBit & 31u);
        if (uniform.phase == 1u) {
            if ((atomicLoad(&visBits[pairBit >> 5u]) & pairMask) == 0u) {
                return;
            }
        } else if (uniform.phase == 2u) {
            let visibleNow = hzbVisible(center, radius, camPos);
            let wasVisible = (atomicLoad(&visBits[pairBit >> 5u]) & pairMask) != 0u;
            if (visibleNow && !wasVisible) {
                atomicOr(&visBits[pairBit >> 5u], pairMask);
            } else if (!visibleNow && wasVisible) {
                atomicAnd(&visBits[pairBit >> 5u], ~pairMask);
            }
            if (!visibleNow || wasVisible) {
                return;
            }
        }

        // texture-mip feedback: the texel rate (see TEXEL_RATE_PER_MIP) this drawn cluster's
        // material needs, atomicMax'd per material after the page marks. Off for orthographic
        // (shadow) views, whose light-space rate would poison the camera's texture streaming.
        let uvExtentWord = select(meshletUvExtent(mref), 0u, (cullFlags & ${CULL_FLAG_NO_TEXEL_RATE}u) != 0u);
        if (uvExtentWord != 0u) {
            let uvExtent = unpack2x16float(uvExtentWord);
            let uvSpan = max(max(uvExtent.x, uvExtent.y), 1e-4);
            // measured from the cluster's near edge, not its centre: a large cluster the camera
            // stands at (a roof, a floor) is far larger on screen than its centre distance says,
            // and rating it by the centre would starve its texture right where it is looked at closest
            let dist = max(distance(center, camPos) - radius, 0.05);
            let screenPx = 2.0 * radius * projScale / dist;
            // +1 so a mark of 0 means "not seen this frame"; 4095 caps the mark at 12 bits
            let texelRate = clamp(u32(${TEXEL_RATE_PER_MIP}.0 * log2(max(screenPx / uvSpan, 1.0))) + 1u, 1u, 4095u);
            // a handful of material words take a mark from every drawn cluster: read first so
            // only a higher rate pays for the contended atomic
            let mark = u32(uniform.cullParams[${CULL_PARAMS.STREAMING}u].x) + primitive.material;
            if (atomicLoad(&requests[mark]) < texelRate) { atomicMax(&requests[mark], texelRate); }
        }

        // the drawn page needs no mark of its own: the cut or the root admission that selected
        // the meshlet this frame marked its page used
        let triangleCount = meshletTriangleCount(mref);
        if (triangleCount == 0u) {
            return;
        }

        // Reserve only the drawn range here. The selection pass already reported capacity
        // demand for the complete cut, independently of either phase's occlusion results.
        let indexNeed = triangleCount * 3u;
        let capacity = meshletBucketCapacity(bucket);
        let recordIndex = atomicAdd(&counters[${MESHLET_COUNTER.RECORDS}u], 1u);
        if (recordIndex >= uniform.recordCapacity) {
            return;
        }
        #ifdef MESHLET_SW_RASTER
        if (swSized) {
            swAppend(recordIndex, instance, mref, bucket, triangleCount);
            return;
        }
        #endif
        let cursor = atomicAdd(&counters[${MESHLET_COUNTER.CURSOR_BASE}u + bucket], indexNeed);
        if (cursor + indexNeed > capacity) {
            #ifdef MESHLET_SW_RASTER
            // The index buffer is sized to the hardware subset's demand, read back a few frames
            // late, so a sudden rise (the camera closing in) can outrun it. Rasterize in software
            // what can be rather than drop it - a dropped cluster is a hole in this frame's depth
            // and the HZB built from it. Up to the size whose triangles the software raster
            // still walks: half its triangle limit on screen, off-axis growth included (swFits).
            if (swFits) {
                atomicAdd(&counters[${MESHLET_COUNTER.SW_DEMOTED}u], 1u);
                swAppend(recordIndex, instance, mref, bucket, triangleCount);
                return;
            }
            #endif
            records[recordIndex] = MeshletRecord(instance, mref, 0xffffffffu, bucket);
            return;
        }
        #ifdef MESHLET_SW_RASTER
        if (uniform.swStats != 0u) {
            atomicAdd(&swList[${MESHLET_SW_LIST.HW_TRIANGLES}u], triangleCount);
        }
        #endif
        atomicMax(&counters[${MESHLET_COUNTER.COMMITTED_BASE}u + bucket], cursor + indexNeed);
        let baseIndexOffset = meshletBucketBase(bucket) + cursor;

        records[recordIndex] = MeshletRecord(instance, mref, baseIndexOffset, bucket);
        #endif
    }
`;

/**
 * Finalizes the phase's GPU-written arguments: one DrawIndexedIndirectArgs per bucket and the
 * index-write pass's indirect dispatch args. Phase 2 appends after phase 1, so each draw covers
 * the bucket's committed range past the phase-1 snapshot (zero in phase 1, whose counters were
 * cleared), and only the phase's own records count as rendered. One thread.
 */
export const finalizeArgsWGSL = /* wgsl */ `
    uniform drawSlot0 : u32;
    uniform drawSlot1 : u32;
    uniform drawSlot2 : u32;
    uniform dispatchSlot : u32;
    uniform recordCapacity : u32;
    uniform indexCapacity0 : u32;
    uniform indexCapacity1 : u32;

    var<storage, read_write> counters : array<atomic<u32>>;
    var<storage, read_write> indirectDraw : array<u32>;
    var<storage, read_write> indirectDispatch : array<u32>;

    ${meshletDispatchArgsWGSL}

    fn writeDraw(slot : u32, bucket : u32, bucketBase : u32) {
        // committed ends are contiguous: once a reservation overflows, every later reservation
        // starts beyond it and overflows too, so [phase-1 end, committedEnd) is fully written
        let start = atomicLoad(&counters[${MESHLET_COUNTER.PHASE1_COMMITTED_BASE}u + bucket]);
        let end = atomicLoad(&counters[${MESHLET_COUNTER.COMMITTED_BASE}u + bucket]);
        let base = slot * ${INDIRECT_DRAW_U32S}u;
        indirectDraw[base + 0u] = end - start;
        indirectDraw[base + 1u] = 1u;
        indirectDraw[base + 2u] = bucketBase + start;
        indirectDraw[base + 3u] = 0u;
        indirectDraw[base + 4u] = 0u;
    }

    @compute @workgroup_size(1)
    fn main() {
        writeDraw(uniform.drawSlot0, 0u, 0u);
        writeDraw(uniform.drawSlot1, 1u, uniform.indexCapacity0);
        writeDraw(uniform.drawSlot2, 2u, uniform.indexCapacity0 + uniform.indexCapacity1);

        // record demand is the whole cut's, charged and rejected, not just what this phase drew
        atomicMax(&counters[${MESHLET_COUNTER.RECORD_DEMAND}u],
                  atomicLoad(&counters[${CUT_BUDGET.RECORDS}u]) + atomicLoad(&counters[${CUT_BUDGET.REJECTED_RECORDS}u]));
        let firstRecord = min(atomicLoad(&counters[${MESHLET_COUNTER.PHASE1_RECORDS}u]), uniform.recordCapacity);
        let recordCount = min(atomicLoad(&counters[${MESHLET_COUNTER.RECORDS}u]), uniform.recordCapacity) - firstRecord;
        atomicAdd(&counters[${MESHLET_COUNTER.RENDERED}u], recordCount);
        // index write: MESHLET_INDEX_WRITE_RECORDS records per workgroup
        meshletWriteDispatch(uniform.dispatchSlot, (recordCount + ${MESHLET_INDEX_WRITE_RECORDS - 1}u) / ${MESHLET_INDEX_WRITE_RECORDS}u);
    }
`;

/**
 * Index generation: each workgroup expands MESHLET_INDEX_WRITE_RECORDS surviving records, a
 * slice of threads per record, from the meshlet's u8 corner stream in the page pool into the
 * global index buffer as (recordIndex << 8) | localVertex. Covers the phase's own records: those
 * past the phase-1 snapshot (all of them in phase 1, whose snapshot is zero).
 */
export const indexWriteWGSL = /* wgsl */ `
    ${meshletStructsWGSL}

    uniform recordCapacity : u32;
    uniform pageSizeWords : u32;

    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}

    var<storage, read> pagePool : array<u32>;
    var<storage, read_write> counters : array<atomic<u32>>;
    var<storage, read_write> drawIndices : array<u32>;

    ${meshletPageLayoutWGSL}
    ${meshletDispatchGroupWGSL}

    fn phaseFirstRecord() -> u32 {
        return min(atomicLoad(&counters[${MESHLET_COUNTER.PHASE1_RECORDS}u]), uniform.recordCapacity);
    }

    fn meshletItemGroups() -> u32 {
        let recordCount = min(atomicLoad(&counters[${MESHLET_COUNTER.RECORDS}u]), uniform.recordCapacity) - phaseFirstRecord();
        return (recordCount + ${MESHLET_INDEX_WRITE_RECORDS - 1}u) / ${MESHLET_INDEX_WRITE_RECORDS}u;
    }

    ${meshletStridedMainWGSL(MESHLET_INDEX_WRITE_WORKGROUP)}

    fn meshletItem(workgroupId : vec3u, localId : vec3u) {
        let lanes = ${MESHLET_INDEX_WRITE_WORKGROUP / MESHLET_INDEX_WRITE_RECORDS}u;
        let lane = localId.x % lanes;
        let recordIndex = phaseFirstRecord() + meshletGroupIndex(workgroupId) * ${MESHLET_INDEX_WRITE_RECORDS}u + localId.x / lanes;
        let recordEnd = min(atomicLoad(&counters[${MESHLET_COUNTER.RECORDS}u]), uniform.recordCapacity);
        if (recordIndex >= recordEnd) {
            return;
        }

        let instance = records[recordIndex].instance;
        let mref = records[recordIndex].mref;
        let baseIndexOffset = records[recordIndex].baseIndexOffset;
        // drawn by the software rasterizer (hybrid raster mode), so it has no index range
        if (baseIndexOffset == ${MESHLET_SW_RECORD}u) {
            return;
        }
        if (baseIndexOffset == 0xffffffffu) {
            if (lane == 0u) {
                atomicSub(&counters[${MESHLET_COUNTER.RENDERED}u], 1u);
                atomicAdd(&counters[${MESHLET_COUNTER.DROPPED}u], 1u);
            }
            return;
        }
        let triangleOffset = meshletTriangleOffset(mref);
        let cornerCount = meshletTriangleCount(mref) * 3u;

        // per-instance page attribute layout (resources may differ)
        let uvFloatsPerVertex = meshletPrimitiveData(instance).uvFloatsPerVertex;
        let hasTangents = (objectData[instance].flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u;
        let hasColors = (objectData[instance].flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u;

        // the u8 triangle corner stream ends the page (shared layout in meshlet-page-wgsl.js)
        let pageBase = meshletRefSlot(mref) * uniform.pageSizeWords;
        let pageLayout = meshletPageLayout(pageBase, hasTangents, uvFloatsPerVertex, hasColors);
        let triangleStreamByte = pageLayout.triangleByteBase + triangleOffset;
        let worldMatrix = meshletInstanceMatrix(instance);
        let mirrored = dot(cross(worldMatrix[0].xyz, worldMatrix[1].xyz), worldMatrix[2].xyz) < 0.0;

        for (var corner = lane; corner < cornerCount; corner += lanes) {
            let triangleCorner = corner % 3u;
            let sourceCorner = select(corner, corner - triangleCorner + (3u - triangleCorner) % 3u, mirrored);
            let byteIndex = triangleStreamByte + sourceCorner;
            let localVert = (pagePool[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
            drawIndices[baseIndexOffset + corner] = (recordIndex << 8u) | localVert;
        }
    }
`;

/**
 * Starts phase 2 between the phase-1 and phase-2 cull dispatches: snapshots the record count and
 * the per-bucket committed ends, so phase 2 appends its records and index ranges after phase 1's
 * and its finalize and index write cover only its own. Nothing is reset - the record count and
 * the index cursors carry on - so every record index (and every index drawn from it) stays valid
 * for the whole frame, which the pick redraw of both phases relies on. Capacity is unaffected:
 * the cut charged the whole cut against it, and the two phases draw disjoint parts of the cut.
 * Runs in-encoder (queue.writeBuffer would land before the whole frame). One thread.
 */
export const resetPhase2WGSL = /* wgsl */ `
    var<storage, read_write> counters : array<atomic<u32>>;

    @compute @workgroup_size(1)
    fn main() {
        atomicStore(&counters[${MESHLET_COUNTER.PHASE1_RECORDS}u], atomicLoad(&counters[${MESHLET_COUNTER.RECORDS}u]));
        for (var b = 0u; b < ${MESHLET_BUCKET_COUNT}u; b++) {
            atomicStore(&counters[${MESHLET_COUNTER.PHASE1_COMMITTED_BASE}u + b], atomicLoad(&counters[${MESHLET_COUNTER.COMMITTED_BASE}u + b]));
        }
    }
`;
