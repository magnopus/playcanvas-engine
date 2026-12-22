import { Compute } from '../../platform/graphics/compute.js';
import { BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC } from '../../platform/graphics/constants.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { WebgpuReadbackPool } from '../../platform/graphics/webgpu/webgpu-readback-pool.js';
import {
    CULL_PARAMS, CULL_PARAMS_VEC4S, MESHLET_BUCKET_COUNT, MESHLET_CELL_CULL_WORKGROUP, MESHLET_COUNTER,
    MESHLET_COUNTER_CLEAR_U32S, MESHLET_CULL_SLICE, MESHLET_DISPATCH_WIDTH, MESHLET_LIST_WORKGROUP, MESHLET_ROOT_BANDS,
    MESHLET_ROOT_BAND_MAX_PIXELS, MESHLET_ROOT_BAND_OCTAVES, MESHLET_STRIDED_GROUPS, MESHLET_SW_LIST, ROOT_LIST_U32S,
    claimPersistBase
} from './constants.js';
import { MeshletCullShaders } from './meshlet-cull-shaders.js';
import { TRACEID_GPU_TIMINGS } from '../../core/constants.js';
import { Tracing } from '../../core/tracing.js';

/**
 * @import { Vec3 } from '../../core/math/vec3.js'
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { MeshletCells } from './meshlet-cells.js'
 * @import { MeshletHzb } from './meshlet-hzb.js'
 * @import { MeshletWorld } from './meshlet-world.js'
 * @import { MeshletView } from './meshlet-view.js'
 */

/**
 * Binds the per-bucket index capacities. Root admission and the cut charge the selected cut
 * against the view's {@link MeshletView#indexCapacity}; the cull pass (to clamp reservations
 * and to place each bucket's range) and finalizeArgs (to compute each draw's firstIndex) read
 * the index buffer's ranges, {@link MeshletView#hwIndexCapacity} - the same values unless the
 * view sizes its index buffer to the hybrid raster's hardware subset. Unused ones are simply not
 * referenced by that shader.
 *
 * @param {Compute} compute - The compute instance.
 * @param {number[]} capacities - The per-bucket capacities.
 */
const bindCapacities = (compute, capacities) => {
    for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
        compute.setParameter(`indexCapacity${b}`, capacities[b]);
    }
};

// root band words: entry counts per band, scatter cursors per band, then each band's start in
// the band-sorted root list
const ROOT_BANDS_WORDS = 3 * MESHLET_ROOT_BANDS;

// offset of a CULL_PARAMS vec4 row in the packed float array
const row = index => index * 4;

// finalizeArgs uniform names, per bucket
const DRAW_SLOT_NAMES = Array.from({ length: MESHLET_BUCKET_COUNT }, (_, b) => `drawSlot${b}`);

/**
 * The GPU pass names one culler encodes, with its suffix applied - built once per suffix rather
 * than per frame.
 *
 * @param {string} suffix - The culler's pass suffix.
 * @returns {Record<string, string>} The pass names by stage.
 */
const makePassNames = suffix => ({
    cull: `MeshletCull${suffix}`,
    cellCull: `MeshletCellCull${suffix}`,
    rootClassify: `MeshletRootClassify${suffix}`,
    rootAdmit: `MeshletRootAdmit${suffix}`,
    residentCut: `MeshletResidentCut${suffix}`,
    cutEmit: `MeshletCutEmit${suffix}`,
    cullPhase1: `MeshletCullPhase1${suffix}`,
    indexWrite: `MeshletIndexWrite${suffix}`,
    cullPhase2: `MeshletCullPhase2${suffix}`
});

/**
 * Owns and dispatches the meshlet culling compute chains. Single-phase mode runs one chain per
 * frame (no occlusion). Two-phase mode runs the phase-1 chain up front (drawing last frame's
 * visible set), then after the phase-1 draws have built the HZB, the phase-2 chain re-culls and
 * emits only the newly visible remainder, updating the persistent visibility bits.
 *
 * @ignore
 */
class MeshletCuller {
    probeReference = false;

    /** @type {GraphicsDevice} */
    device;

    /** @type {MeshletWorld} */
    world;

    /** @type {Float32Array} - the per-view parameter rows (CULL_PARAMS.*), uploaded each frame. */
    cullParams = new Float32Array(CULL_PARAMS_VEC4S * 4);

    /**
     * Where root admission measures projected size from, and its projection scale. Null uses
     * this view's own camera; a shadow view passes the viewing camera's, so casters are ranked
     * by how much they matter to what is on screen (its own camera sits far back along the
     * light, and an orthographic projection has no size falloff).
     *
     * @type {Vec3|null}
     */
    priorityOrigin = null;

    /** @type {number} - projection scale for {@link priorityOrigin} (px per unit at distance 1). */
    priorityProjScale = 0;

    /**
     * Projected size in pixels below which an instance is not admitted at all (0 admits every
     * visible instance). Its roots would draw sub-pixel; skipping them frees capacity for the
     * rest on scenes with very many small placements.
     *
     * @type {number}
     */
    rootMinPixels = 0;

    /**
     * Per draw bucket (MESHLET_BUCKET_*: opaque, opaque two-sided, alpha-masked), a multiplier on
     * {@link dagPixelThreshold}. Lets solid geometry take a coarser cut than foliage, whose
     * simplified levels thin out rather than coarsen.
     *
     * @type {number[]}
     */
    bucketThresholdScales = [1, 1, 1];

    /**
     * Per draw bucket, a multiplier on {@link rootMinPixels}.
     *
     * @type {number[]}
     */
    bucketRootMinScales = [1, 1, 1];

    /**
     * The fraction of its bucket's size cut an instance admitted last frame may shrink to before
     * it is dropped, so admission does not pop at the cut while the camera moves. Lower keeps
     * instances longer - at 0.5 one stays down to half the cut.
     *
     * @type {number}
     */
    rootHysteresis = 0.75;

    /**
     * Keep last frame's admissions for hysteresis. Views sharing one claim buffer (shadow
     * cascades) must disable it: their persistent bits would mix across faces.
     *
     * @type {boolean}
     */
    hysteresis = true;

    /** @type {number} - which persistent admission region holds last frame (see claimPersistBase). */
    _parity = 0;

    /** @type {boolean} - the previous region holds a real previous frame. */
    _hasPrevious = false;

    /** @type {number} - the {@link MeshletWorld#pagePoolVersion} bound to the index writes. */
    _pagePoolVersion = -1;

    dagPixelThreshold = 1;

    /** @type {number} - memory-pressure multiplier from the budget manager. */
    pressureScale = 1;

    /**
     * Light-space texel rate for an orthographic view, or 0 for a perspective one. Selects the
     * distance-independent LOD projection in the resident-cut shader. Shadow
     * cascades must set this: the directional shadow camera is pushed ~1e6 units back, which
     * collapses the perspective projection to zero error and culls everything.
     *
     * @type {number}
     */
    orthoScale = 0;

    /**
     * A second LOD test for shadow views, in pixels of the viewing camera (its position and
     * projection are {@link priorityOrigin} and {@link priorityProjScale}), or 0 for none. A group
     * refines when either its shadow-map texel error or its error as the camera sees it is over
     * threshold, so a caster is never coarser than the surface the camera draws for it.
     *
     * @type {number}
     */
    cameraLodThreshold = 0;

    /**
     * Extra cull planes tested after the frustum's (xyz normal, w distance; inside when
     * `dot(n, p) + w >= -radius`), {@link casterPlaneCount} of them. A shadow face fills these
     * with its caster volume.
     *
     * @type {Float32Array}
     */
    casterPlanes = new Float32Array(CULL_PARAMS.MAX_CASTER_PLANES * 4);

    /** @type {number} - planes in use in {@link casterPlanes}. */
    casterPlaneCount = 0;

    /** @type {number} - CULL_FLAG_* bits (CULL_FLAG_NO_TEXEL_RATE for orthographic views). */
    cullFlags = 0;

    /** @type {Vec3|null} - view direction: the ortho cone cull and the occlusion test depth axis. */
    viewDir = null;

    /** @type {boolean} - two-phase occlusion (requires an HZB). */
    twoPhase = false;

    /**
     * Whether root admission skips instances hidden behind last frame's HZB (two-phase views
     * only).
     *
     * @type {boolean}
     */
    occlusionAdmission = true;

    /**
     * Multiplier on the LOD threshold of groups hidden behind last frame's HZB (at least 1, which
     * is off). Only applies while {@link occlusionAdmission} does.
     *
     * @type {number}
     */
    occludedThresholdScale = 1;

    /**
     * Triangle size, in render target pixels, below which solid geometry does not refine while
     * its error is under {@link minTriangleMaxError}; 0 is off.
     *
     * @type {number}
     */
    minTrianglePixels = 0;

    /** @type {number} - see {@link minTrianglePixels}, in render target pixels. */
    minTriangleMaxError = 0;

    /** @type {Float32Array} - last frame's view-projection, for root admission's HZB test. @private */
    _prevViewProj = new Float32Array(16);

    /** @type {number[]} - last frame's camera position and view direction. @private */
    _prevCamera = [0, 0, 0, 0, 0, 1];

    /** @type {object|null} - the HZB texture last frame's pyramid was built into. @private */
    _prevHzbTexture = null;

    /**
     * Size, mip count and depth convention of the pyramid last frame's admission was set up
     * against: a pyramid that changed any of them cannot test last frame's camera.
     *
     * @type {number[]}
     * @private
     */
    _prevHzbShape = [0, 0, 0, 0];

    /**
     * Hybrid raster mode for this frame (see MeshletDirector#rasterMode): the cull sends clusters
     * at most {@link swMaxPixels} across to the software work list. Set before
     * {@link beginFrame}; the director only sets it on a two-phase or single-phase camera view.
     *
     * @type {boolean}
     */
    swRaster = false;

    /** @type {number} - projected cluster size (render target pixels) software takes, 0 for none. */
    swMaxPixels = 0;

    /**
     * Count the triangles the hybrid cull sends to software and to hardware, read back into
     * {@link lastSwStats}. Costs two contended atomics per cluster, so off by default.
     *
     * @type {boolean}
     */
    swStats = false;

    /**
     * The last software work list header read back while {@link swStats} is on: clusters
     * rasterized in software (both phases), of which in phase 1, and the triangles sent to
     * software and to hardware.
     *
     * @type {{ clusters: number, phase1: number, swTriangles: number, hwTriangles: number }}
     */
    lastSwStats = { clusters: 0, phase1: 0, swTriangles: 0, hwTriangles: 0 };

    /**
     * The hybrid raster mode's computes and work list, created the first frame it is used.
     *
     * @type {{ cull: Compute, cull2: Compute, args: Compute[], raster: Compute[], list: StorageBuffer, capacity: number, chains: object, readback: WebgpuReadbackPool|null, statsData: Uint32Array, statsBusy: boolean }|null}
     * @private
     */
    _sw = null;

    /** @type {boolean} - this frame's chains are the hybrid ones. @private */
    _swPhase = false;

    /** @private */
    _passSuffix = '';

    /** @private */
    _passNames = makePassNames('');

    /**
     * Per-frame indirect draw slots, one per bucket per phase: [phase 1..., phase 2...].
     *
     * @type {number[]}
     * @private
     */
    _drawSlots = [];

    /**
     * Appended to this culler's GPU pass names, so views sharing the chain (shadow faces)
     * profile apart.
     *
     * @type {string}
     */
    set passSuffix(value) {
        if (this._passSuffix !== value) {
            this._passSuffix = value;
            this._passNames = makePassNames(value);
        }
    }

    get passSuffix() {
        return this._passSuffix;
    }

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {MeshletWorld} world - The finalized world.
     * @param {MeshletView} view - The view this culler produces a frame for.
     * @param {MeshletCullShaders|null} [cullShaders] - Shared compiled cull shaders. When
     * omitted a private set is compiled and owned by this culler.
     */
    constructor(device, world, view, cullShaders = null) {
        this.device = device;
        this.world = world;
        this.view = view;

        this.shaders = cullShaders ?? new MeshletCullShaders(device);
        this._ownsShaders = !cullShaders;
        this.dummyHzb = this.shaders.dummyHzb;

        const makeCompute = name => new Compute(device, this.shaders[name], `Meshlet${name}`);

        // Spatial cells first: every per-instance and per-task pass below dispatches one
        // workgroup per cell this view can see, so a view pays for what is near it rather than
        // for the whole world (see MeshletCells).
        const cells = /** @type {MeshletCells} */ (world.cells);
        this.cellCount = cells.cellCount;
        this.cellCull = makeCompute('cellCull');
        this.cellCull.setParameter('cellCount', cells.cellCount);
        this.cellCull.setParameter('cellBounds', cells.boundsBuffer);
        this.cellCull.setParameter('cellMaxRadius', cells.radiiBuffer);
        this.cellCull.setParameter('cullParams[0]', this.cullParams);
        this.cellCull.setParameter('counters', view.countersBuffer);
        const cellGroups = Math.ceil(cells.cellCount / MESHLET_CELL_CULL_WORKGROUP);
        this.cellCull.setupDispatch(Math.min(cellGroups, MESHLET_DISPATCH_WIDTH), Math.ceil(cellGroups / MESHLET_DISPATCH_WIDTH));
        // one workgroup per visible cell
        this.cellArgs = makeCompute('dispatchArgs');
        this.cellArgs.setParameter('counterIndex', MESHLET_COUNTER.VISIBLE_CELLS);
        this.cellArgs.setParameter('groupSize', 1);
        this.cellArgs.setParameter('itemCapacity', cells.cellCount);
        this.cellArgs.setParameter('counters', view.countersBuffer);
        // the visible-cell list rides at the tail of the counters buffer
        const bindCells = (/** @type {Compute} */ compute) => {
            compute.setParameter('counters', view.countersBuffer);
        };

        // The resident cut runs as a queue traversal: each stage visits only the tasks whose
        // groups' parents refined (queued by the root admission and the previous stage), preceded
        // by an args pass sizing the dispatch from what the previous step queued.
        const cut = world.cut;
        this.stageCount = cut.stageLevels.length;
        this.queueStages = cut.stageLevels.map((level, stage) => {
            const args = makeCompute('cutQueueArgs');
            args.setParameter('counters', view.countersBuffer);
            const compute = new Compute(device, this.shaders.cutQueue, `MeshletCutQueue${stage}`);
            compute.setParameter('stageLevel', level);
            compute.setParameter('totalPairs', world.totalPairs);
            compute.setParameter('freeBase', world.totalPairs + world.instanceCount);
            compute.setParameter('recordCapacity', view.recordCapacity);
            bindCapacities(compute, view.indexCapacity);
            compute.setParameter('cutGroups', world.cut.groups);
            compute.setParameter('objectData', world.objectDataBuffer);
            compute.setParameter('cullParams[0]', this.cullParams);
            compute.setParameter('residency', world.residencyBuffer);
            compute.setParameter('requests', world.requestsBuffer);
            compute.setParameter('claimBits', view.claimBitsBuffer);
            compute.setParameter('counters', view.countersBuffer);
            compute.setParameter('hzbTexture', this.dummyHzb);
            return { args, compute };
        });

        // Root admission: classify every instance into priority bands (one pass), sort the
        // candidates by band, then admit band by band - largest on screen first - each pass over
        // its own band's range only. The classify-order list and its band-sorted copy share the
        // view's root list buffer.
        const rootListWords = view.rootListCapacity * ROOT_LIST_U32S;
        if (rootListWords < 2 * world.instanceCount) {
            throw new Error(`MeshletCuller: the root list (${rootListWords} words) cannot hold ${world.instanceCount} instances.`);
        }
        // under a budget, roots take only their share of each capacity (see
        // MeshletWorld#rootBudgetFraction); unbudgeted, the buffers grow to whatever they ask for
        const rootShare = world.poolBytes > 0 ? Math.min(Math.max(world.rootBudgetFraction, 0.05), 1) : 1;
        this.rootBandsBuffer = new StorageBuffer(device, ROOT_BANDS_WORDS * 4, BUFFERUSAGE_COPY_DST);
        this.persistBase = claimPersistBase(world.totalPairs, world.instanceCount);
        this.persistWords = Math.ceil(world.instanceCount / 32);
        this.rootClassify = makeCompute('rootClassify');
        this.rootClassify.setParameter('instanceCount', world.instanceCount);
        this.rootClassify.setParameter('sortedBase', world.instanceCount);
        this.rootClassify.setParameter('objectData', world.objectDataBuffer);
        this.rootClassify.setParameter('cullParams[0]', this.cullParams);
        this.rootClassify.setParameter('claimBits', view.claimBitsBuffer);
        this.rootClassify.setParameter('rootList', view.rootListBuffer);
        this.rootClassify.setParameter('rootBands', this.rootBandsBuffer);
        this.rootClassify.setParameter('cellInstances', cells.instancesBuffer);
        bindCells(this.rootClassify);
        this.rootClassify.setParameter('hzbTexture', this.dummyHzb);
        this.rootArgs = makeCompute('dispatchArgs');
        this.rootArgs.setParameter('counterIndex', MESHLET_COUNTER.ROOT_CANDIDATES);
        this.rootArgs.setParameter('groupSize', MESHLET_LIST_WORKGROUP);
        this.rootArgs.setParameter('itemCapacity', world.instanceCount);
        this.rootArgs.setParameter('counters', view.countersBuffer);
        this.rootArgs.setupDispatch(1);
        this.rootBandArgs = makeCompute('rootBandArgs');
        this.rootBandArgs.setParameter('rootBands', this.rootBandsBuffer);
        this.rootBandArgs.setupDispatch(1);
        this.rootScatter = makeCompute('rootScatter');
        this.rootScatter.setParameter('sortedBase', world.instanceCount);
        this.rootScatter.setParameter('counters', view.countersBuffer);
        this.rootScatter.setParameter('rootList', view.rootListBuffer);
        this.rootScatter.setParameter('rootBands', this.rootBandsBuffer);
        // one instance per band: uniform writes land before the frame's command buffer
        this.rootAdmit = [];
        for (let band = 0; band < MESHLET_ROOT_BANDS; band++) {
            const compute = new Compute(device, this.shaders.rootAdmit, `MeshletRootAdmit${band}`);
            compute.setParameter('rootBand', band);
            compute.setParameter('totalPairs', world.totalPairs);
            compute.setParameter('recordCapacity', view.recordCapacity);
            bindCapacities(compute, view.indexCapacity);
            compute.setParameter('cutGroups', world.cut.groups);
            compute.setParameter('residency', world.residencyBuffer);
            compute.setParameter('requests', world.requestsBuffer);
            compute.setParameter('claimBits', view.claimBitsBuffer);
            compute.setParameter('counters', view.countersBuffer);
            compute.setParameter('rootList', view.rootListBuffer);
            compute.setParameter('rootBands', this.rootBandsBuffer);
            compute.setParameter('sortedBase', world.instanceCount);
            compute.setParameter('rootShare', rootShare);
            this.rootAdmit.push(compute);
        }

        // direct emit: one thread per cut queue entry, after the last stage
        this.cutEmit = makeCompute('cutEmit');
        this.cutEmit.setParameter('totalPairs', world.totalPairs);
        this.cutEmit.setParameter('freeBase', world.totalPairs + world.instanceCount);
        this.cutEmit.setParameter('recordCapacity', view.recordCapacity);
        this.cutEmit.setParameter('cutGroups', world.cut.groups);
        this.cutEmit.setParameter('objectData', world.objectDataBuffer);
        this.cutEmit.setParameter('claimBits', view.claimBitsBuffer);
        this.cutEmit.setParameter('residency', world.residencyBuffer);
        this.cutEmit.setParameter('counters', view.countersBuffer);
        this.cutEmit.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
        this.cutEmitArgs = makeCompute('dispatchArgs');
        this.cutEmitArgs.setParameter('counterIndex', MESHLET_COUNTER.CUT_QUEUE_END);
        this.cutEmitArgs.setParameter('groupSize', MESHLET_LIST_WORKGROUP);
        this.cutEmitArgs.setParameter('counters', view.countersBuffer);
        this.bindQueueState(view);

        this.selectedArgs = makeCompute('dispatchArgs');
        this.meshletCull = makeCompute('meshletCull');
        this.finalizeArgs = makeCompute('finalizeArgs');
        this.indexWrite = makeCompute('indexWrite');
        this.resetPhase2 = makeCompute('resetPhase2');

        // the phase-2 chain uses its own compute instances (sharing the shaders): uniform writes
        // land on the queue before the whole frame's command buffer, so a single instance
        // dispatched twice per frame would give both dispatches the later uniform values
        this.meshletCullPhase2 = new Compute(device, this.shaders.sphereReference ?? this.meshletCull.shader, 'MeshletMeshletCullP2');
        this.finalizeArgsPhase2 = new Compute(device, this.finalizeArgs.shader, 'MeshletFinalizeArgsP2');
        this.indexWritePhase2 = new Compute(device, this.indexWrite.shader, 'MeshletIndexWriteP2');

        // static parameters - the same bindings for a stage's phase-1 and phase-2 instances
        this.selectedArgs.setParameter('itemCapacity', view.recordCapacity);
        this.selectedArgs.setParameter('counterIndex', MESHLET_COUNTER.SELECTED);
        this.selectedArgs.setParameter('groupSize', MESHLET_CULL_SLICE);
        this.selectedArgs.setParameter('counters', view.countersBuffer);

        for (const meshletCull of [this.meshletCull, this.meshletCullPhase2]) {
            meshletCull.setParameter('recordCapacity', view.recordCapacity);
            bindCapacities(meshletCull, view.hwIndexCapacity);
            meshletCull.setParameter('objectData', world.objectDataBuffer);
            meshletCull.setParameter('recordSlotWords', world.recordSlotWords);
            meshletCull.setParameter('recordBaseWords', world.recordBaseWords);
            meshletCull.setParameter('cullParams[0]', this.cullParams);
            meshletCull.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
            meshletCull.setParameter('counters', view.countersBuffer);
            meshletCull.setParameter('records', view.recordsBuffer);
            meshletCull.setParameter('requests', world.requestsBuffer);
            meshletCull.setParameter('visBits', view.visBitsBuffer);
            meshletCull.setParameter('hzbTexture', this.dummyHzb);
        }
        // Count-only probes have no occlusion phase. Use its independent bindings to
        // measure sphere overlap on the same selection, with separate pair claims.
        if (this.shaders.raster || view.sphereBitsBuffer) {
            if (view.sphereBitsBuffer) this.meshletCullPhase2.setParameter('visBits', view.sphereBitsBuffer);
            this.meshletCull.setParameter('pageSizeWords', world.pageSizeBytes / 4);
        }
        this.meshletCullPhase2.setParameter('phase', 2);

        for (const finalizeArgs of [this.finalizeArgs, this.finalizeArgsPhase2]) {
            finalizeArgs.setParameter('recordCapacity', view.recordCapacity);
            bindCapacities(finalizeArgs, view.hwIndexCapacity);
            finalizeArgs.setParameter('counters', view.countersBuffer);
        }

        for (const indexWrite of [this.indexWrite, this.indexWritePhase2]) {
            indexWrite.setParameter('recordCapacity', view.recordCapacity);
            indexWrite.setParameter('pageSizeWords', world.pageSizeBytes / 4);
            indexWrite.setParameter('objectData', world.objectDataBuffer);
            indexWrite.setParameter('recordSlotWords', world.recordSlotWords);
            indexWrite.setParameter('recordBaseWords', world.recordBaseWords);
            indexWrite.setParameter('counters', view.countersBuffer);
            indexWrite.setParameter('records', view.recordsBuffer);
            indexWrite.setParameter('drawIndices', view.indexBuffer);
        }

        this._bindPagePool();
        this.resetPhase2.setParameter('counters', view.countersBuffer);

        this._buildChains();
    }

    /**
     * Builds the compute lists each frame dispatches, once: the set of computes is fixed at
     * construction.
     *
     * @private
     */
    _buildChains() {
        const cut = [];
        for (const { args, compute } of this.queueStages) cut.push(args, compute);

        const cells = [this.cellCull, this.cellArgs];
        const classifyScatter = [this.rootClassify, this.rootArgs, this.rootBandArgs, this.rootScatter];
        // the selected cut, emitted from the queue
        const select = [this.cutEmitArgs, this.cutEmit, this.selectedArgs];
        const cull = [this.meshletCull, this.finalizeArgs];
        const write = [this.indexWrite];

        if (this.shaders.countOnly) {
            this.probeChains = {
                traversal: [...cells, ...classifyScatter, ...this.rootAdmit, ...cut, ...select],
                overlap: [this.meshletCull],
                sphere: this.shaders.sphereReference ? [this.meshletCullPhase2] : null
            };
        }
        this._chains = {
            cells,
            classifyScatter,
            admit: this.rootAdmit,
            cut,
            select,
            cull,
            write,
            // the whole phase-1 chain in one compute pass
            phase1: [...cells, ...classifyScatter, ...this.rootAdmit, ...cut, ...select, ...cull, ...write],
            phase2: [this.resetPhase2, this.meshletCullPhase2, this.finalizeArgsPhase2, this.indexWritePhase2]
        };
    }

    /**
     * Every compute instance this culler owns.
     *
     * @returns {Compute[]} The computes.
     * @private
     */
    _computes() {
        const { phase1, phase2 } = this._chains;
        return [...new Set([...phase1, ...phase2])];
    }

    /**
     * Re-applies the index capacities and the index buffer binding after
     * {@link MeshletView#growIndexBuffer}. Call before this frame's chains are encoded.
     *
     * @param {MeshletView} view - The view.
     */
    bindIndexState(view) {
        for (const compute of [...this.queueStages.map(s => s.compute), ...this.rootAdmit]) {
            bindCapacities(compute, view.indexCapacity);
        }
        for (const compute of [...this._cullComputes(), this.finalizeArgs, this.finalizeArgsPhase2]) {
            bindCapacities(compute, view.hwIndexCapacity);
        }
        for (const compute of [this.indexWrite, this.indexWritePhase2]) {
            compute.setParameter('drawIndices', view.indexBuffer);
        }
    }

    /**
     * Re-applies the record capacity and buffer binding after
     * {@link MeshletView#growRecordsBuffer}.
     *
     * @param {MeshletView} view - The view.
     */
    bindRecordState(view) {
        this.cutEmit.setParameter('recordCapacity', view.recordCapacity);
        this.cutEmit.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
        this.selectedArgs.setParameter('itemCapacity', view.recordCapacity);
        for (const compute of this._cullComputes()) {
            compute.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
        }
        for (const compute of [...this.queueStages.map(s => s.compute), ...this.rootAdmit]) compute.setParameter('recordCapacity', view.recordCapacity);
        for (const compute of [...this._cullComputes(), this.indexWrite, this.indexWritePhase2]) {
            compute.setParameter('records', view.recordsBuffer);
            compute.setParameter('recordCapacity', view.recordCapacity);
        }
        for (const compute of [this.finalizeArgs, this.finalizeArgsPhase2]) {
            compute.setParameter('recordCapacity', view.recordCapacity);
        }
        if (this._sw) {
            for (const compute of this._sw.raster) compute.setParameter('records', view.recordsBuffer);
            this._allocSwList();
        }
    }

    /**
     * The cull computes: the hardware path's, then the hybrid ones once they exist.
     *
     * @returns {Compute[]} The computes.
     * @private
     */
    _cullComputes() {
        const sw = this._sw;
        return sw ? [this.meshletCull, this.meshletCullPhase2, sw.cull, sw.cull2] : [this.meshletCull, this.meshletCullPhase2];
    }

    /**
     * Creates the hybrid raster mode's computes the first frame it is used: the software-routing
     * cull (both phases), and per phase the software raster's args and the rasterizer. The
     * hardware path never creates them.
     *
     * @private
     */
    _ensureSw() {
        if (this._sw) return;
        const { device, world, view } = this;
        const shaders = this.shaders.swShaders();
        const cull = new Compute(device, shaders.cull, 'MeshletMeshletCullSw');
        const cull2 = new Compute(device, shaders.cull, 'MeshletMeshletCullSwP2');
        for (const compute of [cull, cull2]) {
            compute.setParameter('recordCapacity', view.recordCapacity);
            bindCapacities(compute, view.hwIndexCapacity);
            compute.setParameter('objectData', world.objectDataBuffer);
            compute.setParameter('recordSlotWords', world.recordSlotWords);
            compute.setParameter('recordBaseWords', world.recordBaseWords);
            compute.setParameter('cullParams[0]', this.cullParams);
            compute.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
            compute.setParameter('counters', view.countersBuffer);
            compute.setParameter('records', view.recordsBuffer);
            compute.setParameter('requests', world.requestsBuffer);
            compute.setParameter('visBits', view.visBitsBuffer);
            compute.setParameter('hzbTexture', this.dummyHzb);
        }
        cull2.setParameter('phase', 2);
        const args = [1, 2].map(phase => new Compute(device, shaders.args, `MeshletSwRasterArgs${phase}`));
        const raster = [1, 2].map(phase => new Compute(device, shaders.raster, `MeshletSwRaster${phase}`));
        args.forEach((compute, i) => compute.setParameter('phase', i + 1));
        for (const compute of raster) {
            compute.setParameter('objectData', world.objectDataBuffer);
            compute.setParameter('recordSlotWords', world.recordSlotWords);
            compute.setParameter('recordBaseWords', world.recordBaseWords);
            compute.setParameter('pageSizeWords', world.pageSizeBytes / 4);
            compute.setParameter('records', view.recordsBuffer);
        }
        const chains = { ...this._chains };
        chains.cull = [cull, this.finalizeArgs];
        chains.phase1 = this._chains.phase1.map(c => (c === this.meshletCull ? cull : c));
        chains.phase2 = this._chains.phase2.map(c => (c === this.meshletCullPhase2 ? cull2 : c));
        this._sw = {
            cull,
            cull2,
            args,
            raster,
            chains,
            list: null,
            capacity: 0,
            readback: null,
            statsData: new Uint32Array(MESHLET_SW_LIST.HEADER),
            statsBusy: false
        };
        this._allocSwList();
        this._bindPagePool();
    }

    /**
     * (Re)allocates the software work list for the view's record capacity: every software
     * cluster holds a record, so the list cannot hold more.
     *
     * @private
     */
    _allocSwList() {
        const sw = this._sw;
        const capacity = this.view.recordCapacity;
        if (sw.list && sw.capacity === capacity) return;
        sw.list?.destroy();
        sw.capacity = capacity;
        sw.list = new StorageBuffer(this.device, (MESHLET_SW_LIST.HEADER + capacity) * 4, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
        for (const compute of [sw.cull, sw.cull2, ...sw.args, ...sw.raster]) {
            compute.setParameter('swList', sw.list);
            if (compute !== sw.cull && compute !== sw.cull2) compute.setParameter('listCapacity', capacity);
        }
    }

    /**
     * Encodes a phase of the software rasterizer of this view into a list of computes: its
     * indirect args, then the raster of the phase's software clusters into the camera's
     * visibility buffer. Phase 1 must be dispatched after this frame's phase-1 cull, phase 2
     * after the phase-2 cull.
     *
     * @param {number} phase - 1 or 2.
     * @param {StorageBuffer} visBuffer - The camera's visibility buffer.
     * @param {Float32Array} viewProj - The frame's view-projection, as the forward passes use it.
     * @param {Float32Array} viewport - Width, height, front-face sign, phase.
     * @param {Float32Array} depthParams - The scene depth of 1/w: x + y * (1/w).
     * @param {number} worldBase - This view's first payload record in the camera's space.
     * @param {Compute[]} out - Receives the computes, args then raster.
     * @returns {number} The indirect draw slot the args write the phase's resolve draw into
     * (one full-screen triangle when the phase has software clusters, else none), or -1 when
     * nothing was encoded.
     */
    encodeSwRaster(phase, visBuffer, viewProj, viewport, depthParams, worldBase, out) {
        const sw = this._sw;
        if (!sw) return -1;
        const { device } = this;
        const slot = device.getIndirectDispatchSlot();
        const drawSlot = device.getIndirectDrawSlot();
        const args = sw.args[phase - 1];
        args.setParameter('dispatchSlot', slot);
        args.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        args.setParameter('drawSlot', drawSlot);
        args.setParameter('indirectDraw', device.indirectDrawBuffer);
        args.setupDispatch(1);
        const raster = sw.raster[phase - 1];
        raster.setParameter('visBuffer', visBuffer);
        raster.setParameter('viewProj', viewProj);
        raster.setParameter('viewport', viewport);
        raster.setParameter('depthParams', depthParams);
        raster.setParameter('worldBase', worldBase);
        raster.setupIndirectDispatch(slot);
        out.push(args, raster);
        return drawSlot;
    }

    /**
     * Frees the hybrid raster mode's computes and software work list (see {@link _ensureSw}),
     * for a view back on hardware rasterization. Its next hybrid frame creates them again.
     */
    releaseSw() {
        const sw = this._sw;
        if (!sw) return;
        for (const compute of [sw.cull, sw.cull2, ...sw.args, ...sw.raster]) compute.destroy();
        sw.list?.destroy();
        sw.readback?.destroy();
        this._sw = null;
    }

    /**
     * Re-applies the cut queue binding and capacity after {@link MeshletView#growCutQueue}.
     *
     * @param {MeshletView} view - The view.
     */
    bindQueueState(view) {
        for (const compute of [...this.rootAdmit, ...this.queueStages.map(s => s.compute)]) {
            compute.setParameter('cutQueue', view.cutQueueBuffer);
            compute.setParameter('queueCapacity', view.cutQueueCapacity);
        }
        for (const { args } of this.queueStages) {
            args.setParameter('queueCapacity', view.cutQueueCapacity);
        }
        this.cutEmit.setParameter('cutQueue', view.cutQueueBuffer);
        this.cutEmit.setParameter('queueCapacity', view.cutQueueCapacity);
        this.cutEmitArgs.setParameter('itemCapacity', view.cutQueueCapacity);
    }

    destroy() {
        // each compute owns its uniform buffers and bind groups; the shaders are shared
        if (this._chains) {
            for (const compute of this._computes()) compute.destroy();
            this._chains = null;
        }
        this.releaseSw();

        // the shaders and the placeholder HZB are shared across cullers unless this one
        // compiled its own set
        if (this._ownsShaders) {
            this.shaders.destroy();
        }
        this.rootBandsBuffer?.destroy();
        this.rootBandsBuffer = null;
        this.shaders = null;
        this.dummyHzb = null;
    }

    /**
     * Binds the world's page pool and record buffer to the cull and index writes; again whenever
     * they grow (each is then a new buffer, see {@link MeshletWorld#growPagePool}).
     *
     * @private
     */
    _bindPagePool() {
        const world = this.world;
        const records = world.recordBuffer;
        for (const compute of [this.indexWrite, this.indexWritePhase2]) {
            compute.setParameter('pagePool', world.pagePool);
            compute.setParameter('meshletRecordPool', records);
        }
        if ((this.shaders.raster || this.shaders.sphereReference) && world.pagePool) this.meshletCull.setParameter('pagePool', world.pagePool);
        for (const compute of this._cullComputes()) compute.setParameter('meshletRecordPool', records);
        if (this._sw) {
            for (const compute of this._sw.raster) {
                compute.setParameter('pagePool', world.pagePool);
                compute.setParameter('meshletRecordPool', records);
            }
        }
        this._pagePoolVersion = world.pagePoolVersion;
    }

    /**
     * Sets up frame parameters and dispatches the phase-1 (or single-phase) chain. Encoded ahead
     * of the frame graph, so it executes before any of the frame's render passes.
     *
     * @param {Float32Array} frustumPlanes - 24 floats, world frustum planes (normal, distance).
     * @param {Vec3} cameraPos - Camera world position.
     * @param {number} projScale - viewportHeight / (2 * tan(fovY / 2)).
     * @param {Float32Array|number[]} viewProj - 16 floats, column-major view-projection matrix.
     * @param {MeshletHzb|null} hzb - The HZB (two-phase mode), or null.
     */
    beginFrame(frustumPlanes, cameraPos, projScale, viewProj, hzb) {
        const { device, world, view } = this;
        const swRaster = this.swRaster && !this.probeChains;
        if (swRaster) this._ensureSw();
        if (this._pagePoolVersion !== world.pagePoolVersion) this._bindPagePool();
        // the hybrid cull, or the hardware path's
        const meshletCull = swRaster ? this._sw.cull : this.meshletCull;
        // a pyramid recreated since its last build holds no depth yet, and would hide everything
        const twoPhase = this.twoPhase && !!hzb?.texture && hzb.valid;

        // frame params, one vec4 row each (CULL_PARAMS.*)
        const params = this.cullParams;
        params.set(frustumPlanes, row(CULL_PARAMS.PLANES));
        params[row(CULL_PARAMS.CAMERA) + 0] = cameraPos.x;
        params[row(CULL_PARAMS.CAMERA) + 1] = cameraPos.y;
        params[row(CULL_PARAMS.CAMERA) + 2] = cameraPos.z;
        params[row(CULL_PARAMS.CAMERA) + 3] = projScale;
        params[row(CULL_PARAMS.LOD) + 0] = this.dagPixelThreshold * this.pressureScale;
        params[row(CULL_PARAMS.LOD) + 1] = hzb?.width ?? 1;
        params[row(CULL_PARAMS.LOD) + 2] = hzb?.height ?? 1;
        params[row(CULL_PARAMS.LOD) + 3] = hzb?.mipCount ?? 1;
        params.set(viewProj, row(CULL_PARAMS.VIEW_PROJ));
        // Root admission reads last frame's pyramid, so it is only valid against the camera that
        // built it and only while that pyramid is the same texture at the same size.
        const shape = this._prevHzbShape;
        const linear = twoPhase && hzb.linear ? 1 : 0;
        const prevValid = this.occlusionAdmission && twoPhase && this._prevHzbTexture === hzb.texture &&
            shape[0] === hzb.width && shape[1] === hzb.height && shape[2] === hzb.mipCount && shape[3] === linear;
        params.set(this._prevViewProj, row(CULL_PARAMS.PREV_VIEW_PROJ));
        const prevCamera = this._prevCamera;
        params[row(CULL_PARAMS.PREV_CAMERA) + 0] = prevCamera[0];
        params[row(CULL_PARAMS.PREV_CAMERA) + 1] = prevCamera[1];
        params[row(CULL_PARAMS.PREV_CAMERA) + 2] = prevCamera[2];
        params[row(CULL_PARAMS.PREV_CAMERA) + 3] = prevValid ? Math.max(this.occludedThresholdScale, 1) : 0;
        params[row(CULL_PARAMS.PREV_VIEW_DIR) + 0] = prevCamera[3];
        params[row(CULL_PARAMS.PREV_VIEW_DIR) + 1] = prevCamera[4];
        params[row(CULL_PARAMS.PREV_VIEW_DIR) + 2] = prevCamera[5];
        params[row(CULL_PARAMS.TRIANGLE_LIMIT) + 0] = this.minTrianglePixels * this.pressureScale;
        params[row(CULL_PARAMS.TRIANGLE_LIMIT) + 1] = this.minTriangleMaxError * this.pressureScale;
        // this frame's camera and pyramid are what the next frame's admission tests against
        this._prevViewProj.set(viewProj);
        prevCamera[0] = cameraPos.x;
        prevCamera[1] = cameraPos.y;
        prevCamera[2] = cameraPos.z;
        prevCamera[3] = this.viewDir?.x ?? 0;
        prevCamera[4] = this.viewDir?.y ?? 0;
        prevCamera[5] = this.viewDir?.z ?? 1;
        this._prevHzbTexture = twoPhase ? hzb.texture : null;
        if (twoPhase) {
            shape[0] = hzb.width;
            shape[1] = hzb.height;
            shape[2] = hzb.mipCount;
            shape[3] = linear;
        } else {
            shape.fill(0);
        }
        // base of the texture-mip feedback marks inside the requests buffer (= page count)
        params[row(CULL_PARAMS.STREAMING) + 0] = world.totalPages;
        params[row(CULL_PARAMS.STREAMING) + 1] = this.orthoScale;
        params[row(CULL_PARAMS.STREAMING) + 2] = this.cullFlags;
        params[row(CULL_PARAMS.STREAMING) + 3] = this.casterPlaneCount;
        params.set(this.casterPlanes, row(CULL_PARAMS.CASTER_PLANES));
        params[row(CULL_PARAMS.VIEW_DIR) + 0] = this.viewDir?.x ?? 0;
        params[row(CULL_PARAMS.VIEW_DIR) + 1] = this.viewDir?.y ?? 0;
        params[row(CULL_PARAMS.VIEW_DIR) + 2] = this.viewDir?.z ?? 1;
        params[row(CULL_PARAMS.VIEW_DIR) + 3] = this.priorityOrigin ? this.cameraLodThreshold : 0;
        // root admission: projected size from the priority origin, ranked into log bands
        const origin = this.priorityOrigin ?? cameraPos;
        params[row(CULL_PARAMS.ROOT_PRIORITY) + 0] = origin.x;
        params[row(CULL_PARAMS.ROOT_PRIORITY) + 1] = origin.y;
        params[row(CULL_PARAMS.ROOT_PRIORITY) + 2] = origin.z;
        params[row(CULL_PARAMS.ROOT_PRIORITY) + 3] = this.priorityOrigin ? this.priorityProjScale : projScale;
        params[row(CULL_PARAMS.ROOT_BANDS) + 0] = MESHLET_ROOT_BAND_MAX_PIXELS;
        params[row(CULL_PARAMS.ROOT_BANDS) + 1] = MESHLET_ROOT_BANDS / MESHLET_ROOT_BAND_OCTAVES;
        params[row(CULL_PARAMS.ROOT_BANDS) + 2] = MESHLET_ROOT_BANDS;
        // per-bucket LOD thresholds and size cuts; the shared rows carry their smallest, for the
        // tests that cover mixed buckets (chunk skipping, the cell size cull)
        const lod = this.dagPixelThreshold * this.pressureScale;
        let minLod = Infinity, minRoot = Infinity;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            const bucketLod = lod * this.bucketThresholdScales[b];
            const bucketRoot = this.rootMinPixels * this.bucketRootMinScales[b];
            params[row(CULL_PARAMS.BUCKET_LOD) + b] = bucketLod;
            params[row(CULL_PARAMS.BUCKET_ROOT) + b] = bucketRoot;
            minLod = Math.min(minLod, bucketLod);
            minRoot = Math.min(minRoot, bucketRoot);
        }
        params[row(CULL_PARAMS.BUCKET_LOD) + 3] = minLod;
        params[row(CULL_PARAMS.BUCKET_ROOT) + 3] = this.rootHysteresis;
        params[row(CULL_PARAMS.ROOT_BANDS) + 3] = minRoot;

        // The cull parameters reach the shaders as uniforms, copied when each compute is
        // dispatched below. The counters (the cut budget among them) clear in-encoder: the
        // director's index-demand readback copy is encoded earlier this frame and must see last
        // frame's values. The requests buffer is the residency's to clear, after its readback.
        const encoder = device.getCommandEncoder();
        // only the counters - the visible-cell list after them is written up to its count
        encoder.clearBuffer(view.countersBuffer.impl.buffer, 0, MESHLET_COUNTER_CLEAR_U32S * 4);
        encoder.clearBuffer(this.rootBandsBuffer.impl.buffer, 0, this.rootBandsBuffer.byteSize);
        // Claim bits clear on the GPU (one bit per instance-meshlet pair reaches tens of MB),
        // all but last frame's persistent admission region, which the root classify reads for
        // hysteresis. This frame's region is cleared for the admission to fill.
        const prevBase = this.persistBase + this._parity * this.persistWords;
        const nextBase = this.persistBase + (1 - this._parity) * this.persistWords;
        encoder.clearBuffer(view.claimBitsBuffer.impl.buffer, 0, this.persistBase * 4);
        encoder.clearBuffer(view.claimBitsBuffer.impl.buffer, nextBase * 4, this.persistWords * 4);
        if (swRaster) {
            // last frame's header first, while the stats are on
            if (this.swStats) this._readSwStats();
            encoder.clearBuffer(this._sw.list.impl.buffer, 0, MESHLET_SW_LIST.HEADER * 4);
            meshletCull.setParameter('swMaxPixels', this.swMaxPixels);
            meshletCull.setParameter('swStats', this.swStats ? 1 : 0);
            this._sw.cull2.setParameter('swMaxPixels', this.swMaxPixels);
            this._sw.cull2.setParameter('swStats', this.swStats ? 1 : 0);
            // the hardware subset's demand is metered once: by phase 2 when phase 1 ran as such,
            // else by the single phase - a frame without a valid pyramid still runs phase 2
            // (see dispatchPhase2), which would count the same clusters again
            meshletCull.setParameter('swCountDemand', twoPhase ? 0 : 1);
            this._sw.cull2.setParameter('swCountDemand', twoPhase ? 1 : 0);
        }
        const hysteresis = this.hysteresis && this._hasPrevious;
        this.rootClassify.setParameter('prevBase', prevBase);
        this.rootClassify.setParameter('hasPrevious', hysteresis ? 1 : 0);
        for (const compute of this.rootAdmit) {
            compute.setParameter('nextBase', nextBase);
        }
        this._parity = 1 - this._parity;
        this._hasPrevious = this.hysteresis;

        // per-frame indirect slots
        // one draw slot per bucket per phase: [phase 1 buckets..., phase 2 buckets...]
        const drawSlots = this._drawSlots;
        const slotCount = this.probeChains ? 0 : (view.singlePhase ? 1 : 2) * MESHLET_BUCKET_COUNT;
        drawSlots.length = slotCount;
        for (let i = 0; i < slotCount; i++) {
            drawSlots[i] = device.getIndirectDrawSlot();
        }
        this._dispatchSlotCells = device.getIndirectDispatchSlot();
        this._dispatchSlotStages = device.getIndirectDispatchSlot(Math.max(this.stageCount, 1));
        this._dispatchSlotCull = device.getIndirectDispatchSlot();
        this._dispatchSlotRoots = device.getIndirectDispatchSlot();
        this._dispatchSlotBands = device.getIndirectDispatchSlot(MESHLET_ROOT_BANDS);
        this._dispatchSlotSelected = device.getIndirectDispatchSlot();
        this._dispatchSlotWrite = this.probeChains ? -1 : device.getIndirectDispatchSlot();

        this._hzbTexture = twoPhase ? hzb.texture : null;
        this._swPhase = swRaster;
        meshletCull.setParameter('hzbTexture', this._hzbTexture ?? this.dummyHzb);
        // last frame's pyramid: the texture this frame's HZB passes overwrite later, after admission
        this.rootClassify.setParameter('hzbTexture', this._hzbTexture ?? this.dummyHzb);

        // the per-cell passes all run one workgroup per visible cell, from the one argument slot
        this.cellArgs.setParameter('dispatchSlot', this._dispatchSlotCells);
        this.cellArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.rootClassify.setupDispatch(MESHLET_STRIDED_GROUPS);
        const queueStages = this.queueStages;
        for (let index = 0; index < queueStages.length; index++) {
            const { args, compute } = queueStages[index];
            args.setParameter('dispatchSlot', this._dispatchSlotStages + index);
            args.setParameter('indirectDispatch', device.indirectDispatchBuffer);
            args.setupDispatch(1);
            compute.setParameter('hzbTexture', this._hzbTexture ?? this.dummyHzb);
            compute.setupDispatch(MESHLET_STRIDED_GROUPS);
        }

        this.rootArgs.setParameter('dispatchSlot', this._dispatchSlotRoots);
        this.rootArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.rootBandArgs.setParameter('firstSlot', this._dispatchSlotBands);
        this.rootBandArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.rootScatter.setupDispatch(MESHLET_STRIDED_GROUPS);
        for (let band = 0; band < MESHLET_ROOT_BANDS; band++) {
            this.rootAdmit[band].setupDispatch(MESHLET_STRIDED_GROUPS);
        }
        this.selectedArgs.setParameter('dispatchSlot', this._dispatchSlotSelected);
        this.selectedArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);

        // phase-1 (or single-phase) chain
        meshletCull.setParameter('phase', twoPhase ? 1 : 0);

        this.cutEmitArgs.setParameter('dispatchSlot', this._dispatchSlotCull);
        this.cutEmitArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.cutEmitArgs.setupDispatch(1);
        this.cutEmit.setupDispatch(MESHLET_STRIDED_GROUPS);
        this.selectedArgs.setupDispatch(1);
        meshletCull.setupDispatch(MESHLET_STRIDED_GROUPS);
        if (this.probeChains) {
            device.computeDispatch(this.probeChains.traversal, this.probeReference ? 'MeshletCombinedTraversal' : 'MeshletCasterTraversal');
            if (this.probeChains.sphere) {
                this.meshletCullPhase2.setupDispatch(MESHLET_STRIDED_GROUPS);
                device.computeDispatch(this.probeChains.sphere, 'MeshletSphereOverlap');
            }
            device.computeDispatch(this.probeChains.overlap, this.probeReference ? 'MeshletCombinedOverlap' : 'MeshletCasterOverlap');
            return;
        }

        this.finalizeArgs.setParameter('indirectDraw', device.indirectDrawBuffer);
        this.finalizeArgs.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.finalizeArgs.setParameter('dispatchSlot', this._dispatchSlotWrite);
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            this.finalizeArgs.setParameter(DRAW_SLOT_NAMES[b], this._drawSlots[b]);
        }
        this.finalizeArgs.setupDispatch(1);
        this.indexWrite.setupDispatch(MESHLET_STRIDED_GROUPS);

        const chains = swRaster ? this._sw.chains : this._chains;
        const names = this._passNames;
        const profiler = device.gpuProfiler;
        if (profiler?.enabled && (profiler.passDetail || Tracing.get(TRACEID_GPU_TIMINGS))) {
            // each stage in its own pass, so the profiler times them apart: classification
            // scales with the instances in view, admission with the root pages it checks, and
            // triangle emission apart from the cluster cull
            device.computeDispatch(chains.cells, names.cellCull);
            device.computeDispatch(chains.classifyScatter, names.rootClassify);
            device.computeDispatch(chains.admit, names.rootAdmit);
            if (chains.cut.length) device.computeDispatch(chains.cut, names.residentCut);
            device.computeDispatch(chains.select, names.cutEmit);
            device.computeDispatch(chains.cull, names.cullPhase1);
            device.computeDispatch(chains.write, names.indexWrite);
        } else {
            // one pass: every dispatch is its own usage scope, so the indirect arguments one
            // writes are visible to the next without a pass boundary
            device.computeDispatch(chains.phase1, names.cull);
        }

        for (let i = 0; i < view.meshInstances.length; i++) {
            view.meshInstances[i].setIndirect(null, this._drawSlots[i]);
        }
    }

    /**
     * Dispatches the phase-2 chain: reset counters, re-cull with the HZB test (emitting only
     * newly visible clusters, updating visibility bits), rebuild args and indices. Must be
     * encoded after the phase-1 draws and the HZB build.
     */
    dispatchPhase2() {
        const { device } = this;
        const swRaster = this._swPhase;
        const meshletCull = swRaster ? this._sw.cull2 : this.meshletCullPhase2;

        meshletCull.setParameter('hzbTexture', this._hzbTexture ?? this.dummyHzb);
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            this.finalizeArgsPhase2.setParameter(DRAW_SLOT_NAMES[b], this._drawSlots[MESHLET_BUCKET_COUNT + b]);
        }
        this.finalizeArgsPhase2.setParameter('indirectDraw', device.indirectDrawBuffer);
        this.finalizeArgsPhase2.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        this.finalizeArgsPhase2.setParameter('dispatchSlot', this._dispatchSlotWrite);

        this.resetPhase2.setupDispatch(1);
        meshletCull.setupDispatch(MESHLET_STRIDED_GROUPS);
        this.finalizeArgsPhase2.setupDispatch(1);
        this.indexWritePhase2.setupDispatch(MESHLET_STRIDED_GROUPS);

        device.computeDispatch((swRaster ? this._sw.chains : this._chains).phase2, this._passNames.cullPhase2);
    }

    /**
     * Reads back the software work list header into {@link lastSwStats} (encoded now, so it
     * sees last frame's final values).
     *
     * @private
     */
    _readSwStats() {
        const sw = this._sw;
        if (sw.statsBusy) return;
        sw.statsBusy = true;
        sw.readback ??= new WebgpuReadbackPool(this.device);
        sw.readback.read(sw.list, 0, MESHLET_SW_LIST.HEADER * 4, sw.statsData).then((data) => {
            sw.statsBusy = false;
            const stats = this.lastSwStats;
            stats.clusters = data[MESHLET_SW_LIST.COUNT];
            stats.phase1 = data[MESHLET_SW_LIST.PHASE1];
            stats.swTriangles = data[MESHLET_SW_LIST.TRIANGLES];
            stats.hwTriangles = data[MESHLET_SW_LIST.HW_TRIANGLES];
        }).catch(() => {
            sw.statsBusy = false;
        });
    }
}

export { MeshletCuller };
