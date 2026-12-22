import {
    BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, BUFFER_STATIC, FUNC_EQUAL, INDEXFORMAT_UINT32, PRIMITIVE_TRIANGLES,
    STENCILOP_REPLACE, STENCILOP_ZERO
} from '../../platform/graphics/constants.js';
import { Debug } from '../../core/debug.js';
import { IndexBuffer } from '../../platform/graphics/index-buffer.js';
import { StencilParameters } from '../../platform/graphics/stencil-parameters.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { WebgpuReadbackPool } from '../../platform/graphics/webgpu/webgpu-readback-pool.js';
import {
    claimWordCount, CUT_BUDGET, MESHLET_BUCKET_COUNT, MESHLET_COLOR_MODE, MESHLET_COUNTER, MESHLET_COUNTER_U32S, MESHLET_MAX_DRAW_RECORDS,
    MESHLET_VISIBLE_CELLS_BASE, RECORD_U32S, ROOT_LIST_U32S
} from './constants.js';
import { GraphNode } from '../graph-node.js';
import { Mesh } from '../mesh.js';
import { MeshInstance } from '../mesh-instance.js';
import { MeshletCuller } from './meshlet-culler.js';
import { visWordCount } from './meshlet-world-budget.js';

/**
 * @import { CameraComponent } from '../../framework/components/camera/component.js'
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { MeshletWorld } from './meshlet-world.js'
 * @import { MeshletCullShaders } from './meshlet-cull-shaders.js'
 * @import { MeshletHzb } from './meshlet-hzb.js'
 * @import { Texture } from '../../platform/graphics/texture.js'
 * @import { Material } from '../materials/material.js'
 */

// the draw index buffer is never smaller than one triangle, so an empty view still binds a
// valid buffer
const MIN_INDICES = 3;

// smallest share of a view's index capacity a bucket keeps when capacity follows demand
const RESLICE_FLOOR = 0.02;

// fraction of the capacity that must move before the bucket ranges are re-divided
const RESLICE_HYSTERESIS = 0.1;

// The least an index buffer grows by when it must reallocate, as a multiple of its total.
const INDEX_GROW_STEP = 1.5;

// Least index capacity of a bucket sized to the hybrid raster's hardware subset: a few hundred
// kilobytes, so a bucket that is briefly empty does not reallocate as soon as it is not.
const HW_INDEX_FLOOR = 1 << 16;

// LOD pressure reported while roots are rejected: between the budget controller's ease and
// starve thresholds, so it holds its current error scale
const ROOT_REJECTED_PRESSURE = 0.7;

// bytes per u32 of a word-addressed buffer
const BYTES_PER_WORD = 4;

/**
 * A view's counters, as last read back.
 *
 * @typedef {object} MeshletViewDemand
 * @property {number[]} indices - Index demand per bucket of the whole selected cut, unclamped.
 * @property {number} records - Record demand.
 * @property {number} cutQueue - Cut queue demand.
 * @property {number[]} hwIndices - Index demand per bucket of the clusters the hybrid raster
 * keeps in hardware (zero in a hardware-only frame).
 * @property {boolean} hwValid - The read frame ran the hybrid cull, so hwIndices is its demand.
 * @property {number} demoted - Records the hybrid cull sent to software because their index range
 * did not fit.
 * @property {number} dropped - Records drawn by neither rasterizer: no index range, no fallback.
 * @ignore
 */

// Initial cut queue entries (8 bytes each). It grows to the queued-task demand by readback; an
// overflowing frame only leaves the dropped tasks' groups coarse.
const CUT_QUEUE_INITIAL = 1 << 16;

// words of a view's cut budget: used indices per bucket, used records, rejected record demand,
// then the cut queue entries admitted roots claimed

/**
 * @param {ArrayLike<number>} values - Per-bucket values.
 * @returns {number} Their sum over the draw buckets.
 * @ignore
 */
const sumBuckets = (values) => {
    let sum = 0;
    for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) sum += values[b];
    return sum;
};

/**
 * The per-camera half of the meshlet pipeline: everything that depends on one camera's cull
 * result. Owns the frame working buffers (cull params, counters, work items, records, claim
 * bits), the persistent occlusion visibility bits, the GPU-written draw index buffer with its
 * mesh instances and the culling compute chains. Everything else - page pool,
 * meshlet/object/material data, streaming residency, textures, the shared feedback requests
 * buffer and the budget - lives on the world and is shared by all views; request marks from
 * concurrent views union naturally (max semantics). The HZB and the draw passes belong to the
 * director group, shared by every world's view of the camera.
 *
 * @ignore
 */
class MeshletView {
    /** @type {GraphicsDevice} */
    device;

    /** @type {CameraComponent|null} */
    cameraComponent;

    /** @type {MeshletWorld} */
    world;

    /** @type {MeshletCuller|null} - null once destroyed. */
    culler = null;

    /**
     * The camera's HZB, the director group's (one pyramid per camera, shared by every world's
     * view of it); set while the view culls two-phase.
     *
     * @type {MeshletHzb|null}
     */
    hzb = null;

    /**
     * Resolves the HZB's depth source as its mip 0 pass executes - see MeshletHzb#resize.
     *
     * @type {(() => Texture|null)|null}
     * @ignore
     */
    _hzbSource = null;

    /** @type {boolean} - whether this view culls two-phase this frame. */
    useOcclusion = false;

    /** @type {boolean} - one cull pass, no occlusion test, no phase 2 (shadow views). */
    singlePhase = false;

    /**
     * One mesh instance per bucket per phase - phase 1 first, then phase 2 (a single-phase view
     * has one set). They share one mesh, whose index buffer is {@link indexBuffer}.
     *
     * @type {MeshInstance[]}
     */
    meshInstances = [];

    /** @type {IndexBuffer|null} - the GPU-written draw indices. */
    indexBuffer = null;

    /**
     * This view's index capacity per bucket: the capacity root admission and the cut charge
     * the whole selected cut against, and - except while {@link hwIndexSizing} - its slice of the
     * index buffer.
     *
     * @type {number[]}
     */
    indexCapacity = [];

    /**
     * Whether the index buffer is sized to the hardware subset of the cut rather than the whole
     * cut: set while the view rasterizes small clusters in software (hybrid raster mode, see
     * {@link applyPendingGrowth}). The software clusters still charge {@link indexCapacity} -
     * the LOD cut and its budget are the same in both modes - but take no index buffer space.
     *
     * @type {boolean}
     */
    hwIndexSizing = false;

    /** @type {number[]} - the hardware subset's bucket ranges while {@link hwIndexSizing}. @private */
    _hwCapacity = [0, 0, 0];

    /** @private */
    _hwTarget = [0, 0, 0];

    /** @type {boolean} - a hardware demand readback has sized {@link _hwCapacity} since it was entered. @private */
    _hwSized = false;

    /** @type {number[]} - per bucket, readbacks in a row that its hardware range could shrink. @private */
    _hwLowFrames = [0, 0, 0];

    /** @type {number} - index buffer allocations made over the view's life, the first included. */
    indexAllocations = 0;

    /** @type {StorageBuffer} - the cull counters, then this frame's visible cells. */
    countersBuffer;

    /** @type {WebgpuReadbackPool} - staging for the counter readbacks. */
    readbackPool;

    /** @type {StorageBuffer|null} - root admission entries, possibly borrowed (see {@link rootListCapacity}). */
    rootListBuffer = null;

    /** @type {StorageBuffer|null} - the claim plane, possibly borrowed. */
    claimBitsBuffer = null;

    /** @type {StorageBuffer|null} - the persistent visibility bits, or the world's placeholder. */
    visBitsBuffer = null;

    /** @type {StorageBuffer|null} - Independent pair claims for the sphere reference cut. */
    sphereBitsBuffer = null;

    /** @type {number} - records {@link recordsBuffer} holds. */
    recordCapacity = 0;

    /** @type {StorageBuffer|null} - this frame's records, read by the draws. */
    recordsBuffer = null;

    /** @type {StorageBuffer|null} - this frame's selected meshlets, one entry per record. */
    selectedMeshletsBuffer = null;

    /** @type {Mesh|null} @private */
    _mesh = null;

    /** @type {GraphNode|null} @private */
    _node = null;

    /** @type {boolean} - the director reported this view's deferred instances. @ignore */
    _rootBudgetWarned = false;

    /** @type {StorageBuffer|null} - the queued cut's tasks, (instance, group row) pairs. */
    cutQueueBuffer = null;

    /** @type {number} - entries {@link cutQueueBuffer} holds. */
    cutQueueCapacity = 0;

    /** @type {boolean} - false when visBitsBuffer is the world's shared placeholder. */
    _ownsVisBits = true;

    /** @type {boolean} - false when claimBitsBuffer is borrowed from a sibling-view pool. */
    _ownsClaimBits = true;

    /** @type {boolean} - false when rootListBuffer is borrowed from a sibling-view pool. */
    _ownsRootList = true;

    /**
     * Instances {@link rootListBuffer} holds root-admission entries for (ROOT_LIST_U32S words
     * each: the classify-order list, then its band-sorted copy).
     *
     * @type {number}
     */
    rootListCapacity = 0;

    _countersData = new Uint32Array(MESHLET_COUNTER_U32S);

    _countersReadBusy = false;

    /** @type {MeshletViewDemand|null} */
    _pendingDemand = null;

    /**
     * The demand record each readback fills in place; {@link lastDemand} and _pendingDemand
     * point at it once the first readback lands.
     *
     * @private
     */
    _demand = { indices: [0, 0, 0], records: 0, cutQueue: 0, hwIndices: [0, 0, 0], hwValid: false, demoted: 0, dropped: 0 };

    /** @private */
    _growTarget = [0, 0, 0];

    /** @private */
    _reslice = [0, 0, 0];

    /**
     * Last capacity demand of the complete selected cut plus attempted refinements, before
     * visibility culling. Kept after {@link applyPendingGrowth} consumes _pendingDemand.
     * Actual draw counts are reported separately by {@link renderedMeshlets}; occlusion can
     * suppress drawing without reducing the capacity needed to select the same LOD next frame.
     *
     * @type {MeshletViewDemand|null}
     */
    lastDemand = null;

    /**
     * Root admission counters from the last readback: root indices admitted and rejected per
     * bucket, candidate instances (visible, above the sub-pixel cut), instances rejected for
     * capacity, instances whose root pages were not resident, instances cut as sub-pixel, and
     * cut groups that would have refined but waited for their pages.
     *
     * @type {{admitted: number[], rejected: number[], candidates: number, rejectedInstances: number, unready: number, subpixel: number, occluded: number, waiting: number}}
     */
    lastRoots = { admitted: [0, 0, 0], rejected: [0, 0, 0], candidates: 0, rejectedInstances: 0, unready: 0, subpixel: 0, occluded: 0, waiting: 0 };

    /** @type {number} - Rendered meshlets across both phases from the last completed readback. */
    renderedMeshlets = 0;

    /**
     * Occupancy at which a buffer grows. Demand is read back a frame or two late, so growth
     * must lead it: waiting for an actual overflow means a clamped frame, and a clamped frame
     * is not just missing triangles. With occlusion on, the missing draws punch holes in the
     * HZB that phase 2 reads as disocclusion: it records a false visible set in the visibility
     * bits and marks its pages, a page-demand burst that evicts the hot working set. Dropped
     * records are missing draws just the same.
     *
     * @type {number}
     */
    growAt = 0.7;

    /** @type {number} - demand multiplier when growing; over-allocating beats clamping. */
    growTo = 1.6;

    /**
     * Occupancy below which the index buffer is a candidate for shrinking. The gap to
     * {@link growAt} is the hysteresis band: a shrink retargets to demand * growTo, landing at
     * ~0.62 occupancy, comfortably under the 0.7 that triggers growth again.
     *
     * @type {number}
     */
    shrinkAt = 0.35;

    /**
     * Consecutive frames demand must stay under {@link shrinkAt} before shrinking: ~10 s at 60
     * fps. Looking around a dense scene swings demand several-fold between directions, so
     * shrinking waits long enough that a camera turning away from the dense part does not cost
     * a reallocation it undoes as soon as it turns back.
     *
     * @type {number}
     */
    shrinkFrames = 600;

    _lowFrames = 0;

    /**
     * This view's slice of the world's shared index budget, in indices. Set by the director each
     * frame in proportion to what every view is asking for; 0 means "not yet allocated", and the
     * world's whole ceiling applies.
     *
     * @type {number}
     */
    indexShare = 0;

    /** @type {Array<object>|null} */
    _appliedMaterials = null;

    /**
     * Whether this view rasterizes small clusters in software this frame (hybrid raster mode,
     * see MeshletDirector#rasterMode). Set by the director before the cull is encoded.
     *
     * @type {boolean}
     */
    swRaster = false;

    /**
     * This view's first record in its camera's visibility buffer payload space: the record
     * capacities of the camera's earlier views. Set by the director group each frame.
     *
     * @type {number}
     */
    swWorldBase = 0;

    /**
     * Every full-screen resolve mesh instance of this view's software pixels created so far (see
     * {@link ensureSwResolve}), for the per-frame parameters they all take.
     *
     * @type {MeshInstance[]|null}
     */
    swResolveInstances = null;

    /** @type {Mesh|null} - the resolves' full-screen triangle. @private */
    _swMesh = null;

    /** @type {MeshInstance[]|null} - the debug colour modes' resolves, per phase. @private */
    _swDebug = null;

    /** @type {MeshInstance[]|null} - the lit colour modes' depth exports, per phase. @private */
    _swExport = null;

    /** @type {MeshInstance[]|null} - the lit colour modes' resolves, per phase. @private */
    _swShade = null;

    /**
     * The picker's resolve (see MeshletDirector#preparePicking).
     *
     * @type {MeshInstance|null}
     * @ignore
     */
    _swPick = null;

    /**
     * The pick resolve's visibility buffer pixels per target pixel (xy).
     *
     * @type {Float32Array}
     * @ignore
     */
    _swPickTarget = new Float32Array(4);

    /** @type {StencilParameters|null} - what the bucket instances write (see setSwShade). @private */
    _bucketStencil = null;

    /** @type {StencilParameters|null} @private */
    _stencilZero = null;

    /** @type {boolean|null} - whether the lit resolves gate by stencil (null: not set up). @private */
    _swStencil = null;

    /**
     * The resolves' visibility buffer size and payload range: width, height, first record,
     * record count. Owned per view, as the mesh instances reference it.
     *
     * @type {Float32Array}
     * @ignore
     */
    _swVisInfo = new Float32Array(4);

    /**
     * The resolves' scene depth of 1/w (x + y / w) and SWRASTER tint flag (z), per view as the
     * tint follows this view's world's colour mode.
     *
     * @type {Float32Array}
     * @ignore
     */
    _swVisDepth = new Float32Array(4);

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {MeshletWorld} world - The finalized world.
     * @param {CameraComponent|null} cameraComponent - The camera this view culls and draws
     * for, or null for a view not driven by a scene camera (shadow cascades).
     * @param {object} [options] - View options.
     * @param {{ buffer: object, words: number }|null} [options.visCarry] - Previous visibility
     * bits to GPU-copy into this view's fresh visBits (rebuild retention). Not owned.
     * @param {number[]|null} [options.capCarry] - Previous per-bucket demand-grown index
     * capacities (rebuild retention): starting back at the initial allocation would clamp draws
     * while the demand readback is in flight (see {@link growAt}).
     * @param {MeshletCullShaders|null} [options.cullShaders] - Shared compiled cull shaders.
     * @param {boolean} [options.singlePhase] - Cull in one pass with no occlusion test. Skips
     * the visibility bits, the HZB and the phase-2 half of the pipeline, and halves the mesh
     * instance count. Shadow views use this.
     * @param {boolean} [options.castShadow] - Register this view's mesh instances as shadow
     * casters rather than as directly-drawn camera geometry.
     * @param {StorageBuffer|null} [options.sharedClaimBits] - Claim bits to borrow instead of
     * allocating. Only safe between views whose cull chains are encoded strictly back to back
     * (the shadow cascades) - never with a two-phase view, whose phase 2 is encoded later in
     * the frame and still depends on the claim state phase 1 left behind.
     * @param {StorageBuffer|null} [options.sharedRootList] - Root list to borrow, under the same
     * back-to-back restriction.
     * @param {number} [options.initialIndexScale] - Fraction of the world's initial index
     * budget this view starts with (see MeshletDirector#shadowInitialIndexScale).
     */
    constructor(device, world, cameraComponent, options = {}) {
        const {
            visCarry = null, capCarry = null, cullShaders = null,
            singlePhase = false, castShadow = false, sharedClaimBits = null,
            sharedRootList = null, initialIndexScale = 1
        } = options;
        this.device = device;
        this.world = world;
        this.cameraComponent = cameraComponent;
        this.singlePhase = singlePhase;

        const visWords = visWordCount(world.totalPairs, world.instanceCount);
        // the claim plane also holds one off-frustum refinement flag per pair after the
        // admission bits (see meshletCutWGSL)
        const claimWords = claimWordCount(world.totalPairs, world.instanceCount);
        // the counters, then this frame's visible-cell list (see MESHLET_VISIBLE_CELLS_BASE)
        const counterWords = MESHLET_VISIBLE_CELLS_BASE + (world.cells?.cellCount ?? 0);
        this.countersBuffer = new StorageBuffer(device, counterWords * BYTES_PER_WORD, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
        // demand readbacks go through a pooled staging buffer, the same way the residency's
        // request-marks readback does, rather than allocating a staging buffer per read
        this.readbackPool = new WebgpuReadbackPool(device);
        this.rootListCapacity = sharedRootList ?
            Math.floor(sharedRootList.byteSize / (ROOT_LIST_U32S * BYTES_PER_WORD)) : world.rootListItems;
        this.rootListBuffer = sharedRootList ??
            new StorageBuffer(device, this.rootListCapacity * ROOT_LIST_U32S * BYTES_PER_WORD, BUFFERUSAGE_COPY_DST);
        this._ownsRootList = !sharedRootList;
        this.claimBitsBuffer = sharedClaimBits ?? new StorageBuffer(device, claimWords * BYTES_PER_WORD, BUFFERUSAGE_COPY_DST);
        this._ownsClaimBits = !sharedClaimBits;
        // Records are demand-grown like the index buffer. Sizing them for the worst case (every
        // meshlet of every instance drawn at once) reaches gigabytes on scattered scenes, while
        // a real frame's LOD cut emits a few hundred thousand records. The counters report
        // unclamped demand, so the buffer starts small and grows to what frames actually ask
        // for - up to the budget's ceiling, when there is one.
        const recordCeiling = this.recordCeiling;
        this.recordCapacity = Math.min(recordCeiling, world.initialRecords || recordCeiling);
        Debug.assert(this.recordCapacity <= MESHLET_MAX_DRAW_RECORDS, `MeshletView: ${this.recordCapacity} records exceed the draw index encoding`);
        this.selectedMeshletsBuffer = new StorageBuffer(device, Math.max(this.recordCapacity * 8, 16), BUFFERUSAGE_COPY_DST);
        // used indices per bucket, used records, rejected record demand, admitted roots' queue entries
        // the queued cut's task queue (see MeshletCuller#queueCut), demand-grown like the records
        // The diagnostic has no draw-driven buffer growth. Allow up to 4 MiB of scratch
        // queue so a camera cut can be measured without waiting for the next frame.
        this.cutQueueCapacity = Math.min(cullShaders?.countOnly ? 1 << 19 : CUT_QUEUE_INITIAL, this.cutQueueCeiling);
        this.cutQueueBuffer = new StorageBuffer(device, this.cutQueueCapacity * 8, BUFFERUSAGE_COPY_DST);
        // persistent visibility bits for two-phase occlusion (never cleared - phase 2 maintains
        // them), carried across a rebuild for the unchanged-placement prefix (see
        // MeshletRebuildCarry). A caster probe uses a private bitset to deduplicate pairs
        // across independent cuts. Ordinary single-phase shadows use the placeholder.
        if (singlePhase && !cullShaders?.countOnly) {
            this.visBitsBuffer = world.dummyBits;
            this._ownsVisBits = false;
        } else {
            // WebGPU zero-initialises new buffers
            this.visBitsBuffer = new StorageBuffer(device, visWords * BYTES_PER_WORD, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
            this._ownsVisBits = true;
            if (visCarry && visCarry.words > 0) {
                const words = Math.min(visCarry.words, visWords, Math.floor(visCarry.buffer.byteSize / BYTES_PER_WORD));
                this.visBitsBuffer.copy(visCarry.buffer, 0, 0, words * BYTES_PER_WORD);
            }
        }

        // A shadow probe stops at the selected cut. It has no draws, index buffer or draw
        // records. Only its selection and queue capacities can constrain the traversal.
        if (cullShaders?.countOnly) {
            if (cullShaders.sphereReference) {
                this.sphereBitsBuffer = new StorageBuffer(device, visWords * BYTES_PER_WORD, BUFFERUSAGE_COPY_DST);
            }
            this.indexCapacity = world.indexWorst.slice();
            this.culler = new MeshletCuller(device, world, this, cullShaders);
            return;
        }

        // this view's slice of the demand-grown draw index space (carried across a rebuild,
        // ceilinged at the worst case - every meshlet drawn - so carries can never compound
        // past what the scene could possibly want)
        this.indexCapacity = [];
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            this.indexCapacity.push(Math.min(
                Math.max(Math.floor(world.indexCapacity[b] * initialIndexScale), capCarry?.[b] ?? 0),
                world.indexWorst[b]));
        }
        this._clampToCeiling(this.indexCapacity);
        this._allocIndexBuffer();

        const mesh = new Mesh(device);
        mesh.indexBuffer[0] = this.indexBuffer;
        mesh.primitive[0] = { type: PRIMITIVE_TRIANGLES, base: 0, count: 0, indexed: true };
        this._mesh = mesh;

        // materials are shared across views; the per-view records buffer rides as an instance
        // parameter
        this._node = new GraphNode('MeshletView');
        const instanceCount = (singlePhase ? 1 : 2) * MESHLET_BUCKET_COUNT;
        for (let k = 0; k < instanceCount; k++) {
            const mi = new MeshInstance(mesh, world.bucketMaterials[k % MESHLET_BUCKET_COUNT]);
            mi.node = this._node;
            // A caster must keep cull = true: ShadowRenderer short-circuits on !mi.cull and
            // never calls isVisibleFunc, which would route one caster into every cascade.
            mi.cull = castShadow;
            mi.castShadows = castShadow;
            this.meshInstances.push(mi);
        }
        this._appliedMaterials = world.bucketMaterials;

        this.recordsBuffer = new StorageBuffer(device, Math.max(this.recordCapacity * RECORD_U32S * BYTES_PER_WORD, 16), BUFFERUSAGE_COPY_DST);
        this.meshInstances.forEach(mi => mi.setParameter('records', this.recordsBuffer));

        this.culler = new MeshletCuller(device, world, this, cullShaders);
    }

    /**
     * The per-bucket ranges of {@link indexBuffer} the cull reserves draw indices in:
     * {@link indexCapacity}, or the hardware subset's ranges while {@link hwIndexSizing}.
     *
     * @type {number[]}
     */
    get hwIndexCapacity() {
        return this.hwIndexSizing ? this._hwCapacity : this.indexCapacity;
    }

    /** @type {number} - most records this view may grow to: the budget's ceiling, or the worst case. */
    get recordCeiling() {
        const ceiling = this.singlePhase ? this.world.shadowRecordCeiling : this.world.recordCeiling;
        // a drawn index carries its record in 24 bits (see MESHLET_MAX_DRAW_RECORDS), for both
        // occlusion phases together: phase 2 appends after phase 1
        const records = Math.min(this.world.recordCapacity, MESHLET_MAX_DRAW_RECORDS);
        return ceiling > 0 ? Math.min(ceiling, records) : records;
    }

    /**
     * The record capacity this view encodes this frame with: {@link recordCapacity}, or what
     * {@link applyPendingGrowth} is about to grow it to when it has not run yet this frame.
     *
     * @type {number}
     */
    get frameRecordCapacity() {
        const d = this._pendingDemand;
        if (d && this.culler && d.records > this.recordCapacity * this.growAt) {
            return Math.max(this.recordCapacity, Math.min(Math.ceil(d.records * this.growTo), this.recordCeiling));
        }
        return this.recordCapacity;
    }

    /** @type {number} - most cut queue entries this view may grow to: the budget's ceiling, or unbounded. */
    get cutQueueCeiling() {
        const ceiling = this.singlePhase ? this.world.shadowCutQueueCeiling : this.world.cutQueueCeiling;
        return ceiling > 0 ? ceiling : Infinity;
    }

    /**
     * Reallocates this view's cut queue to the observed demand. Written and consumed within
     * each frame, so nothing copies.
     *
     * @param {number} wanted - Tasks queued, unclamped.
     * @returns {boolean} True when the buffer was replaced.
     */
    growCutQueue(wanted) {
        const target = Math.min(Math.ceil(wanted * this.growTo), this.cutQueueCeiling);
        if (target <= this.cutQueueCapacity) return false;
        this.cutQueueCapacity = target;
        this.cutQueueBuffer.destroy();
        this.cutQueueBuffer = new StorageBuffer(this.device, target * 8, BUFFERUSAGE_COPY_DST);
        return true;
    }

    /**
     * Reallocates this view's record buffer to the observed demand. The contents are
     * GPU-written every frame, so nothing copies.
     *
     * @param {number} wanted - Peak record demand observed, unclamped.
     * @returns {boolean} True when the buffer was replaced.
     */
    growRecordsBuffer(wanted) {
        const target = Math.min(Math.ceil(wanted * this.growTo), this.recordCeiling);
        if (target <= this.recordCapacity) return false;
        Debug.assert(target <= MESHLET_MAX_DRAW_RECORDS, `MeshletView: ${target} records exceed the draw index encoding`);
        this.recordCapacity = target;
        this.selectedMeshletsBuffer.destroy();
        this.selectedMeshletsBuffer = new StorageBuffer(this.device, Math.max(target * 8, 16), BUFFERUSAGE_COPY_DST);
        const old = this.recordsBuffer;
        this.recordsBuffer = new StorageBuffer(this.device, Math.max(target * RECORD_U32S * BYTES_PER_WORD, 16), BUFFERUSAGE_COPY_DST);
        this.meshInstances.forEach(mi => mi.setParameter('records', this.recordsBuffer));
        this.swResolveInstances?.forEach(mi => mi.setParameter('records', this.recordsBuffer));
        old.destroy();
        return true;
    }

    /**
     * Whether the world shades this view's software pixels with the lit resolve (the lit and
     * TEXTURES colour modes) rather than the debug one.
     *
     * @type {boolean}
     */
    get swLit() {
        const mode = this.world.colorMode;
        return mode === MESHLET_COLOR_MODE.LIT || mode === MESHLET_COLOR_MODE.TEXTURES;
    }

    /**
     * A full-screen triangle resolve instance (its vertices come from the vertex index alone).
     *
     * @param {Material} material - Its material.
     * @param {Float32Array} target - Its meshletVisTarget parameter (see buildMeshletLitChunks).
     * @returns {MeshInstance} The instance.
     * @private
     */
    _swInstance(material, target) {
        if (!this._swMesh) {
            const indexBuffer = new IndexBuffer(this.device, INDEXFORMAT_UINT32, 3, BUFFER_STATIC, new Uint32Array([0, 1, 2]));
            const mesh = new Mesh(this.device);
            mesh.indexBuffer[0] = indexBuffer;
            mesh.primitive[0] = { type: PRIMITIVE_TRIANGLES, base: 0, count: 3, indexed: true };
            this._swMesh = mesh;
        }
        const mi = new MeshInstance(this._swMesh, material);
        mi.node = this._node;
        mi.cull = false;
        mi.setParameter('records', this.recordsBuffer);
        mi.setParameter('meshletVisTarget', target);
        (this.swResolveInstances ??= []).push(mi);
        return mi;
    }

    /**
     * Creates the resolve mesh instances of the software pixels on first use, and returns the
     * ones of the world's colour mode (see {@link swResolveLast}). The debug colour modes shade
     * and export in one pass, first in each phase's draw pass. The lit ones export the depth
     * first, and shade after the phase's hardware clusters what those left of it (see
     * {@link setSwShade}); the picker's resolve is created with them.
     *
     * @returns {MeshInstance[]} Per phase, the instance drawn ahead of the hardware clusters.
     */
    ensureSwResolve() {
        const world = this.world;
        if (!this.swLit) {
            this._swDebug ??= world.swResolveMaterials.map((material, i) => this._swInstance(material, new Float32Array([1, 1, i + 1, 0])));
            this._swPick ??= this._swInstance(world.litResolveMaterials.pick, this._swPickTarget);
            return this._swDebug;
        }
        if (!this._swExport) {
            this._swExport = world.swExportMaterials.map((material, i) => this._swInstance(material, new Float32Array([1, 1, i + 1, 0])));
            this._swShade = [1, 2].map(phase => this._swInstance(world.litResolveMaterials.depth, new Float32Array([1, 1, phase, 0])));
            this._swPick ??= this._swInstance(world.litResolveMaterials.pick, this._swPickTarget);
            this._swStencil = null;
        }
        return this._swExport;
    }

    /**
     * Per phase, the resolve instances drawn after the hardware clusters (the lit shades), or
     * null in the debug colour modes. Valid after {@link ensureSwResolve}.
     *
     * @type {MeshInstance[]|null}
     */
    get swResolveLast() {
        return this.swLit ? this._swShade : null;
    }

    /**
     * Points the resolves of a phase (the debug resolve, or the lit depth export and shade) at
     * the indirect draw the phase's software raster args write: one full-screen triangle when the
     * phase has software clusters, none otherwise (see MeshletCuller#encodeSwRaster).
     *
     * @param {number} phase - 1 or 2.
     * @param {number} slot - The indirect draw slot.
     */
    setSwResolveDraw(phase, slot) {
        const i = phase - 1;
        if (this.swLit) {
            this._swExport?.[i].setIndirect(null, slot);
            this._swShade?.[i].setIndirect(null, slot);
        } else {
            this._swDebug?.[i].setIndirect(null, slot);
        }
    }

    /**
     * Selects how the lit resolves find the software pixels the hardware clusters did not cover.
     * By the depth: the shade re-exports the depth and tests it EQUAL, and no draw touches the
     * stencil. By the stencil (the target needs a stencil buffer): the export writes the phase
     * where its depth lands and zero where it fails, the bucket instances zero what they cover,
     * and the shade (early stencil) tests the phase and zeroes it - which leaves the stencil
     * zero on every meshlet pixel.
     *
     * @param {boolean} stencil - Gate by the stencil.
     */
    setSwShade(stencil) {
        const materials = this.world.litResolveMaterials;
        const material = stencil ? materials.stencil : materials.depth;
        for (const mi of this._swShade ?? []) {
            if (mi.material !== material) mi.material = material;
        }
        if (stencil !== this._swStencil) {
            this._swStencil = stencil;
            this._swExport?.forEach((mi, i) => {
                mi.stencilFront = mi.stencilBack = stencil ? new StencilParameters({ ref: i + 1, zpass: STENCILOP_REPLACE, zfail: STENCILOP_ZERO }) : null;
            });
            this._swShade?.forEach((mi, i) => {
                mi.stencilFront = mi.stencilBack = stencil ? new StencilParameters({ func: FUNC_EQUAL, ref: i + 1, zpass: STENCILOP_ZERO, zfail: STENCILOP_ZERO }) : null;
            });
        }
        this.setBucketStencil(stencil ? (this._stencilZero ??= new StencilParameters({ zpass: STENCILOP_ZERO })) : null);
    }

    /**
     * Sets the stencil state of the bucket mesh instances (null: none, as the hardware path).
     *
     * @param {StencilParameters|null} params - The stencil state.
     */
    setBucketStencil(params) {
        if (this._bucketStencil === params) return;
        this._bucketStencil = params;
        for (const mi of this.meshInstances) {
            mi.stencilFront = mi.stencilBack = params;
        }
    }

    /**
     * Frees the software raster resources (the culler's hybrid computes and work list, and the
     * resolves) when the view returns to hardware rasterization; they are recreated on next use.
     */
    releaseSw() {
        this.culler?.releaseSw();
        this._destroySwResolves();
        this.setBucketStencil(null);
    }

    /** @private */
    _destroySwResolves() {
        // the last instance destroyed releases the shared mesh
        this.swResolveInstances?.forEach(mi => mi.destroy());
        this.swResolveInstances = null;
        this._swMesh = null;
        this._swDebug = this._swExport = this._swShade = null;
        this._swPick = null;
    }

    destroy() {
        this.culler?.destroy();
        this.culler = null;
        this.hzb = null;
        this.readbackPool?.destroy();
        this.countersBuffer?.destroy();
        this.cutQueueBuffer?.destroy();
        this.cutQueueBuffer = null;
        if (this._ownsRootList) {
            this.rootListBuffer?.destroy();
        }
        this.rootListBuffer = null;
        this.recordsBuffer?.destroy();
        this.selectedMeshletsBuffer?.destroy();
        if (this._ownsClaimBits) {
            this.claimBitsBuffer?.destroy();
        }
        this.claimBitsBuffer = null;
        if (this._ownsVisBits) {
            this.visBitsBuffer?.destroy();
        }
        this.sphereBitsBuffer?.destroy();
        this.sphereBitsBuffer = null;
        this.visBitsBuffer = null;
        // the shared mesh owns the index buffer - the last mesh instance destroy releases both
        this.meshInstances.forEach(mi => mi.destroy());
        this.meshInstances = [];
        this._destroySwResolves();
        this.indexBuffer = null;
        this._mesh = null;
    }

    /**
     * Applies the world's current bucket materials (lit or debug colour mode) to this view's
     * mesh instances. Cheap identity check - called every frame.
     */
    syncMaterials() {
        const materials = this.world.bucketMaterials;
        if (materials === this._appliedMaterials) return;
        this._appliedMaterials = materials;
        this.meshInstances.forEach((mi, k) => {
            mi.material = materials[k % MESHLET_BUCKET_COUNT];
        });
    }

    /**
     * Scales the per-bucket capacities down proportionally when their total exceeds what the
     * device (or the world's own {@link MeshletWorld#maxIndices}) allows. Growth is driven by
     * observed demand and ceilinged at the worst case, but on a scattered scene the worst case
     * is billions of indices - so without this the allocation eventually throws in the middle
     * of a frame's encoding, and every pass after it fails validation.
     *
     * @param {number[]} capacity - Per-bucket capacities, modified in place.
     * @returns {boolean} True when a clamp was applied.
     * @private
     */
    _clampToCeiling(capacity) {
        const ceiling = this._ceiling();
        if (sumBuckets(capacity) <= ceiling) return false;
        this._split(capacity, ceiling, this.lastDemand?.indices ?? capacity);
        return true;
    }

    /**
     * @returns {boolean} True while the index buffer can still grow before it reaches its ceiling.
     * @ignore
     */
    canGrowIndices() {
        return this.indexTotal() < this._ceiling() * this.growAt;
    }

    /** @returns {number} This view's index ceiling. @private */
    _ceiling() {
        return this.indexShare > 0 ? this.indexShare : this.world.indexCeiling;
    }

    /**
     * Splits `total` indices across the buckets in proportion to `weights`, each bucket weighted
     * at least RESLICE_FLOOR of the sum so one that is briefly empty can still admit.
     *
     * @param {number[]} capacity - Receives the split, modified in place.
     * @param {number} total - Indices to split.
     * @param {number[]} weights - Per-bucket weights (demand).
     * @private
     */
    _split(capacity, total, weights) {
        const sum = sumBuckets(weights);
        const floor = sum > 0 ? sum * RESLICE_FLOOR : 1;
        let weighted = 0;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) weighted += Math.max(weights[b], floor);
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            capacity[b] = Math.floor(Math.min(total * Math.max(weights[b], floor) / weighted, this.world.indexWorst[b]));
        }
    }

    /**
     * Re-divides a view's index capacity between the buckets by their demand, when the buffer
     * is at its ceiling and cannot grow. The GPU admission charges each bucket separately, so a
     * split fixed at allocation time (say an opaque-heavy start, then a masked-foliage district)
     * would reject roots in one bucket while another holds unused room. The total, and so the
     * buffer, is unchanged: only the bucket ranges move.
     *
     * @param {number[]} demand - Per-bucket demand (unclamped).
     * @returns {boolean} True when the ranges changed.
     * @private
     */
    _resliceBuckets(demand) {
        const total = this.indexTotal();
        if (total < this._ceiling() * this.growAt) return false;
        const next = this._reslice;
        this._split(next, total, demand);
        let moved = 0;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) moved += Math.abs(next[b] - this.indexCapacity[b]);
        // hysteresis: small demand swings leave the ranges alone
        if (moved < total * RESLICE_HYSTERESIS) return false;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) this.indexCapacity[b] = next[b];
        return true;
    }

    /**
     * Allocates this view's index buffer at the current capacity ({@link hwIndexCapacity}),
     * replacing (and destroying) the previous one, unless that already holds as many indices. No
     * initial data: every index is written by the index-write pass before any
     * draw reads it (finalizeArgs bounds each draw to the committed end), so uploading a zeroed
     * copy of a buffer this size is pure cost - gpuOnly also skips IndexBuffer's CPU shadow copy.
     * The capacity is clamped to the device's limits (see {@link _clampToCeiling}), so the
     * allocation itself cannot fail validation.
     *
     * @private
     */
    _allocIndexBuffer() {
        const old = this.indexBuffer;
        const total = Math.max(sumBuckets(this.hwIndexCapacity), MIN_INDICES);
        // while the buffer follows the hardware subset, the cut's capacity changes without it
        if (old && old.numIndices === total) return;
        this.indexAllocations++;
        this.indexBuffer = new IndexBuffer(this.device, INDEXFORMAT_UINT32, total, BUFFER_STATIC,
            undefined, { storage: true, gpuOnly: true });
        if (this._mesh) this._mesh.indexBuffer[0] = this.indexBuffer;
        // previous frames' submissions hold their own reference; this frame onwards encodes
        // against the new buffer only
        old?.destroy();
    }

    /**
     * This view's index demand as a fraction of its budget. Rejected refinements contribute
     * to demand while the complete coarse replacement remains visible. The budget manager
     * adjusts the error threshold to reduce repeated capacity-limited refinement attempts.
     *
     * @returns {number} Demand / ceiling, or 0 when unbudgeted.
     */
    indexPressure() {
        const d = this.lastDemand;
        if (!d) return 0;
        const ceiling = this._ceiling();
        if (!(ceiling > 0) || !Number.isFinite(ceiling)) return 0;
        const demand = sumBuckets(d.indices);
        // Coarsening cannot go below the roots, so measure only the refinement above them
        // against the room above them. Counting the roots too would pin the controller at its
        // maximum on scenes whose root floor alone passes indexStarvedAt of the share (a wide view
        // of very many placements), coarsening everything without shrinking the demand at all.
        const r = this.lastRoots;
        const roots = sumBuckets(r.admitted) + sumBuckets(r.rejected);
        const pressure = Math.max(demand - roots, 0) / Math.max(ceiling - roots, 1);
        // When roots themselves are rejected, coarsening cannot help (the roots are the coarsest
        // level) - hold between the controller's ease and starve thresholds instead of winding
        // it to its maximum and blurring everything that did get admitted.
        return r.rejectedInstances > 0 ? Math.min(pressure, ROOT_REJECTED_PRESSURE) : pressure;
    }

    /** @returns {number} This view's total unclamped index demand, or 0 before the first readback. */
    indexDemand() {
        return this.lastDemand ? sumBuckets(this.lastDemand.indices) : 0;
    }

    /** @returns {number} Total index capacity across the buckets. */
    indexTotal() {
        return sumBuckets(this.indexCapacity);
    }

    /**
     * Reallocates this view's draw index buffer to the observed demand (see the world's
     * initialIndices/maxIndices). Contents are GPU-written every frame, so nothing copies.
     *
     * @param {number[]} wanted - Peak index demand per bucket (unclamped).
     * @returns {boolean} True when the buffer was replaced.
     */
    growIndexBuffer(wanted) {
        const world = this.world;
        const next = [];
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            next.push(Math.max(this.indexCapacity[b], wanted[b]));
        }
        if (world.maxIndices > 0) {
            const total = sumBuckets(next);
            if (total > world.maxIndices) {
                const s = world.maxIndices / total;
                for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) next[b] = Math.floor(next[b] * s);
            }
        }
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            next[b] = Math.min(next[b], world.indexWorst[b]);
        }
        this._clampToCeiling(next);
        // Only a larger total needs a new buffer. At the ceiling the clamp re-splits the same
        // total, so a bucket can look grown while the buffer would not be: reallocating then
        // would replace a buffer the size of the whole budget every time demand is read back.
        // Moving capacity between the buckets at a fixed total is _resliceBuckets' job, and
        // needs no new buffer.
        if (sumBuckets(next) <= this.indexTotal()) {
            return false;
        }
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            this.indexCapacity[b] = Math.max(next[b], this.indexCapacity[b]);
        }
        // the ceiling applies to the total, and taking the per-bucket max above can push it
        // back over
        this._clampToCeiling(this.indexCapacity);
        this._allocIndexBuffer();
        return true;
    }

    /**
     * Releases index capacity a view has stopped using. Without this the buffer only ever
     * ratchets to the session's high-water mark: a camera that once looked at the dense part of
     * a scene, or a rebuild that carried a grown capacity forward, would hold that allocation
     * for good.
     *
     * @param {number[]} demand - Per-bucket demand this frame (unclamped).
     * @param {number[]} target - Per-bucket demand * growTo, the size a fresh grow would pick.
     * @returns {boolean} True when the buffer was replaced.
     */
    shrinkIndexBuffer(demand, target) {
        const world = this.world;
        const total = this.indexTotal();
        const wanted = sumBuckets(demand);
        if (total <= 0 || wanted > total * this.shrinkAt) {
            this._lowFrames = 0;
            return false;
        }
        if (++this._lowFrames < this.shrinkFrames) return false;
        this._lowFrames = 0;

        // never drop below what the world hands a fresh view - that is the size chosen to avoid
        // clamped frames on the way back up
        const next = [];
        let changed = false;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            next.push(Math.min(Math.max(target[b], world.indexCapacity[b]), this.indexCapacity[b]));
            if (next[b] < this.indexCapacity[b]) changed = true;
        }
        if (!changed) return false;

        this.indexCapacity = next;
        this._allocIndexBuffer();
        return true;
    }

    /**
     * Reads back this view's cut-capacity demand (end-of-frame copy) and schedules growth when
     * selection wanted more than the current allocation, independently of visibility culling.
     */
    monitorIndexDemand() {
        if (this._countersReadBusy) return;
        this._countersReadBusy = true;
        // the copy is encoded ahead of this frame's cull, so it reads the last frame's counters -
        // which hold a hardware subset demand only if that frame ran the hybrid cull
        const hwValid = this.swRaster;
        this.readbackPool.read(this.countersBuffer, 0, MESHLET_COUNTER_U32S * BYTES_PER_WORD, this._countersData).then((data) => {
            this._countersReadBusy = false;
            if (!this.culler) return; // destroyed while in flight
            // Only record the demand here. This callback resolves at an arbitrary point in
            // the frame, and swapping a buffer mid-frame is a correctness bug: the cull chain
            // may already be encoded against the old buffer while the draw reads the new,
            // never-written one - which rasterises garbage indices as stretched degenerate
            // triangles. {@link applyPendingGrowth} does the swap before anything is encoded.
            // Rejected roots count as demand on the GPU, so an initially small buffer grows to
            // the full visible root set within its budget.
            const demand = this._demand;
            for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
                const indices = data[MESHLET_COUNTER.DEMAND_BASE + b];
                demand.indices[b] = this.singlePhase ? Math.max(indices, data[CUT_BUDGET.OVERFLOW_BASE + b]) : indices;
            }
            demand.records = data[MESHLET_COUNTER.RECORD_DEMAND];
            for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) demand.hwIndices[b] = data[MESHLET_COUNTER.HW_DEMAND_BASE + b];
            demand.hwValid = hwValid;
            demand.demoted = data[MESHLET_COUNTER.SW_DEMOTED];
            demand.dropped = data[MESHLET_COUNTER.DROPPED];
            // what root admission could not reserve is demand too, or a queue too small for the
            // roots would never grow
            demand.cutQueue = data[MESHLET_COUNTER.CUT_QUEUE_END] + data[MESHLET_COUNTER.CUT_QUEUE_REJECTED];
            this._pendingDemand = demand;
            this.lastDemand = demand;
            const roots = this.lastRoots;
            for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
                roots.admitted[b] = data[MESHLET_COUNTER.ROOT_ADMITTED_BASE + b];
                roots.rejected[b] = data[MESHLET_COUNTER.ROOT_REJECTED_BASE + b];
            }
            roots.candidates = data[MESHLET_COUNTER.ROOT_CANDIDATES];
            roots.rejectedInstances = data[MESHLET_COUNTER.ROOT_REJECTED_INSTANCES];
            roots.unready = data[MESHLET_COUNTER.ROOT_UNREADY_INSTANCES];
            roots.subpixel = data[MESHLET_COUNTER.ROOT_SUBPIXEL];
            roots.occluded = data[MESHLET_COUNTER.ROOT_OCCLUDED];
            roots.waiting = data[MESHLET_COUNTER.CUT_WAITING];
            this.renderedMeshlets = data[MESHLET_COUNTER.RENDERED];
        }).catch(() => {
            this._countersReadBusy = false;
        });
    }

    /**
     * Enters or leaves sizing the index buffer to the hardware subset. Entering keeps the
     * current buffer and ranges until a hybrid frame's demand is read back (see
     * {@link _sizeHwIndices}); leaving reallocates for the whole cut's ranges at once.
     *
     * @param {boolean} enabled - Size to the hardware subset.
     * @private
     */
    _setHwIndexSizing(enabled) {
        if (enabled) {
            const hw = this._hwCapacity;
            for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) hw[b] = this.indexCapacity[b];
            this._hwSized = false;
            this._hwLowFrames.fill(0);
        }
        this.hwIndexSizing = enabled;
        this._allocIndexBuffer();
        this.culler.bindIndexState(this);
    }

    /**
     * Sizes the index buffer's bucket ranges to the hardware subset's demand while
     * {@link hwIndexSizing}: grown at {@link growAt} occupancy to demand * {@link growTo} (by at
     * least INDEX_GROW_STEP), and never past the cut's own ranges. The first hybrid readback
     * sizes them outright. The ranges follow their own demand rather than the cut's ranges, which
     * re-split between the buckets as the cut's demand moves: following those would reallocate
     * the buffer on every re-split. An opaque cluster whose range does not fit is rasterized in
     * software when it can be (see meshletCullWGSL), so a short fall between readbacks costs no
     * holes; a masked one is dropped, as in a hardware-only frame.
     *
     * Each bucket shrinks on its own, after {@link shrinkFrames} readbacks in a row under
     * {@link shrinkAt} with a smaller target: a bucket at steady demand sits at about
     * growAt / growTo occupancy and must not hold up the others, or the buffer would keep the
     * high-water mark of any bucket that once grew. When one bucket shrinks, every other bucket
     * under shrinkAt shrinks with it, so staggered buckets share one reallocation.
     *
     * @param {MeshletViewDemand} d - The demand read back.
     * @returns {boolean} True when the ranges changed.
     * @private
     */
    _sizeHwIndices(d) {
        if (!d.hwValid) return false; // a hardware-only frame read back: nothing to size by yet
        const hw = this._hwCapacity;
        const cut = this.indexCapacity;
        const target = this._hwTarget;
        const lowFrames = this._hwLowFrames;
        let grow = false;
        let shrink = false;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            const demand = d.hwIndices[b];
            target[b] = Math.max(Math.ceil(demand * this.growTo), HW_INDEX_FLOOR);
            if (demand > hw[b] * this.growAt) grow = true;
            // only a bucket a shrink would change counts, so one at its floor never triggers it
            if (demand <= hw[b] * this.shrinkAt && target[b] < hw[b]) {
                if (++lowFrames[b] >= this.shrinkFrames) shrink = true;
            } else {
                lowFrames[b] = 0;
            }
        }
        const first = !this._hwSized;
        this._hwSized = true;
        // grow by a step, so a demand that keeps climbing does not reallocate every readback
        const scale = grow ? Math.max(1, sumBuckets(hw) * INDEX_GROW_STEP / sumBuckets(target)) : 1;

        let changed = false;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            let next = hw[b];
            if (first) {
                next = target[b];
            } else if (shrink && lowFrames[b] > 0) {
                next = target[b];
            } else if (grow) {
                next = Math.max(hw[b], Math.ceil(target[b] * scale));
            }
            if (first || next !== hw[b]) lowFrames[b] = 0;
            // the cut's capacity bounds the subset: what it holds is all that can be drawn
            next = Math.min(next, cut[b]);
            if (next !== hw[b]) {
                hw[b] = next;
                changed = true;
            }
        }
        if (changed) this._allocIndexBuffer();
        return changed;
    }

    /**
     * Applies any growth the demand readback asked for. Must be called at the top of the
     * frame, before this view's culling is encoded, so the whole frame sees one set of
     * buffers.
     *
     * @param {boolean} [hwIndexSizing] - Whether this frame's cull is the hybrid one, which
     * sends small clusters to the software rasterizer: the index buffer then holds only the
     * hardware subset of the cut (see {@link hwIndexSizing}). A hardware-only frame needs the
     * whole cut's ranges, so leaving the hybrid raster restores them before anything is encoded.
     */
    applyPendingGrowth(hwIndexSizing = false) {
        if (this.culler && hwIndexSizing !== this.hwIndexSizing) this._setHwIndexSizing(hwIndexSizing);
        const d = this._pendingDemand;
        if (!d || !this.culler) return;
        this._pendingDemand = null;

        // grow at `growAt` occupancy, before demand overflows (see growAt)
        let wantsGrowth = false;
        const target = this._growTarget;
        for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) {
            if (d.indices[b] > this.indexCapacity[b] * this.growAt) wantsGrowth = true;
            target[b] = Math.ceil(d.indices[b] * this.growTo);
        }
        if (wantsGrowth) {
            this._lowFrames = 0;
            const needed = sumBuckets(target);
            const total = this.indexTotal();
            if (needed <= total) {
                // The buffer already holds every bucket's target: only the ranges move. A bucket
                // filling up (foliage streaming in) while another has room would otherwise
                // replace the whole buffer for a few thousand indices, readback after readback.
                this._split(this.indexCapacity, total, target);
                this.culler.bindIndexState(this);
            } else {
                // grow by a step, so demand that keeps climbing does not reallocate every time it
                // is read back
                const scale = Math.max(1, total * INDEX_GROW_STEP / needed);
                for (let b = 0; b < MESHLET_BUCKET_COUNT; b++) target[b] = Math.ceil(target[b] * scale);
                if (this.growIndexBuffer(target)) {
                    this.culler.bindIndexState(this);
                }
            }
        } else if (this.shrinkIndexBuffer(d.indices, target)) {
            this.culler.bindIndexState(this);
        }
        // at the ceiling: move capacity to the buckets that want it
        if (this._resliceBuckets(d.indices)) {
            this.culler.bindIndexState(this);
        }
        // the hardware subset follows its own demand, within the cut's capacity
        if (this.hwIndexSizing && this._sizeHwIndices(d)) {
            this.culler.bindIndexState(this);
        }
        // records overflow the same way
        if (d.records > this.recordCapacity * this.growAt && this.growRecordsBuffer(d.records)) {
            this.culler.bindRecordState(this);
        }
        // an overflowing cut queue drops tasks, leaving their groups coarse
        if (d.cutQueue > this.cutQueueCapacity * this.growAt && this.growCutQueue(d.cutQueue)) {
            this.culler.bindQueueState(this);
        }
    }
}

export { MeshletView, sumBuckets };
