import { Debug } from '../../core/debug.js';
import { Mat4 } from '../../core/math/mat4.js';
import { Vec3 } from '../../core/math/vec3.js';
import { BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC } from '../../platform/graphics/constants.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import {
    CULL_FLAG_NO_TEXEL_RATE, CULL_FLAG_SHADOW_VIEW, CUT_BUDGET, MESHLET_COUNTER as C, MESHLET_COUNTER_U32S,
    SHADOW_PROBE_COUNTER as P, SHADOW_RASTER as R
} from './constants.js';
import { MeshletCullShaders } from './meshlet-cull-shaders.js';
import { MeshletCuller } from './meshlet-culler.js';
import { SHADOW_INTERIOR, SHADOW_LEVELS, SHADOW_PITCH, SHADOW_PLANE } from './meshlet-shadow-cache.js';
import { MeshletShadowRaster } from './meshlet-shadow-raster.js';
import { shadowMaskWGSL } from './shaders/meshlet-shadow-raster-wgsl.js';
import { MeshletVirtualShadow } from './meshlet-virtual-shadow.js';
import { MeshletView } from './meshlet-view.js';
import { MAX_SHADOW_REFRESHES, meshletShadowBoundsWGSL, meshletShadowProbeWGSL } from './shaders/meshlet-shadow-probe-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { WebgpuReadbackPool } from '../../platform/graphics/webgpu/webgpu-readback-pool.js'
 * @import { GraphNode } from '../graph-node.js'
 * @import { MeshletShadowCache } from './meshlet-shadow-cache.js'
 * @import { MeshletDirector } from './meshlet-director.js'
 */

const freeRead = read => !read.busy;
const STRIDE = MESHLET_COUNTER_U32S * 4;
const BORDER = 2;

// Freeze the page addresses before the next receiver sample rolls the clip windows.
class ShadowBatch {
    tiles = new Float32Array(MAX_SHADOW_REFRESHES * 4);

    pages = new Float32Array(MAX_SHADOW_REFRESHES * 4);

    tickets = new Uint32Array(MAX_SHADOW_REFRESHES * 2);

    count = 0;

    scale = 0;

    cameraLodScale = 1;

    origin = new Vec3();

    set(cache, origin, level = -1, publish = false) {
        this.origin.copy(origin);
        this.count = 0;
        this.scale = 0;
        this.cameraLodScale = Infinity;
        for (let j = 0; j < cache.updates; j++) {
            const id = cache.candidates[j];
            const tileLevel = Math.floor(id / SHADOW_PLANE);
            if (level >= 0 && tileLevel !== level) continue;
            const i = this.count++;
            const pitch = SHADOW_PITCH * (1 << tileLevel);
            const width = pitch * SHADOW_INTERIOR;
            this.tiles[i * 4] = (cache.x[id] + 0.5) * width;
            this.tiles[i * 4 + 1] = (cache.y[id] + 0.5) * width;
            this.tiles[i * 4 + 2] = width * 0.5 + BORDER * pitch;
            let scale = 1 / pitch;
            if (publish) {
                this.pages[i * 4] = cache.x[id];
                this.pages[i * 4 + 1] = cache.y[id];
                this.pages[i * 4 + 2] = id;
                this.pages[i * 4 + 3] = cache.slots[id];
                this.tickets[i * 2] = id;
                this.tickets[i * 2 + 1] = cache.tickets[id];
                // Keep the page footprint fixed. Retry at progressively coarser caster
                // LOD if even a single dense tile cannot fit the geometry arena.
                const backoff = 1 << Math.max(0, cache.retries[id] - 1);
                scale /= backoff;
                // The camera floor also needs to relax for over-budget pages.
                // Protect fresh pages sharing this cut with a retry.
                this.cameraLodScale = Math.min(this.cameraLodScale, backoff);
            }
            this.tiles[i * 4 + 3] = scale;
            this.scale = Math.max(this.scale, scale);
        }
    }
}

/**
 * Replays receiver refreshes against current resident geometry. Split mode traverses each
 * dirty level independently. Counters from every world and level are copied
 * into one readback, without modifying the camera or cascade views.
 *
 * @ignore
 */
class MeshletShadowProbe {
    // Each compute owns its uniforms until submission. Serial cuts reuse one view's
    // large scratch buffers but need distinct compute instances within the frame.
    cullers = new Map();

    head = 0;

    pending = 0;

    views = new Map();

    planes = new Float32Array(24);

    right = new Float32Array(3);

    up = new Float32Array(3);

    direction = new Vec3();

    totals = {
        samples: 0,
        active: 0,
        cuts: 0,
        combinedTriangles: 0,
        combinedPerLevel: 0,
        combinedEmitted: 0,
        combinedTasks: 0,
        combinedLimited: 0,
        sphereTriangles: 0,
        spherePerLevel: 0,
        sphereEmitted: 0,
        rasterPages: 0,
        rasterCopies: 0,
        rasterTriangles: 0,
        rasterOverflow: 0,
        rasterIndices: 0,
        depthSamples: 0,
        straySamples: 0,
        dropped: 0,
        tiles: 0,
        cells: 0,
        roots: 0,
        tasks: 0,
        selected: 0,
        meshlets: 0,
        copies: 0,
        triangles: 0,
        perLevel: 0,
        emitted: 0,
        waiting: 0,
        unready: 0,
        limited: 0
    };

    /** @type {StorageBuffer|null} */
    results = null;

    reads = Array.from({ length: 4 }, () => ({
        busy: false, data: new Uint32Array(0), capacities: new Uint32Array(0), tickets: new Uint32Array(MAX_SHADOW_REFRESHES * 2)
    }));

    /** @type {((triangles: number) => void)|null} - Optional benchmark sample collector. */
    onSample = null;

    destroyed = false;

    /**
     * @param {GraphicsDevice} device - WebGPU device.
     * @param {GraphNode} sun - Fixed directional light node.
     * @param {WebgpuReadbackPool} pool - Borrowed receiver readback pool.
     * @param {true|'levels'|'compare'|'bounds'|'levelBounds'|'raster'|'rasterSphere'|'virtual'} mode - Traversal and overlap
     * comparison requested by MeshletShadowDemand.
     * @param {MeshletShadowCache} [cache] - Physical slot allocator for virtual lighting.
     */
    constructor(device, sun, pool, mode, cache) {
        const bounds = mode === 'bounds' || mode === 'levelBounds' || mode === 'raster';
        this.raster = mode === 'raster' || mode === 'rasterSphere' || mode === 'virtual' ? new MeshletShadowRaster(device) : null;
        this.virtual = mode === 'virtual' ? new MeshletVirtualShadow(device, this.raster, cache) : null;
        this.compare = mode === 'compare';
        this.split = this.compare || mode === 'levels' || mode === 'levelBounds';
        const maxCuts = this.split ? SHADOW_LEVELS + Number(this.compare) : 1;
        this.batches = Array.from({ length: 8 }, () => ({
            count: 0, cuts: 0, groups: Array.from({ length: maxCuts }, () => new ShadowBatch())
        }));
        this.device = device;
        this.sun = sun;
        this.pool = pool;
        this.shaders = new MeshletCullShaders(device, meshletShadowProbeWGSL, bounds ? meshletShadowBoundsWGSL : '', this.raster ? shadowMaskWGSL : '');
    }

    destroy() {
        this.destroyed = true;
        for (const view of this.views.values()) this._destroyView(view);
        this.views.clear();
        this.virtual?.destroy();
        this.raster?.destroy();
        this.shaders.destroy();
        this.results?.destroy();
    }

    _destroyView(view) {
        this.raster?.release(view);
        const cullers = this.cullers.get(view);
        for (let i = 1; i < cullers.length; i++) cullers[i].destroy();
        this.cullers.delete(view);
        view.destroy();
    }

    /**
     * @param {MeshletShadowCache} cache - Completed receiver sample.
     * @param {Vec3} origin - Eye position at marking time.
     */
    enqueue(cache, origin) {
        if (this.pending === this.batches.length || cache.updates > MAX_SHADOW_REFRESHES) {
            if (this.virtual) {
                for (let i = 0; i < cache.updates; i++) {
                    const id = cache.candidates[i];
                    cache.reject(id, cache.tickets[id]);
                }
            }
            this.totals.dropped++;
            return;
        }
        const batch = this.batches[(this.head + this.pending) % this.batches.length];
        batch.count = cache.updates;
        batch.cuts = 0;
        if (batch.count && this.split) {
            for (let level = 0; level < SHADOW_LEVELS; level++) {
                const group = batch.groups[batch.cuts];
                group.set(cache, origin, level);
                if (group.count) batch.cuts++;
            }
        }
        if (batch.count && (!this.split || this.compare)) {
            batch.groups[batch.cuts++].set(cache, origin, -1, !!this.virtual);
        }
        this.pending++;
    }

    /**
     * @param {MeshletDirector[]} directors - Worlds after this frame's residency updates.
     */
    dispatch(directors) {
        for (const [director, view] of this.views) {
            if (director.world !== view.world || !directors.includes(director)) {
                this._destroyView(view);
                this.views.delete(director);
            }
        }
        this.virtual?.update(this, directors);
        if (!this.pending) return;
        const batch = this.batches[this.head];
        this.head = (this.head + 1) % this.batches.length;
        this.pending--;
        if (!batch.count) {
            this.totals.samples++;
            this.onSample?.(0);
            return;
        }

        const read = this.reads.find(freeRead);
        if (!read || !directors.length) {
            this.virtual?.cache.retry(batch.groups[0].tickets, batch.count);
            this.totals.dropped++;
            return;
        }
        const cuts = batch.cuts;
        const rows = directors.length * cuts;
        const size = rows * STRIDE + (this.raster ? R.HEADER_WORDS * 4 : 0);
        if (!this.results || this.results.byteSize < size) {
            this.results?.destroy();
            this.results = new StorageBuffer(this.device, size, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
        }
        if (read.capacities.length < rows) read.capacities = new Uint32Array(rows);
        this.sun.right.toArray(this.right);
        this.sun.forward.toArray(this.up);
        this.direction.copy(this.sun.up).mulScalar(-1);
        this.raster?.begin();
        let worlds = 0;
        for (const director of directors) {
            const world = director.world;
            if (!world.finalized || !world.instanceCount) continue;
            let view = this.views.get(director);
            if (!view) {
                view = new MeshletView(this.device, world, null, { singlePhase: true, cullShaders: this.shaders });
                this.views.set(director, view);
                this.cullers.set(view, [view.culler]);
            }
            const cullers = this.cullers.get(view);
            this.raster?.prepare(view);
            view.visBitsBuffer.clear();
            view.sphereBitsBuffer?.clear();
            for (let i = 0; i < cuts; i++) {
                const reference = this.compare && i === cuts - 1;
                if (reference) view.visBitsBuffer.clear();
                const culler = cullers[i] ??= new MeshletCuller(this.device, world, view, this.shaders);
                this._run(culler, batch.groups[i], director, reference);
                const row = worlds * cuts + i;
                read.capacities[row] = view.cutQueueCapacity;
                this.results.copy(view.countersBuffer, 0, row * STRIDE, STRIDE);
            }
            worlds++;
        }
        if (!worlds) {
            this.virtual?.cache.retry(batch.groups[0].tickets, batch.count);
            this.totals.dropped++;
            return;
        }
        const count = batch.count;
        this.raster?.drawBatch(this, batch.groups[0], this.results);
        if (this.virtual) {
            read.tickets.set(batch.groups[0].tickets);
            this.virtual.publish(this.device, batch.groups[0]);
        }
        const words = worlds * cuts * MESHLET_COUNTER_U32S + (this.raster ? R.HEADER_WORDS : 0);
        if (read.data.length < words) read.data = new Uint32Array(words);
        read.busy = true;
        this.pool.read(this.results, 0, words * 4, read.data).then(() => {
            read.busy = false;
            if (!this.destroyed) {
                this.virtual?.cache.retry(read.tickets, count, read.data, worlds * cuts * MESHLET_COUNTER_U32S + R.ADMITTED_MASK);
                this.record(read.data, read.capacities, worlds, count, cuts);
            }
        }, (error) => {
            read.busy = false;
            if (!this.destroyed) this.virtual?.cache.retry(read.tickets, count);
            this.totals.dropped++;
            if (!this.destroyed) Debug.warnOnce('Shadow caster readback failed', error);
        });
    }

    _run(culler, batch, director, reference) {
        this._bind(culler.cellCull, batch);
        this._bind(culler.rootClassify, batch);
        for (const stage of culler.queueStages) this._bind(stage.compute, batch);
        this._bind(culler.meshletCull, batch);
        if (this.shaders.sphereReference) this._bind(culler.meshletCullPhase2, batch);
        culler.cullFlags = CULL_FLAG_SHADOW_VIEW | CULL_FLAG_NO_TEXEL_RATE;
        culler.hysteresis = false;
        culler.viewDir = this.direction;
        culler.orthoScale = batch.scale;
        culler.dagPixelThreshold = director.dagPixelThreshold * director.shadowThresholdScale;
        culler.bucketThresholdScales = director.bucketThresholdScales;
        culler.bucketRootMinScales = director.bucketRootMinScales;
        culler.rootMinPixels = director.shadowRootMinPixels * director.pixelScale;
        culler.pressureScale = director.budget.pressureScale;
        // The shadow threshold alone allows solid casters to deviate by dozens of
        // texels. Match the receiver cut using the eye that requested these pages.
        if (this.virtual) {
            culler.priorityOrigin = batch.origin;
            culler.priorityProjScale = director.priorityProjScale;
            culler.cameraLodThreshold = director.dagPixelThreshold * director.pixelScale * culler.pressureScale * batch.cameraLodScale;
        }
        culler.probeReference = reference;
        culler.beginFrame(this.planes, batch.origin, director.priorityProjScale, Mat4.IDENTITY.data, null);
    }

    _bind(compute, batch) {
        compute.setParameter('shadowTiles[0]', batch.tiles);
        compute.setParameter('shadowRight', this.right);
        compute.setParameter('shadowUp', this.up);
        compute.setParameter('shadowCount', batch.count);
    }

    record(data, capacities, worlds, tiles, cuts = 1) {
        const t = this.totals;
        t.samples++;
        t.active++;
        t.tiles += tiles;
        const before = t.emitted;
        t.cuts += cuts - Number(this.compare);
        let limited = false;
        let combinedLimited = false;
        for (let i = 0; i < worlds * cuts; i++) {
            const b = i * MESHLET_COUNTER_U32S;
            const tasks = Math.min(data[b + C.CUT_QUEUE_END], capacities[i]);
            const clipped = (this.raster && data[b + C.RECORD_DEMAND]) ||
                data[b + C.CUT_QUEUE_END] > capacities[i] || data[b + C.ROOT_REJECTED_INSTANCES] ||
                data[b + C.CUT_QUEUE_REJECTED] || data[b + CUT_BUDGET.REJECTED_RECORDS];
            if (this.compare && i % cuts === cuts - 1) {
                t.combinedTriangles += data[b + P.TRIANGLES];
                t.combinedPerLevel += data[b + P.PER_LEVEL];
                t.combinedEmitted += data[b + P.EMITTED];
                t.combinedTasks += tasks;
                if (clipped) combinedLimited = true;
                continue;
            }
            t.sphereTriangles += data[b + P.SPHERE_TRIANGLES];
            t.spherePerLevel += data[b + P.SPHERE_PER_LEVEL];
            t.sphereEmitted += data[b + P.SPHERE_EMITTED];
            t.cells += data[b + C.VISIBLE_CELLS];
            t.roots += data[b + C.ROOT_CANDIDATES];
            t.tasks += tasks;
            if (clipped) limited = true;
            t.selected += data[b + C.SELECTED];
            t.meshlets += data[b + P.MESHLETS];
            t.copies += data[b + P.COPIES];
            t.triangles += data[b + P.TRIANGLES];
            t.perLevel += data[b + P.PER_LEVEL];
            t.emitted += data[b + P.EMITTED];
            t.waiting += data[b + C.CUT_WAITING];
            t.unready += data[b + C.ROOT_UNREADY_INSTANCES];
        }
        if (this.raster) {
            const b = worlds * cuts * MESHLET_COUNTER_U32S;
            t.rasterPages += data[b + R.PAGES];
            t.rasterCopies += data[b + R.COPIES];
            t.rasterTriangles += data[b + R.TRIANGLES];
            t.rasterIndices += data[b + R.INDICES];
            t.depthSamples += data[b + R.DEPTH_SAMPLES];
            t.straySamples += data[b + R.STRAY_SAMPLES];
            if (data[b + R.PAGES] < tiles) t.rasterOverflow++;
        }
        if (limited) t.limited++;
        if (combinedLimited) t.combinedLimited++;
        this.onSample?.(t.emitted - before);
    }

    get label() {
        const t = this.totals;
        if (this.raster) {
            return ` | Raster ${t.rasterPages}/${t.tiles} pages, ${Math.round(t.rasterTriangles / Math.max(1, t.samples))} tris/frame`;
        }
        const duplicates = t.sphereEmitted - t.sphereTriangles;
        const savings = duplicates > 0 ? `, ${(100 * (1 - (t.emitted - t.triangles) / duplicates)).toFixed(1)}% fewer duplicates` : '';
        return ` | Casters avg ${Math.round(t.emitted / Math.max(1, t.samples))} tris, ${(t.emitted / Math.max(1, t.triangles)).toFixed(2)}x${savings}`;
    }
}

export { MeshletShadowProbe };
