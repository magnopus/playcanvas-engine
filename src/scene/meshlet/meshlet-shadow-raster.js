import { BindGroup, DynamicBindGroup } from '../../platform/graphics/bind-group.js';
import { Compute } from '../../platform/graphics/compute.js';
import {
    BINDGROUP_MATERIAL, BINDGROUP_MESH, BINDGROUP_MESH_UB, BINDGROUP_VIEW, BUFFER_STATIC, BUFFERUSAGE_COPY_DST,
    BUFFERUSAGE_COPY_SRC, INDEXFORMAT_UINT32, PIXELFORMAT_DEPTH, PRIMITIVE_TRIANGLES, RENDERTARGET_ORIGIN_BOTTOM,
    SHADERLANGUAGE_WGSL
} from '../../platform/graphics/constants.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import { DrawCommands } from '../../platform/graphics/draw-commands.js';
import { IndexBuffer } from '../../platform/graphics/index-buffer.js';
import { RenderPass } from '../../platform/graphics/render-pass.js';
import { RenderTarget } from '../../platform/graphics/render-target.js';
import { Shader } from '../../platform/graphics/shader.js';
import { ShaderProcessorOptions } from '../../platform/graphics/shader-processor-options.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { Texture } from '../../platform/graphics/texture.js';
import { UniformBuffer } from '../../platform/graphics/uniform-buffer.js';
import { ShaderUtils } from '../shader-lib/shader-utils.js';
import { MESHLET_COUNTER_U32S, MESHLET_STRIDED_GROUPS, RECORD_U32S, SHADOW_RASTER as R } from './constants.js';
import { MAX_SHADOW_REFRESHES } from './shaders/meshlet-shadow-probe-wgsl.js';
import {
    SHADOW_PAGE_TEXELS, shadowAdmitWGSL, shadowCheckScratchWGSL, shadowCheckWGSL, shadowComputeArgsWGSL,
    shadowComputeRasterWGSL, shadowDepthPS, shadowDepthVS, shadowDrawArgsWGSL, shadowEmitWGSL, shadowScratchClearWGSL
} from './shaders/meshlet-shadow-raster-wgsl.js';

/**
 * @import { WebgpuGraphicsDevice } from '../../platform/graphics/webgpu/webgpu-graphics-device.js'
 */

const SIDE = R.GRID * R.TILE;
const primitive = { type: PRIMITIVE_TRIANGLES, base: 0, count: 0, indexed: true };

const makeShader = (device, name, cshader) => new Shader(device, { name, cshader, shaderLanguage: SHADERLANGUAGE_WGSL });

/**
 * The hardware raster: a 1024² depth scratch atlas, an index arena the probe view's index writer
 * expands the records into, and one indexed indirect draw per scheduled page through a 128²
 * viewport and scissor.
 *
 * @ignore
 */
class MeshletShadowRasterPass extends RenderPass {
    dynamic = new DynamicBindGroup();

    firstSlot = 0;

    entry = null;

    batch = null;

    probe = null;

    owner;

    constructor(device, owner) {
        super(device);
        this.name = 'MeshletPageRaster';
        this.owner = owner;
        this.depth = new Texture(device, {
            name: 'MeshletShadowScratch', width: SIDE, height: SIDE, format: PIXELFORMAT_DEPTH, mipmaps: false
        });
        this.target = new RenderTarget({ depthBuffer: this.depth, origin: RENDERTARGET_ORIGIN_BOTTOM });
        this.init(this.target);
        this.setStoreDepth(true);
        const shader = ShaderUtils.createShader(device, {
            uniqueName: 'MeshletPageDepth', attributes: {}, vertexWGSL: shadowDepthVS, fragmentWGSL: shadowDepthPS
        });
        this.shader = ShaderUtils.processShader(shader, new ShaderProcessorOptions());
        this.uniforms = new UniformBuffer(device, this.shader.meshUniformBufferFormat, false);
        this.commands = new DrawCommands(device, 4);
        this.indices = new IndexBuffer(device, INDEXFORMAT_UINT32, R.MAX_TRIANGLES * 3, BUFFER_STATIC, undefined, { storage: true, gpuOnly: true });
        this.check = new Compute(device, makeShader(device, 'MeshletPageCheck', shadowCheckWGSL));
        this.check.setParameter('shadowDepth', this.depth);
        this.check.setParameter('shadowState', owner.state);
        this.check.setupDispatch(SIDE / 64, SIDE / 64);
        this.validation = [this.check];
    }

    destroy() {
        this.check.destroy();
        this.check.shader?.destroy();
        this.commands.destroy();
        this.uniforms.destroy();
        this.indices.destroy();
        this.target.destroy();
        this.depth.destroy();
        super.destroy();
    }

    // Per world: expand the records into indices, then draw each page.
    drawWorld(entry, index) {
        const { device, owner } = this;
        let hw = entry.hardware;
        if (!hw) {
            const args = new Compute(device, owner.argsShader);
            args.setParameter('shadowState', owner.state);
            args.setupDispatch(1);
            const bindGroup = new BindGroup(device, this.shader.meshBindGroupFormat);
            hw = entry.hardware = { args, bindGroup, emission: [entry.emit, args], expansion: [entry.view.culler.indexWrite] };
        }
        const { world } = entry;
        const write = entry.view.culler.indexWrite;
        write.setParameter('counters', owner.counters);
        write.setParameter('records', owner.records);
        write.setParameter('drawIndices', this.indices);
        write.setParameter('recordCapacity', R.MAX_COPIES);
        write.setupDispatch(MESHLET_STRIDED_GROUPS);
        hw.bindGroup.setStorageBuffer('records', owner.records);
        hw.bindGroup.setStorageBuffer('objectData', world.objectDataBuffer);
        hw.bindGroup.setStorageBuffer('meshletRecordPool', world.recordBuffer);
        hw.bindGroup.setStorageBuffer('pagePool', world.pagePool);

        const batch = this.batch;
        this.entry = entry;
        this.firstSlot = device.getIndirectDrawSlot(batch.count);
        hw.args.setParameter('firstSlot', this.firstSlot);
        hw.args.setParameter('shadowCount', batch.count);
        hw.args.setParameter('indirectDraw', device.indirectDrawBuffer);
        device.computeDispatch(hw.emission, 'MeshletPageEmit');
        device.computeDispatch(hw.expansion, 'MeshletPageIndices');
        this.setClearDepth(index === 0 ? 1 : undefined);
        this.render();
    }

    execute() {
        const { entry, uniforms, batch, probe, owner } = this;
        const device = /** @type {WebgpuGraphicsDevice} */ (this.device);
        const { world } = entry;
        const bindGroup = entry.hardware.bindGroup;
        device.setDrawStates(undefined, DepthState.DEFAULT);
        device.setShader(this.shader);
        device.setBindGroup(BINDGROUP_VIEW, device.emptyBindGroup);
        device.setBindGroup(BINDGROUP_MATERIAL, device.emptyBindGroup);
        bindGroup.commit();
        device.setBindGroup(BINDGROUP_MESH, bindGroup);
        uniforms.startUpdate(this.dynamic);
        uniforms.set('recordSlotWords', world.recordSlotWords);
        uniforms.set('recordBaseWords', world.recordBaseWords);
        uniforms.set('pageSizeWords', world.pageSizeBytes / 4);
        uniforms.set('shadowTiles[0]', batch.tiles);
        uniforms.set('shadowRight', probe.right);
        uniforms.set('shadowUp', probe.up);
        uniforms.set('shadowZ', owner.depthAxis);
        uniforms.endUpdate();
        device.setBindGroup(BINDGROUP_MESH_UB, this.dynamic.bindGroup, this.dynamic.offsets);
        for (let i = 0; i < batch.count; i++) {
            const x = (i % R.GRID) * R.TILE;
            const y = Math.floor(i / R.GRID) * R.TILE;
            device.setViewport(x, y, R.TILE, R.TILE);
            device.setScissor(x, y, R.TILE, R.TILE);
            this.commands.slotIndex = this.firstSlot + i;
            device.draw(primitive, this.indices, 1, this.commands);
        }
    }
}

/**
 * The compute raster: a u32 depth scratch of one 128² block per scheduled page, cleared for the
 * batch's pages only, and one workgroup per (meshlet, page) record rasterizing straight into it
 * (see shadowComputeRasterWGSL). No index arena: its record arena is larger
 * (SHADOW_RASTER.COMPUTE_MAX_COPIES) and its triangle limit only bounds a batch's work.
 *
 * @ignore
 */
class MeshletShadowRasterCompute {
    constructor(device, owner) {
        this.device = device;
        this.owner = owner;
        this.scratch = new StorageBuffer(device, MAX_SHADOW_REFRESHES * SHADOW_PAGE_TEXELS * 4);
        this.argsShader = makeShader(device, 'MeshletPageRasterArgs', shadowComputeArgsWGSL);
        this.rasterShader = makeShader(device, 'MeshletPageRaster', shadowComputeRasterWGSL);
        this.clear = new Compute(device, makeShader(device, 'MeshletPageClear', shadowScratchClearWGSL));
        this.clear.setParameter('shadowScratch', this.scratch);
        this.check = new Compute(device, makeShader(device, 'MeshletPageCheck', shadowCheckScratchWGSL));
        this.check.setParameter('shadowScratch', this.scratch);
        this.check.setParameter('shadowState', owner.state);
        this.check.setupDispatch(SIDE / 64, SIDE / 64);
        this.clearing = [this.clear];
        this.validation = [this.check];
    }

    destroy() {
        for (const compute of [this.clear, this.check]) {
            compute.destroy();
            compute.shader?.destroy();
        }
        this.argsShader.destroy();
        this.rasterShader.destroy();
        this.scratch.destroy();
    }

    // Before the first world: clear the scheduled pages.
    begin(batch) {
        this.clear.setParameter('shadowCount', batch.count);
        this.clear.setupDispatch(SHADOW_PAGE_TEXELS / 256, batch.count);
        this.check.setParameter('shadowCount', batch.count);
        this.device.computeDispatch(this.clearing, 'MeshletPageClear');
    }

    drawWorld(entry, batch, probe) {
        this.device.computeDispatch(entry.emission, 'MeshletPageEmit');
        this.rasterize(entry, batch, probe);
    }

    // Rasterizes the records the world's emit pass wrote.
    rasterize(entry, batch, probe) {
        const { device, owner } = this;
        let cs = entry.compute;
        if (!cs) {
            const args = new Compute(device, this.argsShader);
            args.setupDispatch(1);
            const raster = new Compute(device, this.rasterShader);
            cs = entry.compute = { args, raster, rasterization: [args, raster] };
        }
        const { world } = entry;
        const { args, raster } = cs;
        const slot = device.getIndirectDispatchSlot();
        args.setParameter('dispatchSlot', slot);
        args.setParameter('copyLimit', R.COMPUTE_MAX_COPIES);
        args.setParameter('counters', owner.counters);
        args.setParameter('indirectDispatch', device.indirectDispatchBuffer);
        raster.setParameter('copyLimit', R.COMPUTE_MAX_COPIES);
        raster.setParameter('counters', owner.counters);
        raster.setParameter('records', owner.records);
        raster.setParameter('shadowScratch', this.scratch);
        raster.setParameter('objectData', world.objectDataBuffer);
        raster.setParameter('meshletRecordPool', world.recordBuffer);
        raster.setParameter('pagePool', world.pagePool);
        raster.setParameter('recordSlotWords', world.recordSlotWords);
        raster.setParameter('recordBaseWords', world.recordBaseWords);
        raster.setParameter('pageSizeWords', world.pageSizeBytes / 4);
        raster.setParameter('shadowTiles[0]', batch.tiles);
        raster.setParameter('shadowRight', probe.right);
        raster.setParameter('shadowUp', probe.up);
        raster.setParameter('shadowZ', owner.depthAxis);
        raster.setupIndirectDispatch(slot);
        device.computeDispatch(cs.rasterization, 'MeshletPageRaster');
    }
}

/**
 * Bounded depth rasterisation. A single scratch and output arena serve every world. Each world's
 * draw consumes its packed records before the next world overwrites them.
 *
 * Two interchangeable rasterizers fill the scratch, see {@link rasterMode}. Both read the same
 * admission, emitted records, depth axis and tiles; the publish and validation passes read the
 * scratch of the one that ran ({@link mode}).
 *
 * @ignore
 */
class MeshletShadowRaster {
    depthAxis = new Float32Array(4);

    // Signed near corner of the caster bounds and light-space depth span for PCSS.
    casterBounds = new Float32Array(4);

    entries = new Map();

    active = [];

    /** @type {MeshletShadowRasterPass|null} */
    hardware = null;

    /** @type {MeshletShadowRasterCompute|null} */
    compute = null;

    /** @type {StorageBuffer|null} */
    records = null;

    /**
     * The rasterizer the current batch uses, from {@link rasterMode} at its start.
     *
     * @type {'hardware'|'compute'}
     */
    mode = 'compute';

    _rasterMode = 'compute';

    /**
     * The compute raster's triangle budget per batch: the pages of a batch are admitted, in
     * receiver order, while their triangles fit (the rest retry later). It needs no index arena,
     * so it only bounds the work, and with it the worst frame, of a cold fill: raising it fills in
     * fewer frames, each slower. Defaults to SHADOW_RASTER.COMPUTE_MAX_TRIANGLES, the hardware
     * raster's per-batch budget (its arena's MAX_TRIANGLES).
     *
     * @type {number}
     */
    computeTriangleLimit = R.COMPUTE_MAX_TRIANGLES;

    /**
     * @param {WebgpuGraphicsDevice} device - WebGPU device.
     * @param {'hardware'|'compute'} [rasterMode] - See {@link rasterMode}.
     */
    constructor(device, rasterMode = 'compute') {
        this.device = device;
        const stateWords = R.HEADER_WORDS + MAX_SHADOW_REFRESHES * R.PAGE_WORDS;
        this.state = new StorageBuffer(device, stateWords * 4, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
        this.counters = new StorageBuffer(device, MESHLET_COUNTER_U32S * 4, BUFFERUSAGE_COPY_DST);
        this.emitShader = makeShader(device, 'MeshletPageEmit', shadowEmitWGSL);
        this.argsShader = makeShader(device, 'MeshletPageArgs', shadowDrawArgsWGSL);
        this.admit = new Compute(device, makeShader(device, 'MeshletPageAdmit', shadowAdmitWGSL));
        this.admit.setParameter('shadowState', this.state);
        this.admit.setupDispatch(1);
        this.admission = [this.admit];
        this.rasterMode = rasterMode;
        this._applyMode();
    }

    /**
     * How caster depth is rasterized into the page scratch. 'hardware' expands each world's
     * records into an index arena and draws every scheduled page through its own viewport into a
     * depth texture, within SHADOW_RASTER.MAX_COPIES records and MAX_TRIANGLES triangles a batch.
     * 'compute' rasterizes the records in a compute pass into a u32 scratch with atomicMin, with
     * no index arena, more records (COMPUTE_MAX_COPIES) and an adjustable triangle budget
     * ({@link computeTriangleLimit}). Both draw
     * two-sided with the same depth offset and sample positions; the published pages match up to
     * rasterization ties. A change applies from the next batch and frees the other's resources.
     * Defaults to 'compute'.
     *
     * @type {'hardware'|'compute'}
     */
    set rasterMode(value) {
        this._rasterMode = value === 'hardware' ? 'hardware' : 'compute';
    }

    get rasterMode() {
        return this._rasterMode;
    }

    _applyMode() {
        const mode = this._rasterMode;
        const { device } = this;
        this.mode = mode;
        const copies = mode === 'compute' ? R.COMPUTE_MAX_COPIES : R.MAX_COPIES;
        if (this.records?.byteSize !== copies * RECORD_U32S * 4) {
            this.records?.destroy();
            this.records = new StorageBuffer(device, copies * RECORD_U32S * 4, BUFFERUSAGE_COPY_DST);
        }
        if (mode === 'compute') {
            this.hardware?.destroy();
            this.hardware = null;
            this.compute ??= new MeshletShadowRasterCompute(device, this);
        } else {
            this.compute?.destroy();
            this.compute = null;
            this.hardware ??= new MeshletShadowRasterPass(device, this);
        }
        for (const entry of this.entries.values()) this._releaseMode(entry);
        this.admit.setParameter('copyLimit', copies);
    }

    // Frees an entry's computes of the rasterizer that is not active.
    _releaseMode(entry) {
        if (this.mode !== 'hardware') {
            entry.hardware?.args.destroy();
            entry.hardware?.bindGroup.destroy();
            entry.hardware = null;
        }
        if (this.mode !== 'compute') {
            entry.compute?.args.destroy();
            entry.compute?.raster.destroy();
            entry.compute = null;
        }
    }

    release(view) {
        const entry = this.entries.get(view);
        if (!entry) return;
        entry.masks.destroy();
        entry.emit.destroy();
        entry.hardware?.args.destroy();
        entry.hardware?.bindGroup.destroy();
        entry.compute?.args.destroy();
        entry.compute?.raster.destroy();
        this.entries.delete(view);
        // The hardware pass keeps its last world until the next batch draws.
        if (this.hardware?.entry === entry) this.hardware.entry = null;
        // An idle probe can outlive a removed world.
        this.active.length = 0;
    }

    destroy() {
        for (const view of this.entries.keys()) this.release(view);
        this.active.length = 0;
        this.hardware?.destroy();
        this.compute?.destroy();
        this.admit.destroy();
        this.admit.shader?.destroy();
        this.emitShader.destroy();
        this.argsShader.destroy();
        this.records?.destroy();
        this.counters.destroy();
        this.state.destroy();
    }

    begin() {
        if (this.mode !== this._rasterMode) this._applyMode();
        this.admit.setParameter('triangleLimit', this.mode === 'compute' ? Math.max(1, Math.min(Math.floor(this.computeTriangleLimit), 0x55555555)) : R.MAX_TRIANGLES);
        this.active.length = 0;
        this.state.clear();
    }

    prepare(view) {
        const { device } = this;
        const { world, culler } = view;
        let entry = this.entries.get(view);
        if (!entry) {
            const masks = new StorageBuffer(device, view.recordCapacity * 8, BUFFERUSAGE_COPY_DST);
            culler.meshletCull.setParameter('shadowMasks', masks);
            culler.meshletCull.setParameter('shadowState', this.state);
            const emit = new Compute(device, this.emitShader);
            emit.setParameter('shadowMasks', masks);
            emit.setParameter('shadowState', this.state);
            emit.setParameter('selectedMeshlets', view.selectedMeshletsBuffer);
            emit.setParameter('shadowSelection', view.countersBuffer);
            emit.setParameter('recordSlotWords', world.recordSlotWords);
            emit.setParameter('recordBaseWords', world.recordBaseWords);
            emit.setParameter('counters', this.counters);
            emit.setupDispatch(MESHLET_STRIDED_GROUPS);
            entry = { view, world, masks, emit, emission: [emit], hardware: null, compute: null };
            this.entries.set(view, entry);
        }
        entry.emit.setParameter('meshletRecordPool', world.recordBuffer);
        entry.emit.setParameter('records', this.records);
        this.active.push(entry);
    }

    drawBatch(probe, batch, results) {
        const { device, active } = this;
        this.admit.setParameter('shadowCuts', results);
        this.admit.setParameter('worldCount', active.length);
        this.admit.setParameter('shadowCount', batch.count);
        device.computeDispatch(this.admission, 'MeshletPageAdmit');

        // Fit a common light-space depth range so depth from different worlds composes.
        const d = probe.direction;
        const bounds = this.casterBounds;
        bounds.fill(Infinity);
        let near = Infinity;
        let far = -Infinity;
        for (const entry of active) {
            const box = entry.world.worldBounds;
            const z = box.center.dot(d);
            const h = box.halfExtents;
            const r = Math.abs(d.x) * h.x + Math.abs(d.y) * h.y + Math.abs(d.z) * h.z + 1;
            bounds[0] = Math.min(bounds[0], Math.sign(d.x) * box.center.x - h.x);
            bounds[1] = Math.min(bounds[1], Math.sign(d.y) * box.center.y - h.y);
            bounds[2] = Math.min(bounds[2], Math.sign(d.z) * box.center.z - h.z);
            near = Math.min(near, z - r);
            far = Math.max(far, z + r);
        }
        bounds[3] = far - near;
        const scale = 1 / (far - near);
        this.depthAxis[0] = d.x * scale;
        this.depthAxis[1] = d.y * scale;
        this.depthAxis[2] = d.z * scale;
        this.depthAxis[3] = -near * scale;

        const raster = this.hardware ?? this.compute;
        if (this.hardware) {
            this.hardware.probe = probe;
            this.hardware.batch = batch;
        } else {
            this.compute.begin(batch);
        }
        for (let i = 0; i < active.length; i++) {
            this.counters.clear();
            if (this.hardware) {
                this.hardware.drawWorld(active[i], i);
            } else {
                this.compute.drawWorld(active[i], batch, probe);
            }
        }
        device.computeDispatch(raster.validation, 'MeshletPageCheck');
        results.copy(this.state, 0, active.length * MESHLET_COUNTER_U32S * 4, R.HEADER_WORDS * 4);
    }
}

export { MeshletShadowRaster, MeshletShadowRasterCompute };
