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
    shadowAdmitWGSL, shadowCheckWGSL, shadowDepthPS, shadowDepthVS, shadowDrawArgsWGSL, shadowEmitWGSL
} from './shaders/meshlet-shadow-raster-wgsl.js';

/**
 * @import { WebgpuGraphicsDevice } from '../../platform/graphics/webgpu/webgpu-graphics-device.js'
 */

const SIDE = R.GRID * R.TILE;
const primitive = { type: PRIMITIVE_TRIANGLES, base: 0, count: 0, indexed: true };

/**
 * Bounded depth rasterisation. A single scratch atlas and output arena serve every world.
 * Each world's draw consumes its packed records before the next world overwrites them.
 *
 * @ignore
 */
class MeshletShadowRaster extends RenderPass {
    depthAxis = new Float32Array(4);

    // Signed near corner of the caster bounds and light-space depth span for PCSS.
    casterBounds = new Float32Array(4);

    dynamic = new DynamicBindGroup();

    entries = new Map();

    active = [];

    firstSlot = 0;

    constructor(device) {
        super(device);
        this.name = 'MeshletPageRaster';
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
        const stateWords = R.HEADER_WORDS + MAX_SHADOW_REFRESHES * R.PAGE_WORDS;
        this.state = new StorageBuffer(device, stateWords * 4, BUFFERUSAGE_COPY_DST | BUFFERUSAGE_COPY_SRC);
        this.records = new StorageBuffer(device, R.MAX_COPIES * RECORD_U32S * 4, BUFFERUSAGE_COPY_DST);
        this.indices = new IndexBuffer(device, INDEXFORMAT_UINT32, R.MAX_TRIANGLES * 3, BUFFER_STATIC, undefined, { storage: true, gpuOnly: true });
        this.counters = new StorageBuffer(device, MESHLET_COUNTER_U32S * 4, BUFFERUSAGE_COPY_DST);
        const make = (name, cshader) => new Shader(device, { name, cshader, shaderLanguage: SHADERLANGUAGE_WGSL });
        this.emitShader = make('MeshletPageEmit', shadowEmitWGSL);
        this.argsShader = make('MeshletPageArgs', shadowDrawArgsWGSL);
        this.admit = new Compute(device, make('MeshletPageAdmit', shadowAdmitWGSL));
        this.admit.setParameter('triangleLimit', R.MAX_TRIANGLES);
        this.admit.setParameter('copyLimit', R.MAX_COPIES);
        this.admit.setParameter('shadowState', this.state);
        this.admit.setupDispatch(1);
        this.check = new Compute(device, make('MeshletPageCheck', shadowCheckWGSL));
        this.check.setParameter('shadowDepth', this.depth);
        this.check.setParameter('shadowState', this.state);
        this.check.setupDispatch(SIDE / 64, SIDE / 64);
        this.admission = [this.admit];
        this.validation = [this.check];
    }

    release(view) {
        const entry = this.entries.get(view);
        if (!entry) return;
        entry.masks.destroy();
        entry.emit.destroy();
        entry.args.destroy();
        entry.bindGroup.destroy();
        this.entries.delete(view);
        // An idle probe can outlive a removed world.
        this.active.length = 0;
        this.entry = null;
    }

    destroy() {
        for (const view of this.entries.keys()) this.release(view);
        this.active.length = 0;
        this.admit.destroy();
        this.check.destroy();
        this.admit.shader?.destroy();
        this.check.shader?.destroy();
        this.emitShader.destroy();
        this.argsShader.destroy();
        this.commands.destroy();
        this.uniforms.destroy();
        this.indices.destroy();
        this.records.destroy();
        this.counters.destroy();
        this.state.destroy();
        this.target.destroy();
        this.depth.destroy();
        super.destroy();
    }

    begin() {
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
            emit.setParameter('records', this.records);
            emit.setupDispatch(MESHLET_STRIDED_GROUPS);
            const args = new Compute(device, this.argsShader);
            args.setParameter('shadowState', this.state);
            args.setupDispatch(1);
            const write = culler.indexWrite;
            write.setParameter('counters', this.counters);
            write.setParameter('records', this.records);
            write.setParameter('drawIndices', this.indices);
            write.setParameter('recordCapacity', R.MAX_COPIES);
            write.setupDispatch(MESHLET_STRIDED_GROUPS);
            const bindGroup = new BindGroup(device, this.shader.meshBindGroupFormat);
            bindGroup.setStorageBuffer('records', this.records);
            bindGroup.setStorageBuffer('objectData', world.objectDataBuffer);
            entry = { world, masks, emit, args, bindGroup, emission: [emit, args], expansion: [write] };
            this.entries.set(view, entry);
        }
        entry.emit.setParameter('meshletRecordPool', world.recordBuffer);
        entry.bindGroup.setStorageBuffer('meshletRecordPool', world.recordBuffer);
        entry.bindGroup.setStorageBuffer('pagePool', world.pagePool);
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
        this.probe = probe;
        this.batch = batch;
        for (let i = 0; i < active.length; i++) {
            const entry = active[i];
            this.entry = entry;
            this.firstSlot = device.getIndirectDrawSlot(batch.count);
            entry.args.setParameter('firstSlot', this.firstSlot);
            entry.args.setParameter('shadowCount', batch.count);
            entry.args.setParameter('indirectDraw', device.indirectDrawBuffer);
            this.counters.clear();
            device.computeDispatch(entry.emission, 'MeshletPageEmit');
            device.computeDispatch(entry.expansion, 'MeshletPageIndices');
            this.setClearDepth(i === 0 ? 1 : undefined);
            this.render();
        }
        device.computeDispatch(this.validation, 'MeshletPageCheck');
        results.copy(this.state, 0, active.length * MESHLET_COUNTER_U32S * 4, R.HEADER_WORDS * 4);
    }

    execute() {
        const { entry, uniforms, batch, probe } = this;
        const device = /** @type {WebgpuGraphicsDevice} */ (this.device);
        const { world, bindGroup } = entry;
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
        uniforms.set('shadowZ', this.depthAxis);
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

export { MeshletShadowRaster };
