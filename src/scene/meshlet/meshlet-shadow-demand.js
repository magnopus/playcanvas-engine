import { Debug } from '../../core/debug.js';
import { FloatPacking } from '../../core/math/float-packing.js';
import { Vec3 } from '../../core/math/vec3.js';
import { Compute } from '../../platform/graphics/compute.js';
import { BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, PIXELFORMAT_R16F, SHADERLANGUAGE_WGSL } from '../../platform/graphics/constants.js';
import { FramePass } from '../../platform/graphics/frame-pass.js';
import { Shader } from '../../platform/graphics/shader.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { WebgpuReadbackPool } from '../../platform/graphics/webgpu/webgpu-readback-pool.js';
import { Light } from '../light.js';
import { SHADOW_RASTER } from './constants.js';
import { MeshletShadowCache, shadowLevelCount, SHADOW_INTERIOR, SHADOW_LEVELS, SHADOW_PAGES, SHADOW_PITCH } from './meshlet-shadow-cache.js';
import { MeshletShadowProbe } from './meshlet-shadow-probe.js';
import { meshletShadowDemandWGSL } from './shaders/meshlet-shadow-demand-wgsl.js';
import { MAX_SHADOW_REFRESHES } from './shaders/meshlet-shadow-probe-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { Texture } from '../../platform/graphics/texture.js'
 * @import { Camera } from '../camera.js'
 * @import { GraphNode } from '../graph-node.js'
 * @import { WebgpuGraphicsDevice } from '../../platform/graphics/webgpu/webgpu-graphics-device.js'
 */

// Unproject at infinity (clip w = 1, view z = -1) to avoid subtracting large world
// positions. The shader matrix already incorporates the render target orientation and jitter.
function projectRay(out, camera, axis) {
    const m = camera._viewProjInverse64.data;
    const z = (1 - camera.projectionMatrix.data[10]) * 0.5;
    out[0] = axis.x * m[0] + axis.y * m[1] + axis.z * m[2];
    out[1] = axis.x * m[4] + axis.y * m[5] + axis.z * m[6];
    out[2] = axis.x * (m[8] * z + m[12]) + axis.y * (m[9] * z + m[13]) + axis.z * (m[10] * z + m[14]);
    out[3] = axis.dot(camera.node.getPosition());
}

/**
 * Receiver marking for a perspective CameraFrame and a directional light. The group runs
 * this pass after opaque draws. The histogram drives diagnostics or virtual page refreshes.
 *
 * @ignore
 */
class MeshletShadowDemand extends FramePass {
    rayX = new Float32Array(4);

    rayY = new Float32Array(4);

    settings = new Float32Array(4);

    // Requested during fog frameUpdate and consumed once by the receiver pass.
    fogDistance = 0;

    fogParams = new Float32Array(4);

    pending = 0;

    head = 0;

    destroyed = false;

    samples = 0;

    skipped = 0;

    totalPages = 0;

    totalNew = 0;

    totalMissing = 0;

    totalUpdates = 0;

    totalFallback = 0;

    totalPixels = 0;

    totalReused = 0;

    totalGap = 0;

    levelPages = new Float64Array(SHADOW_LEVELS);

    levelPixels = new Float64Array(SHADOW_LEVELS);

    /**
     * @param {GraphicsDevice} device - WebGPU device.
     * @param {Camera} camera - Perspective camera.
     * @param {Light|GraphNode} sun - Directional light with its shadow settings, or a node for the default tent filter.
     * @param {number} distance - Optional receiver limit in metres. Zero follows the camera far plane.
     * @param {number} [slots] - Physical fine slots.
     * @param {number} [updates] - Refresh budget per frame.
     * @param {number} [pitch] - Target screen pixels per shadow texel.
     * @param {boolean|'levels'|'compare'|'bounds'|'levelBounds'|'raster'|'rasterSphere'|'virtual'} [probeCasters] - Replay combined (true), per level
     * ('levels') or both on identical batches ('compare'). Compare projected bounds against
     * spheres on a combined cut ('bounds') or independent level cuts ('levelBounds').
     * 'raster' and 'rasterSphere' draw bounded depth with projected or sphere overlap.
     * 'virtual' also publishes accepted depths to meshlet forward lighting.
     */
    constructor(device, camera, sun, distance, slots = 512, updates = 32, pitch = 1, probeCasters = false) {
        super(device);
        this.name = 'MeshletShadowDemand';
        this.camera = camera;
        this.sun = sun instanceof Light ? sun._node : sun;
        this.distance = distance;
        this.pitch = pitch;
        if (probeCasters === 'virtual') slots = Math.min(slots, SHADOW_RASTER.MAX_SLOTS);
        this.cache = new MeshletShadowCache(slots, probeCasters ? Math.min(updates, MAX_SHADOW_REFRESHES) : updates);
        this.shader = new Shader(device, {
            name: this.name,
            shaderLanguage: SHADERLANGUAGE_WGSL,
            cshader: meshletShadowDemandWGSL
        });
        this.compute = new Compute(device, this.shader, this.name);
        this.chain = [this.compute];
        this.histogram = new StorageBuffer(device, (SHADOW_PAGES + 1) * 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
        this.compute.setParameter('histogram', this.histogram);
        this.pool = new WebgpuReadbackPool(/** @type {WebgpuGraphicsDevice} */ (device));
        this.casters = probeCasters ? new MeshletShadowProbe(device, this.sun, this.pool, probeCasters, this.cache) : null;
        if (this.casters?.virtual && sun instanceof Light) this.casters.virtual.light = sun;
        this.queue = Array.from({ length: 4 }, () => ({
            counts: new Uint32Array(SHADOW_PAGES + 1), x: 0, y: 0, fog: false, origin: new Vec3(), ready: false, failed: false
        }));
    }

    destroy() {
        this.destroyed = true;
        this.casters?.destroy();
        this.pool.destroy();
        this.compute.destroy();
        this.shader.destroy();
        this.histogram.destroy();
        super.destroy();
    }

    execute() {
        const fogDistance = this.fogDistance;
        this.fogDistance = 0;
        if (this.casters?.virtual && !this.casters.virtual.enabled) return;
        const { camera, compute, histogram, queue } = this;
        const frame = /** @type {FramePass & {sceneDepthTexture?: Texture}} */ (camera.framePasses[0]);
        const depth = frame?.sceneDepthTexture;
        if (!depth || this.pending === queue.length) {
            this.skipped++;
            return;
        }

        projectRay(this.rayX, camera, this.sun.right);
        projectRay(this.rayY, camera, this.sun.forward);
        this.settings[0] = 2 * this.pitch / (depth.height * camera.projectionMatrix.data[5] * SHADOW_PITCH);
        this.settings[1] = this.distance > 0 ? Math.min(this.distance, camera.farClip) : camera.farClip;
        // The maximum of each linear ray over the four NDC corners is the sum of magnitudes.
        const x = this.rayX;
        const y = this.rayY;
        const extent = Math.max(Math.abs(x[0]) + Math.abs(x[1]) + Math.abs(x[2]),
            Math.abs(y[0]) + Math.abs(y[1]) + Math.abs(y[2]));
        this.settings[2] = shadowLevelCount(this.settings[1], this.settings[0], extent);
        // Match CameraFrame's reciprocal-depth clear in the attachment's precision.
        const clear = 1 / camera.farClip;
        this.settings[3] = depth.format === PIXELFORMAT_R16F ? FloatPacking.half2Float(FloatPacking.float2Half(clear)) : clear;
        const virtual = this.casters?.virtual;
        if (virtual) {
            virtual.settings[0] = this.settings[0];
            virtual.settings[1] = this.settings[1];
            virtual.settings[3] = this.settings[2];
        }
        // The projected ray length cannot exceed the march distance. Bound the radius in
        // pages even when the fog reaches the sky, leaving most slots for surface receivers.
        const fog = this.fogParams;
        fog[0] = Math.min(fogDistance, this.settings[1]);
        if (fog[0] > 0) {
            const radius = Math.min(9, Math.sqrt(this.cache.capacity) * 0.4);
            const scale = fog[0] / (radius * SHADOW_INTERIOR * SHADOW_PITCH);
            fog[1] = Math.min(SHADOW_LEVELS - 1, Math.ceil(Math.log2(Math.max(1, scale))));
            fog[2] = 1 / camera.projectionMatrix.data[0];
            fog[3] = 1 / camera.projectionMatrix.data[5];
        }
        compute.setParameter('fogParams', fog);
        compute.setParameter('receiverDepth', depth);
        compute.setParameter('rayX', this.rayX);
        compute.setParameter('rayY', this.rayY);
        compute.setParameter('settings', this.settings);
        compute.setupDispatch(Math.ceil(depth.width / 8), Math.ceil(depth.height / 8));
        histogram.clear();
        this.device.computeDispatch(this.chain, this.name);

        const slot = queue[(this.head + this.pending++) % queue.length];
        if (this.casters) slot.origin.copy(camera.node.getPosition());
        slot.fog = fog[0] > 0;
        slot.x = this.rayX[3];
        slot.y = this.rayY[3];
        this.pool.read(histogram, 0, histogram.byteSize, slot.counts).then(() => {
            this.complete(slot, false);
        }, (error) => {
            if (!this.destroyed) Debug.warnOnce('Shadow demand readback failed', error);
            this.complete(slot, true);
        });
    }

    // Mappings can complete out of order. Replay only contiguous results in render order.
    complete(slot, failed) {
        if (this.destroyed) return;
        slot.ready = true;
        slot.failed = failed;
        const { queue, cache } = this;
        while (this.pending && queue[this.head].ready) {
            const sample = queue[this.head];
            sample.ready = false;
            this.head = (this.head + 1) % queue.length;
            this.pending--;
            if (sample.failed) {
                this.skipped++;
                continue;
            }
            cache.update(sample.counts, sample.x, sample.y, sample.fog);
            this.casters?.enqueue(cache, sample.origin);
            this.samples++;
            this.totalPages += cache.pages;
            this.totalNew += cache.newPages;
            this.totalMissing += cache.missing;
            this.totalUpdates += cache.updates;
            this.totalFallback += cache.fallback;
            this.totalPixels += cache.receivers;
            this.totalReused += cache.reused;
            this.totalGap += cache.reuseGap;
            for (let i = 0; i < SHADOW_LEVELS; i++) {
                this.levelPages[i] += cache.levels[i];
                this.levelPixels[i] += cache.pixels[i];
            }
        }
    }

    /** @returns {string} Latest completed sample for the examples. */
    get label() {
        const c = this.cache;
        if (!this.samples) return 'Waiting for shadow receivers';
        return `Shadow tiles ${c.pages} visible, ${c.newPages} new, ${c.missing} missing, ${c.updates} updated, ` +
            `${c.size}/${c.capacity} cached, ${(100 * c.fallback / Math.max(1, c.receivers)).toFixed(2)}% fallback${this.casters?.label ?? ''}`;
    }
}

export { MeshletShadowDemand };
