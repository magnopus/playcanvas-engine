import { Compute } from '../../platform/graphics/compute.js';
import { FILTER_NEAREST, PIXELFORMAT_R32F, SHADERLANGUAGE_WGSL } from '../../platform/graphics/constants.js';
import { Shader } from '../../platform/graphics/shader.js';
import { Texture } from '../../platform/graphics/texture.js';
import { SHADOW_PCSS_32F } from '../constants.js';
import lightingPS from '../shader-lib/wgsl/chunks/lit/frag/lighting/lighting.js';
import { SHADOW_RASTER as R } from './constants.js';
import { HEIGHT, WIDTH, publishShadowScratchWGSL, publishShadowWGSL, virtualShadowWGSL } from './shaders/meshlet-virtual-shadow-wgsl.js';

/**
 * @import { Light } from '../light.js'
 */

/**
 * Persistent physical pages for a single camera and directional sun. The cache reserves
 * slots before dispatch. Only the GPU can make a reservation visible to lighting.
 *
 * @ignore
 */
class MeshletVirtualShadow {
    settings = new Float32Array([1, 0, 1, 1]);

    direction = new Float32Array(3);

    /** @type {Light|null} */
    light = null;

    pcss = false;

    _temporal = false;

    /**
     * Rotate PCSS disks with camera jitter. Enable when the camera resolves temporal history.
     *
     * @type {boolean}
     */
    set temporal(value) {
        if (this._temporal === value) return;
        this._temporal = value;
        for (const material of this.materials) {
            material.setDefine('MESHLET_PCSS_TEMPORAL', value);
            material.update();
        }
    }

    get temporal() {
        return this._temporal;
    }

    worlds = new Map();

    materials = new Set();

    quiet = 0;

    constructor(device, raster, cache) {
        this.cache = cache;
        this.casterBounds = raster.casterBounds;
        this.atlas = new Texture(device, {
            name: 'MeshletVirtualDepth',
            width: WIDTH,
            height: HEIGHT,
            format: PIXELFORMAT_R32F,
            storage: true,
            mipmaps: false,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST
        });
        this.raster = raster;
        // One publish compute per raster mode, each reading that rasterizer's scratch.
        this.publishers = {};
    }

    /**
     * How caster depth is rasterized into the pages, see MeshletShadowRaster#rasterMode.
     *
     * @type {'hardware'|'compute'}
     */
    set rasterMode(value) {
        this.raster.rasterMode = value;
    }

    get rasterMode() {
        return this.raster.rasterMode;
    }

    _publisher(device, mode) {
        let compute = this.publishers[mode];
        if (!compute) {
            const shader = new Shader(device, {
                name: 'MeshletPublishPages',
                cshader: mode === 'compute' ? publishShadowScratchWGSL : publishShadowWGSL,
                shaderLanguage: SHADERLANGUAGE_WGSL
            });
            compute = this.publishers[mode] = new Compute(device, shader);
            compute.setParameter('shadowState', this.raster.state);
            compute.setParameter('shadowZ', this.raster.depthAxis);
            compute.setParameter('virtualOutput', this.atlas);
        }
        return compute;
    }

    set enabled(value) {
        // A positive value also bounds the lighting shader's fallback search.
        this.settings[3] = value ? Math.max(this.settings[3], 1) : 0;
    }

    get enabled() {
        return this.settings[3] !== 0;
    }

    bind(material, probe) {
        if (this.materials.has(material)) return;
        this.materials.add(material);
        material.getShaderChunks('wgsl').set('lightingPS', virtualShadowWGSL + lightingPS);
        material.setDefine('MESHLET_VIRTUAL_SHADOW', true);
        material.setDefine('MESHLET_VIRTUAL_PCSS', this.pcss);
        material.setDefine('MESHLET_PCSS_TEMPORAL', this.temporal);
        if (this.light) {
            material.setParameter('virtualSoftParams', this.light._softShadowParams);
            material.setParameter('virtualCasterBounds', this.casterBounds);
        }
        material.setParameter('virtualDepth', this.atlas);
        material.setParameter('virtualSettings', this.settings);
        material.setParameter('virtualRight', probe.right);
        material.setParameter('virtualUp', probe.up);
        material.setParameter('virtualDirection', this.direction);
        material.update();
    }

    update(probe, directors) {
        const pcss = this.light?.shadowType === SHADOW_PCSS_32F;
        if (this.pcss !== pcss) {
            this.pcss = pcss;
            // Filtering changes only the receiver. Keep the published depths intact.
            for (const material of this.materials) {
                material.setDefine('MESHLET_VIRTUAL_PCSS', pcss);
                material.update();
            }
        }
        let invalidate = false;
        const sun = probe.sun;
        const right = sun.right;
        const up = sun.forward;
        for (let i = 0; i < 3; i++) {
            const axis = 'xyz'[i];
            if (probe.right[i] !== Math.fround(right[axis]) || probe.up[i] !== Math.fround(up[axis])) invalidate = true;
        }
        right.toArray(probe.right);
        up.toArray(probe.up);
        probe.direction.copy(sun.up).mulScalar(-1).toArray(this.direction);
        for (const [director, state] of this.worlds) {
            if (director.world !== state.world || !directors.includes(director)) {
                this.worlds.delete(director);
                for (const material of state.materials) this.materials.delete(material);
                invalidate = true;
            }
        }
        for (const director of directors) {
            const world = director.world;
            if (!world.finalized || !world.instanceCount) continue;
            let state = this.worlds.get(director);
            if (!state) {
                state = { world, materials: world.shadowReceiverMaterials, caster: world.casterVersion, content: world.contentVersion };
                this.worlds.set(director, state);
                for (const material of state.materials) this.bind(material, probe);
                invalidate = true;
            }
            if (state.caster !== world.casterVersion) {
                state.caster = world.casterVersion;
                invalidate = true;
            }
            if (state.content !== world.contentVersion) {
                state.content = world.contentVersion;
                this.quiet = 12;
            }
        }
        // Moving casters invalidate old depths immediately. Streaming leaves a valid
        // coarse cut, so refresh it once the burst settles without blanking the atlas.
        if (invalidate) {
            this.settings[2]++;
            this.cache.reset();
            probe.pending = 0;
        } else if (this.quiet > 0 && --this.quiet === 0) {
            this.cache.refresh();
        }
    }

    publish(device, batch) {
        const raster = this.raster;
        const compute = this._publisher(device, raster.mode);
        if (raster.mode === 'compute') {
            compute.setParameter('shadowScratch', raster.compute.scratch);
        } else {
            compute.setParameter('shadowDepth', raster.hardware.depth);
        }
        compute.setParameter('virtualEpoch', this.settings[2]);
        compute.setParameter('virtualPages[0]', batch.pages);
        compute.setupDispatch(R.TILE / 8, R.TILE / 8, batch.count);
        device.computeDispatch([compute], 'MeshletPublishPages');
    }

    destroy() {
        this.materials.clear();
        this.worlds.clear();
        for (const compute of Object.values(this.publishers)) {
            compute.destroy();
            compute.shader.destroy();
        }
        this.publishers = {};
        this.atlas.destroy();
    }
}

export { MeshletVirtualShadow };
