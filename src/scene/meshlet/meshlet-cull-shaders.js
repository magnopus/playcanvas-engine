import { meshletCutEmitWGSL, meshletCutQueueArgsWGSL, meshletCutQueueWGSL } from './shaders/meshlet-cut-wgsl.js';
import {
    meshletRootAdmitWGSL, meshletRootBandArgsWGSL, meshletRootClassifyWGSL, meshletRootScatterWGSL
} from './shaders/meshlet-root-admit-wgsl.js';
import { PIXELFORMAT_R32F, SHADERLANGUAGE_WGSL } from '../../platform/graphics/constants.js';
import { Shader } from '../../platform/graphics/shader.js';
import { Texture } from '../../platform/graphics/texture.js';
import {
    cellCullWGSL, dispatchArgsWGSL, meshletCullWGSL, finalizeArgsWGSL, indexWriteWGSL, resetPhase2WGSL
} from './shaders/meshlet-cull-wgsl.js';
import { meshletSwRasterArgsWGSL, meshletSwRasterWGSL } from './shaders/meshlet-sw-raster-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 */

// the compiled shaders by property name; MeshletCuller creates its computes from these names
const SHADERS = {
    cellCull: cellCullWGSL,
    cutQueue: meshletCutQueueWGSL,
    cutQueueArgs: meshletCutQueueArgsWGSL,
    cutEmit: meshletCutEmitWGSL,
    rootClassify: meshletRootClassifyWGSL,
    rootBandArgs: meshletRootBandArgsWGSL,
    rootScatter: meshletRootScatterWGSL,
    rootAdmit: meshletRootAdmitWGSL,
    dispatchArgs: dispatchArgsWGSL,
    meshletCull: meshletCullWGSL,
    finalizeArgs: finalizeArgsWGSL,
    indexWrite: indexWriteWGSL,
    resetPhase2: resetPhase2WGSL
};

/**
 * The compiled cull compute shaders, plus the placeholder HZB texture bound when no HZB is
 * active. These are stateless - all per-view state rides on the {@link Compute} instances - so
 * one set is shared by every {@link MeshletCuller}, including the cullers for shadow cascades.
 *
 * @ignore
 */
class MeshletCullShaders {
    /** @type {Shader|null} - Paired sphere overlap on the same cut as the projected pass. */
    sphereReference = null;

    /**
     * The hybrid raster mode's shaders (see {@link swShaders}), compiled on first use.
     *
     * @type {{ cull: Shader, args: Shader, raster: Shader }|null}
     */
    _sw = null;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {string} [probe] - Optional dirty-tile test for count-only shadow traversal.
     * @param {string} [bounds] - Optional projected bounds test paired with a sphere reference.
     * @param {string} [mask] - Optional raster page mask and cost bindings.
     */
    constructor(device, probe = '', bounds = '', mask = '') {
        this.countOnly = !!probe;
        const cdefines = probe ? new Map([['MESHLET_SHADOW_PROBE', '1']]) : undefined;
        const cincludes = probe ? new Map([['shadowProbeCS', probe]]) : undefined;
        if (bounds && cincludes) cincludes.set('shadowBoundsCS', bounds);
        this.raster = !!mask;
        if (mask) {
            cdefines?.set('MESHLET_SHADOW_RASTER', '1');
            cincludes?.set('shadowMaskCS', mask);
        }
        if (bounds && !mask) {
            this.sphereReference = new Shader(device, {
                name: 'MeshletSphereReference',
                shaderLanguage: SHADERLANGUAGE_WGSL,
                cdefines: new Map(cdefines).set('MESHLET_SPHERE_REFERENCE', '1'),
                cincludes,
                cshader: meshletCullWGSL
            });
        }
        for (const [name, code] of Object.entries(SHADERS)) {
            this[name] = new Shader(device, {
                name: `Meshlet${name[0].toUpperCase()}${name.slice(1)}`,
                shaderLanguage: SHADERLANGUAGE_WGSL,
                cdefines: bounds && name === 'meshletCull' ? new Map(cdefines).set('MESHLET_SHADOW_BOUNDS', '1') : cdefines,
                cincludes,
                cshader: code
            });
        }

        // bound when no HZB is active (the shader always declares the binding)
        this.dummyHzb = new Texture(device, {
            name: 'MeshletHzbDummy', width: 1, height: 1, format: PIXELFORMAT_R32F, mipmaps: false
        });
    }

    /**
     * The shaders of the hybrid raster mode, compiled on first use, so the hardware path never
     * builds them: the cull variant that sends small clusters to the software work list
     * (MESHLET_SW_RASTER), the software raster's dispatch args and the rasterizer.
     *
     * @returns {{ cull: Shader, args: Shader, raster: Shader }} The shaders.
     */
    swShaders() {
        if (!this._sw) {
            const device = this.dummyHzb.device;
            const make = (name, cshader, cdefines) => new Shader(device, {
                name, shaderLanguage: SHADERLANGUAGE_WGSL, cshader, cdefines
            });
            this._sw = {
                cull: make('MeshletMeshletCullSw', meshletCullWGSL, new Map([['MESHLET_SW_RASTER', '1']])),
                args: make('MeshletSwRasterArgs', meshletSwRasterArgsWGSL),
                raster: make('MeshletSwRaster', meshletSwRasterWGSL)
            };
        }
        return this._sw;
    }

    destroy() {
        if (this._sw) {
            this._sw.cull.destroy();
            this._sw.args.destroy();
            this._sw.raster.destroy();
            this._sw = null;
        }
        for (const name of Object.keys(SHADERS)) {
            this[name]?.destroy();
            this[name] = null;
        }
        this.sphereReference?.destroy();
        this.sphereReference = null;
        this.dummyHzb?.destroy();
        this.dummyHzb = null;
    }
}

export { MeshletCullShaders };
