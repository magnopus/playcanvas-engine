import { SEMANTIC_POSITION, SHADERLANGUAGE_WGSL } from '../../../platform/graphics/constants.js';
import { FramePass } from '../../../platform/graphics/frame-pass.js';
import { RenderPassShaderQuad } from '../../../scene/graphics/render-pass-shader-quad.js';
import { ShaderChunks } from '../../../scene/shader-lib/shader-chunks.js';
import { ShaderUtils } from '../../../scene/shader-lib/shader-utils.js';
import { debugVertexWGSL, debugWGSL } from './wgsl/surface-cache-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { SurfaceCacheRenderer } from './surface-cache-renderer.js'
 * @import { Texture } from '../../../platform/graphics/texture.js'
 */

/**
 * Updates the surface cache.
 *
 * @ignore
 */
class FramePassSurfaceCache extends FramePass {
    name = 'FramePassSurfaceCache';

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {SurfaceCacheRenderer} renderer - The surface cache.
     * @param {Texture} depthTexture - The linear depth of the scene, or its reciprocal.
     * @param {boolean} reciprocal - True when the texture holds the reciprocal.
     */
    constructor(device, renderer, depthTexture, reciprocal) {
        super(device);
        this.renderer = renderer;
        this.depthTexture = depthTexture;
        this.reciprocal = reciprocal;
    }

    execute() {
        this.renderer.update(this.depthTexture, this.reciprocal);
    }
}

/**
 * Renders a debug view of the surface cache over the scene.
 *
 * @ignore
 */
class RenderPassSurfaceCacheDebug extends RenderPassShaderQuad {
    name = 'RenderPassSurfaceCacheDebug';

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {SurfaceCacheRenderer} renderer - The surface cache.
     */
    constructor(device, renderer) {
        super(device);
        this.renderer = renderer;
        this.params = new Float32Array(4);

        const chunks = ShaderChunks.get(device, SHADERLANGUAGE_WGSL);
        chunks.set('surfaceCacheDebugVS', debugVertexWGSL);
        chunks.set('surfaceCacheDebugPS', debugWGSL);
        this.shader = ShaderUtils.createShader(device, {
            uniqueName: 'SurfaceCacheDebugShader',
            attributes: { aPosition: SEMANTIC_POSITION },
            vertexChunk: 'surfaceCacheDebugVS',
            fragmentChunk: 'surfaceCacheDebugPS'
        });
    }

    execute() {
        const { renderer, params } = this;
        const { scope } = this.device;
        params[0] = renderer.debugMode;
        params[1] = this.renderTarget.width;
        params[2] = this.renderTarget.height;
        renderer.world.bindGlobal();
        scope.resolve('scDebug').setValue(params);
        scope.resolve('scGrid').setValue(renderer.grid);
        scope.resolve('scGridSize').setValue(renderer.gridSize);
        scope.resolve('scPatches').setValue(renderer.patchBuffer);
        scope.resolve('scLookup').setValue(renderer.lookupBuffer);
        scope.resolve('scRing').setValue(renderer.ringBuffer);
        super.execute();
    }
}

export { FramePassSurfaceCache, RenderPassSurfaceCacheDebug };
