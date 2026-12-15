import {
    ADDRESS_CLAMP_TO_EDGE, FILTER_LINEAR, SEMANTIC_POSITION
} from '../../../../platform/graphics/constants.js';
import { RenderTarget } from '../../../../platform/graphics/render-target.js';
import { Texture } from '../../../../platform/graphics/texture.js';
import { RenderPassShaderQuad } from '../../../../scene/graphics/render-pass-shader-quad.js';
import { ShaderUtils } from '../../../../scene/shader-lib/shader-utils.js';
import wgslBlurPS from '../wgsl/blur-ps.js';

/**
 * @import { GraphicsDevice } from '../../../../platform/graphics/graphics-device.js'
 */

/**
 * A render pass blurring the scene along the velocity of its pixels, with the reconstruction filter
 * of McGuire et al. 2012, "A Reconstruction Filter for Plausible Motion Blur".
 *
 * @ignore
 */
class RenderPassMotionBlur extends RenderPassShaderQuad {
    /**
     * The texture the blurred scene is rendered to.
     *
     * @type {Texture}
     */
    blurTexture;

    /**
     * The scene to blur.
     *
     * @type {Texture|null}
     */
    sourceTexture = null;

    /**
     * The shutter, as a fraction of the frame interval. 0 renders the scene unblurred.
     *
     * @type {number}
     */
    shutter = 0;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {number} format - The format of the blurred scene.
     * @param {Texture} velocity - The velocity and linear depth of each pixel.
     * @param {Texture} neighbors - The longest velocity around each tile.
     */
    constructor(device, format, velocity, neighbors) {
        super(device);
        this._velocity = velocity;
        this._neighbors = neighbors;

        this.shader = ShaderUtils.createShader(device, {
            uniqueName: 'MotionBlurShader',
            attributes: { aPosition: SEMANTIC_POSITION },
            vertexChunk: 'quadVS',
            fragmentWGSL: wgslBlurPS
        });

        this.blurTexture = new Texture(device, {
            name: 'MotionBlur',
            width: 4,
            height: 4,
            format,
            mipmaps: false,
            minFilter: FILTER_LINEAR,
            magFilter: FILTER_LINEAR,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE
        });
        this.init(new RenderTarget({
            name: 'MotionBlur',
            colorBuffer: this.blurTexture,
            depth: false
        }));

        const { scope } = device;
        this._sourceTextureId = scope.resolve('sourceTexture');
        this._velocityId = scope.resolve('motionVelocity');
        this._neighborsId = scope.resolve('motionNeighbors');
        this._shutterId = scope.resolve('motionShutter');
    }

    destroy() {
        this.renderTarget?.destroyTextureBuffers();
        this.renderTarget?.destroy();
        this.renderTarget = null;
        this.sourceTexture = null;
        super.destroy();
    }

    /**
     * Sets the scene to blur, which the blurred scene is sized from.
     *
     * @param {Texture} texture - The texture.
     */
    setSourceTexture(texture) {
        this.sourceTexture = texture;
        this.resizeSource = texture;
    }

    execute() {
        this._sourceTextureId.setValue(this.sourceTexture);
        this._velocityId.setValue(this._velocity);
        this._neighborsId.setValue(this._neighbors);
        this._shutterId.setValue(this.shutter);
        super.execute();
    }
}

export { RenderPassMotionBlur };
