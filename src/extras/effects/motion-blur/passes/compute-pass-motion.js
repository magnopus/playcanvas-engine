import { PIXELFORMAT_RGBA16F, SHADERLANGUAGE_WGSL } from '../../../../platform/graphics/constants.js';
import { Compute } from '../../../../platform/graphics/compute.js';
import { ComputePass } from '../../../../platform/graphics/compute-pass.js';
import { Shader } from '../../../../platform/graphics/shader.js';
import { Texture } from '../../../../platform/graphics/texture.js';
import wgslVelocityCS from '../wgsl/velocity-cs.js';
import wgslNeighborCS from '../wgsl/neighbor-cs.js';

/**
 * @import { Camera } from '../../../../scene/camera.js'
 * @import { CameraFrameEffectDepth } from '../../../render-passes/camera-frame-effect.js'
 * @import { GraphicsDevice } from '../../../../platform/graphics/graphics-device.js'
 */

// the size of the tiles the velocities are reduced over, which the blur shader matches
const TILE_SIZE = 16;

/**
 * A compute pass evaluating the velocity of each pixel of the scene, and the longest velocities
 * around each tile of the scene, which bound how far the blur gathers.
 *
 * @ignore
 */
class ComputePassMotion extends ComputePass {
    /**
     * The velocity in pixels and the linear depth of each pixel.
     *
     * @type {Texture}
     */
    velocityTexture;

    /**
     * The longest velocity of each tile.
     *
     * @type {Texture}
     */
    tileTexture;

    /**
     * The longest velocity of the tiles around each tile.
     *
     * @type {Texture}
     */
    neighborTexture;

    /**
     * @type {Camera}
     * @private
     */
    _camera;

    /** @private */
    _planes = new Float32Array(4);

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {Camera} camera - The camera, whose motion is reconstructed.
     * @param {CameraFrameEffectDepth} depth - The scene depth.
     * @param {Texture} objectMotion - The motion of the moving objects.
     */
    constructor(device, camera, depth, objectMotion) {
        super(device);
        this.name = 'MotionBlurVelocity';
        this._camera = camera;

        const createTexture = name => new Texture(device, {
            name,
            width: 1,
            height: 1,
            format: PIXELFORMAT_RGBA16F,
            mipmaps: false,
            storage: true
        });
        this.velocityTexture = createTexture('MotionBlurVelocity');
        this.tileTexture = createTexture('MotionBlurTileMax');
        this.neighborTexture = createTexture('MotionBlurNeighborMax');

        const createCompute = (name, cshader, cdefines) => {
            const shader = new Shader(device, { name, cshader, cdefines, shaderLanguage: SHADERLANGUAGE_WGSL });
            const compute = new Compute(device, shader, name);
            this.computes.push(compute);
            return compute;
        };

        const velocity = createCompute(`MotionBlurVelocity-${depth.key}`, wgslVelocityCS, depth.defines);
        velocity.setParameter('motionDepth', depth.texture);
        velocity.setParameter('objectMotion', objectMotion);
        velocity.setParameter('motionOutput', this.velocityTexture);
        velocity.setParameter('tileOutput', this.tileTexture);

        // the camera updates both in place every frame
        velocity.setParameter('motionProjection', camera._reprojection.data);
        velocity.setParameter('motionJitter', camera._jitters);
        velocity.setParameter('motionPlanes', this._planes);

        const neighbors = createCompute('MotionBlurNeighborMax', wgslNeighborCS);
        neighbors.setParameter('tileInput', this.tileTexture);
        neighbors.setParameter('neighborOutput', this.neighborTexture);
    }

    destroy() {
        this.computes.forEach(compute => compute.shader?.destroy());
        this.computes.length = 0;
        this.velocityTexture.destroy();
        this.tileTexture.destroy();
        this.neighborTexture.destroy();
        super.destroy();
    }

    /**
     * @param {number} width - The width of the scene.
     * @param {number} height - The height of the scene.
     */
    setSize(width, height) {
        const tilesX = Math.ceil(width / TILE_SIZE);
        const tilesY = Math.ceil(height / TILE_SIZE);
        this._camera.fillShaderParams(this._planes);
        this.velocityTexture.resize(width, height);
        this.tileTexture.resize(tilesX, tilesY);
        this.neighborTexture.resize(tilesX, tilesY);
        this.computes[0].setupDispatchThreads(width, height);
        this.computes[1].setupDispatchThreads(tilesX, tilesY);
    }
}

export { ComputePassMotion };
