import { CameraFrameEffect } from '../../render-passes/camera-frame-effect.js';
import { FRAMERESOURCE_DEPTH } from '../../render-passes/constants.js';
import { ComputePassMotion } from './passes/compute-pass-motion.js';
import { RenderPassMotionBlur } from './passes/render-pass-motion-blur.js';
import { RenderPassObjectMotion } from './passes/render-pass-object-motion.js';

/**
 * @import { CameraFrameEffectContext, CameraFrameEffectPasses, CameraFrameEffectResources, CameraFrameEffectScene } from '../../render-passes/camera-frame-effect.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { StandardMaterial } from '../../../scene/materials/standard-material.js'
 */

/**
 * The motion blur effect, blurring the scene along the motion of each pixel over the exposure of
 * the frame, centered on the frame. The motion of the camera is reconstructed from the scene
 * depth, and the moving objects - the skinned mesh instances, and those whose transform changed -
 * are rendered with the motion pass to replace it with their own, so that an object the camera
 * follows stays sharp. Only mesh instances with a {@link StandardMaterial} render their motion.
 *
 * The effect resolves the scene after the temporal anti-aliasing, so that the other effects act on
 * the blurred scene. It requires compute shaders, and is only active on WebGPU.
 *
 * Every {@link CameraFrame} constructs and registers one, available as
 * {@link CameraFrame#motionBlur}.
 *
 * @category Graphics
 */
class MotionBlurEffect extends CameraFrameEffect {
    /**
     * Whether the motion blur is enabled. Defaults to false.
     *
     * @type {boolean}
     */
    enabled = false;

    /**
     * The exposure as a fraction of the time between frames, 0-2 range. 0 disables the effect.
     * Defaults to 1.
     *
     * @type {number}
     */
    shutter = 1;

    /**
     * Frames longer than this, in seconds, are rendered without blur, as the motion over them
     * would turn into long streaks, for example on a hitch. Defaults to 0.1.
     *
     * @type {number}
     */
    maxFrameTime = 0.1;

    /**
     * @type {RenderPassObjectMotion|null}
     * @private
     */
    _objectMotionPass = null;

    /**
     * @type {ComputePassMotion|null}
     * @private
     */
    _motionPass = null;

    /**
     * @type {RenderPassMotionBlur|null}
     * @private
     */
    _blurPass = null;

    /**
     * Whether the next frame renders without blur.
     *
     * @private
     */
    _cut = true;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     */
    constructor(device) {
        super(device, 'motionBlur', {
            requires: [FRAMERESOURCE_DEPTH]
        });
    }

    /**
     * Gets whether the effect contributes to the frame. A zero shutter disables it, as does a
     * device without compute shaders.
     *
     * @type {boolean}
     */
    get active() {
        return this.enabled && this.shutter > 0 && this.device.supportsCompute;
    }

    /**
     * Renders the next frame without blur, and restarts the motion of the objects from it. Call it
     * when the camera or the scene jumps, for example when the camera teleports or cuts to another
     * view, as the motion from the previous frame would otherwise blur the whole frame.
     */
    cutHistory() {
        this._cut = true;
        this._objectMotionPass?.reset();
    }

    /**
     * @param {CameraFrameEffectResources} resources - The frame resources the effect requires.
     * @param {CameraFrameEffectPasses} passes - The arrays to add the passes to, per stage.
     * @ignore
     */
    createPasses(resources, passes) {
        const { cameraFrame, device } = this;
        const camera = cameraFrame.cameraComponent.camera;

        this._objectMotionPass = new RenderPassObjectMotion(cameraFrame);
        this._motionPass = new ComputePassMotion(device, camera, resources.depth, this._objectMotionPass.motionTexture);
        this._blurPass = new RenderPassMotionBlur(device, cameraFrame.hdrFormat, this._motionPass.velocityTexture, this._motionPass.neighborTexture);
        passes.resolve.push(this._objectMotionPass, this._motionPass, this._blurPass);
        this._cut = true;
    }

    /**
     * @ignore
     */
    destroyPasses() {
        this._objectMotionPass?.destroy();
        this._objectMotionPass = null;
        this._motionPass?.destroy();
        this._motionPass = null;
        this._blurPass?.destroy();
        this._blurPass = null;
    }

    /**
     * @param {CameraFrameEffectScene} scene - The scene being resolved.
     * @ignore
     */
    resolveScene(scene) {
        const pass = this._blurPass;
        pass.setSourceTexture(scene.texture);
        scene.texture = pass.blurTexture;

        this._objectMotionPass.resize(scene.width, scene.height);
        this._motionPass.setSize(scene.width, scene.height);
    }

    /**
     * @param {CameraFrameEffectContext} frame - The values of this frame.
     * @ignore
     */
    frameUpdate(frame) {
        const { dt } = frame;
        const expose = !this._cut && dt > 0 && dt < this.maxFrameTime;
        this._blurPass.shutter = expose ? this.shutter : 0;
        this._cut = false;
    }
}

export { MotionBlurEffect };
