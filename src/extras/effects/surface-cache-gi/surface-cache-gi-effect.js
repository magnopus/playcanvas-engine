import { Debug } from '../../../core/debug.js';
import { math } from '../../../core/math/math.js';
import { SHADERLANGUAGE_WGSL } from '../../../platform/graphics/constants.js';
import { ShaderChunks } from '../../../scene/shader-lib/shader-chunks.js';
import { CameraFrameEffect } from '../../render-passes/camera-frame-effect.js';
import { FRAMERESOURCE_PREPASSDEPTH, FRAMERESOURCE_SCENETARGET } from '../../render-passes/constants.js';
import {
    SC_DEBUG_ALBEDO, SC_DEBUG_CASCADES, SC_DEBUG_HISTORY, SC_DEBUG_IRRADIANCE, SC_DEBUG_NONE, SC_DEBUG_PATCHES,
    SC_DEBUG_SCREEN, SC_MAX_CASCADES
} from './constants.js';
import { FramePassSurfaceCache, RenderPassSurfaceCacheDebug } from './passes.js';
import { MAX_DENOISE_STEPS, SurfaceCacheRenderer } from './surface-cache-renderer.js';
import { litGiWGSL } from './wgsl/surface-cache-wgsl.js';

/**
 * @import { CameraFrameEffectDepth, CameraFrameEffectPasses, CameraFrameEffectResources } from '../../render-passes/camera-frame-effect.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 */

const debugModes = {
    none: SC_DEBUG_NONE,
    patches: SC_DEBUG_PATCHES,
    irradiance: SC_DEBUG_IRRADIANCE,
    screen: SC_DEBUG_SCREEN,
    albedo: SC_DEBUG_ALBEDO,
    cascades: SC_DEBUG_CASCADES,
    history: SC_DEBUG_HISTORY
};

/**
 * Real-time diffuse global illumination for a {@link CameraFrame}, from a cache of the light on the
 * surfaces of the scene. Lights, materials and rigid geometry can change at any time, and nothing
 * is baked. WebGPU only.
 *
 * It follows Unity's Surface Cache GI (Rasmus, 2026):
 *
 * - The surfaces the camera sees are divided into patches, by a world space grid finer near the
 * camera, and by the direction they face. A lookup table maps each cell and direction to a patch.
 * - Each frame, a few rays from each patch gather the light around it: of the sky, of the directional
 * lights the surfaces they hit bounce, and of emissive surfaces, which are also sampled explicitly.
 * Rays from the omni and spot lights find the surfaces those light, however small. The hit surfaces
 * also bounce the light the cache holds for them, which adds a bounce every frame. The rays traverse
 * a bounding volume hierarchy of the scene in compute shaders.
 * - The light of a patch, as spherical harmonics, is accumulated over the frames, and blended with that
 * of its neighbors.
 * - The patches around each pixel are gathered at a low resolution, denoised, and interpolated by the
 * lit materials, which evaluate them with their own normals.
 *
 * The rays are traced per patch, not per pixel, so their cost depends little on the resolution.
 *
 * The result replaces the ambient light of the lit materials, and the reflections of the rough ones. The
 * reflections of the environment on the others are dimmed where its light does not reach. The effect
 * renders a depth prepass. Occlusion smaller than the patches is best left to {@link SsaoEffect}.
 *
 * The surfaces bounce the light their specular layer reflects as well, spread like the diffuse light,
 * unless a map colors that layer.
 *
 * Limitations: skinned, morphed, hardware instanced and transparent meshes do not occlude or bounce
 * light. They receive the light of the surfaces around them on the screen. Light can leak along a
 * plane, such as a floor under a thin wall. A new mesh takes part once its hierarchy is built, see
 * {@link SurfaceCacheGiEffect#pending}. One camera should use the effect at a time.
 *
 * @example
 * const gi = new SurfaceCacheGiEffect(app.graphicsDevice);
 * cameraFrame.addEffect(gi);
 * cameraFrame.update();
 * @category Graphics
 */
class SurfaceCacheGiEffect extends CameraFrameEffect {
    /**
     * Multiplier of the indirect light. Defaults to 1.
     *
     * @type {number}
     */
    intensity = 1;

    /**
     * Multiplier of the light the surfaces bounce on from other surfaces, which scales the second and
     * later bounces. Defaults to 1.
     *
     * @type {number}
     */
    bounce = 1;

    /**
     * Whether patches are also created where the rays hit surfaces the camera does not see, so that
     * those bounce light more than once. Rooms are brighter with it, at the cost of more patches.
     * Defaults to true.
     *
     * @type {boolean}
     */
    bounceAllocation = true;

    /**
     * How much the reflections follow the indirect light, 0-1. Rough surfaces then reflect the indirect
     * light itself, and smooth ones the environment, dimmed where the indirect light is darker than the
     * ambient light of the environment. Defaults to 1.
     *
     * @type {number}
     */
    reflectionOcclusion = 1;

    /**
     * The size of the patches near the camera, in world units. It doubles with each cascade.
     * Defaults to 0.25.
     *
     * @type {number}
     */
    patchSize = 0.25;

    /**
     * The number of patches along each axis of a cascade, rounded to a power of two, 16-128. Higher
     * values keep the patches small further from the camera. The lookup table takes 64 bytes for each
     * cell, so 16 MB for each cascade with the default of 64.
     *
     * @type {number}
     */
    resolution = 64;

    /**
     * The number of cascades, 1-8. The finest cascade spans the resolution times the patch size, and
     * each further one twice as much. Surfaces beyond the last cascade keep the ambient light of the
     * scene. Defaults to 5, which reaches 128 units from the camera with the other defaults.
     *
     * @type {number}
     */
    cascades = 5;

    /**
     * The most patches, rounded to a power of two. Each takes 144 bytes. Defaults to 65536.
     *
     * @type {number}
     */
    maxPatches = 65536;

    /**
     * The number of rays over the hemisphere a patch traces when it is updated, 1-256, next to the few
     * it traces to the lights. New patches are updated every frame. Settled ones take turns: every second
     * frame those the camera sees, and every eighth the others. Higher values make the light smoother
     * and follow changes sooner, but the cost of the effect is mostly that of the rays. Defaults to 2.
     *
     * @type {number}
     */
    rays = 2;

    /**
     * The number of frames the light of a patch is accumulated over, while it does not change. Higher
     * values are smoother. Defaults to 128.
     *
     * @type {number}
     */
    history = 128;

    /**
     * The number of frames a patch stays after it was last in demand. Defaults to 120.
     *
     * @type {number}
     */
    maxAge = 120;

    /**
     * The largest luminance of the light a ray over the hemisphere brings, which limits fireflies. The light
     * of the lights and the emissive surfaces themselves is not limited, only what other surfaces reflect of
     * it. When those are brighter than this, a part of the light is lost, while higher values make it
     * noisier. Defaults to 32.
     *
     * @type {number}
     */
    maxRadiance = 32;

    /**
     * The size in pixels of the blocks the light of the cache is gathered for. Defaults to 2.
     *
     * @type {number}
     */
    downsample = 2;

    /**
     * The number of passes of the denoiser of the screen, 0-4. The first removes the noise which gathering
     * the light adds, and each further one doubles its reach. Defaults to 1.
     *
     * @type {number}
     */
    denoiseSteps = 1;

    /**
     * The time spent each frame on preparing new meshes for ray tracing, in milliseconds. Defaults to 4.
     *
     * @type {number}
     */
    buildBudget = 4;

    /**
     * The debug view rendered over the scene: `'none'`, `'patches'` (the patches, and the patch buffer
     * at the bottom), `'irradiance'` (the light of each patch, before it is filtered), `'screen'` (the
     * light the lit materials interpolate), `'albedo'` (the scene as the rays see it), `'cascades'`, or
     * `'history'` (green where the light has settled). Defaults to `'none'`.
     *
     * @type {'none'|'patches'|'irradiance'|'screen'|'albedo'|'cascades'|'history'}
     */
    debugMode = 'none';

    /**
     * @type {SurfaceCacheRenderer|null}
     * @private
     */
    _renderer = null;

    /**
     * @type {FramePassSurfaceCache|null}
     * @private
     */
    _updatePass = null;

    /**
     * @type {RenderPassSurfaceCacheDebug|null}
     * @private
     */
    _debugPass = null;

    /** @private */
    _litParams = new Float32Array(4);

    /**
     * @param {GraphicsDevice} device - The graphics device.
     */
    constructor(device) {
        super(device, 'surfaceCacheGi', {
            requires: [FRAMERESOURCE_PREPASSDEPTH, FRAMERESOURCE_SCENETARGET]
        });
    }

    /**
     * Gets whether the effect contributes to the frame: when enabled, on WebGPU.
     *
     * @type {boolean}
     */
    get active() {
        if (this.enabled && !this.device.isWebGPU) {
            Debug.warnOnce('SurfaceCacheGiEffect requires WebGPU, and has no effect.');
        }
        return this.enabled && this.device.isWebGPU;
    }

    /**
     * Gets the number of meshes not prepared for ray tracing yet.
     *
     * @type {number}
     */
    get pending() {
        return this._renderer?.world.pending ?? 0;
    }

    /**
     * Forgets the scene and its light, which then build up again. Call it after changing the vertices
     * of a mesh or the content of a texture, or replacing the whole scene.
     */
    reset() {
        this._renderer?.reset();
    }

    /**
     * @returns {string} The key.
     * @ignore
     */
    buildKey() {
        return JSON.stringify(this._sizes());
    }

    /**
     * The settings which size the resources, within their ranges.
     *
     * @returns {{ resolution: number, cascades: number, maxPatches: number, downsample: number }} The
     * sizes.
     * @private
     */
    _sizes() {
        const power = (value, min, max) => 2 ** math.clamp(Math.round(Math.log2(Math.max(value, 1))), min, max);
        return {
            resolution: power(this.resolution, 4, 7),
            cascades: math.clamp(Math.round(this.cascades), 1, SC_MAX_CASCADES),
            maxPatches: power(this.maxPatches, 10, 18),
            downsample: math.clamp(Math.round(this.downsample), 1, 8)
        };
    }

    /**
     * @param {CameraFrameEffectResources} resources - The frame resources the effect requires.
     * @param {CameraFrameEffectPasses} passes - The arrays to add the passes to, per stage.
     * @ignore
     */
    createPasses(resources, passes) {
        const { device } = this;
        const { app, cameraComponent } = this.cameraFrame;
        const { texture } = /** @type {CameraFrameEffectDepth} */ (resources.prepassDepth);

        ShaderChunks.get(device, SHADERLANGUAGE_WGSL).set('litGiPS', litGiWGSL);

        const renderer = new SurfaceCacheRenderer(device, app.scene, cameraComponent, this._sizes());
        this._renderer = renderer;

        this._updatePass = new FramePassSurfaceCache(device, renderer, texture, () => this._bind());
        passes.preScene.push(this._updatePass);

        this._debugPass = new RenderPassSurfaceCacheDebug(device, renderer, texture);
        this._debugPass.init(resources.sceneTarget);
        this._debugPass.depthStencilOps.clearDepth = false;
        passes.postOpaque.push(this._debugPass);

        cameraComponent.shaderParams.giEnabled = true;
        this._bind();
    }

    /**
     * @ignore
     */
    destroyPasses() {
        if (!this._renderer) return;
        this._renderer.cameraComponent.shaderParams.giEnabled = false;
        this._renderer.destroy();
        this._renderer = null;
        this._updatePass.destroy();
        this._updatePass = null;
        this._debugPass.destroy();
        this._debugPass = null;
    }

    /**
     * Binds the light of the cache for the lit shaders.
     *
     * @private
     */
    _bind() {
        const { scope } = this.device;
        scope.resolve('scLit').setValue(this._litParams);
        scope.resolve('scView[0]').setValue(this._renderer.view);
        scope.resolve('scScreen').setValue(this._renderer.screenTexture);
    }

    update() {
        const renderer = this._renderer;
        if (!renderer) return;

        this._litParams[0] = renderer.downsample;
        this._litParams[1] = Math.max(this.intensity, 0);
        this._litParams[2] = math.clamp(this.reflectionOcclusion, 0, 1);

        renderer.bounce = Math.max(this.bounce, 0);
        renderer.bounceAllocation = this.bounceAllocation;
        renderer.patchSize = Math.max(this.patchSize, 0.001);
        renderer.rays = math.clamp(Math.round(this.rays), 1, 256);
        renderer.history = Math.max(this.history, 1);
        renderer.maxAge = Math.max(this.maxAge, 1);
        renderer.maxRadiance = Math.max(this.maxRadiance, 0.001);
        renderer.denoiseSteps = math.clamp(Math.round(this.denoiseSteps), 0, MAX_DENOISE_STEPS);
        renderer.buildBudget = Math.max(this.buildBudget, 0);
        renderer.debugMode = debugModes[this.debugMode] ?? SC_DEBUG_NONE;
        this._debugPass.enabled = renderer.debugMode !== SC_DEBUG_NONE;
    }
}

export { SurfaceCacheGiEffect };
