import { Color } from '../../../core/math/color.js';
import { math } from '../../../core/math/math.js';
import { Vec3 } from '../../../core/math/vec3.js';
import {
    ADDRESS_CLAMP_TO_EDGE, BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, BUFFERUSAGE_INDIRECT, FILTER_LINEAR,
    PIXELFORMAT_RGBA16F, SHADERLANGUAGE_WGSL
} from '../../../platform/graphics/constants.js';
import { Compute } from '../../../platform/graphics/compute.js';
import { Shader } from '../../../platform/graphics/shader.js';
import { StorageBuffer } from '../../../platform/graphics/storage-buffer.js';
import { Texture } from '../../../platform/graphics/texture.js';
import {
    LAYERID_SKYBOX, LIGHTFALLOFF_INVERSESQUARED, LIGHTTYPE_DIRECTIONAL, LIGHTTYPE_SPOT, PROJECTION_ORTHOGRAPHIC
} from '../../../scene/constants.js';
import {
    SC_ANGLES, SC_AROUND_RAYS, SC_CHANGED_FRAMES, SC_CHANGED_HISTORY, SC_CHANGED_PART, SC_DEBUG_NONE, SC_LIGHT_RAYS,
    SC_MAX_DIRECTIONAL, SC_MAX_PUNCTUAL, SC_PATCH_WORDS, SC_STILL_AGE, SC_STILL_FRAMES, SC_STILL_HISTORY,
    SC_SWITCH_FRAMES, SC_SWITCHED_PART, SC_UNSEEN_HISTORY
} from './constants.js';
import { SurfaceCacheLampProbe } from './surface-cache-lamp-probe.js';
import {
    allocatePassWGSL, aroundWGSL, defragmentWGSL, denoiseWGSL, denoiseWideWGSL, estimateWGSL, evictWGSL, filterWGSL, lightsWGSL,
    ringWGSL, screenWGSL, selectWGSL
} from './wgsl/surface-cache-wgsl.js';

/**
 * @import { CameraComponent } from '../../../framework/components/camera/component.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { Light } from '../../../scene/light.js'
 * @import { MeshInstance } from '../../../scene/mesh-instance.js'
 * @import { Scene } from '../../../scene/scene.js'
 * @import { SurfaceCacheMeshlets } from './surface-cache-meshlets.js'
 * @import { SurfaceCacheWorld } from './surface-cache-world.js'
 */

// the encodings of the environment atlas, as scDecodeSky knows them
const encodings = { linear: 0, srgb: 1, rgbm: 2, rgbp: 3, rgbe: 4 };

const MAX_DENOISE_STEPS = 4;

const _axis = new Vec3();
const _position = new Vec3();

/**
 * What the surfaces around a light bounce of it, about.
 *
 * @typedef {object} KnownLight
 * @property {Vec3} position - Where it is.
 * @property {Vec3} direction - The direction it shines in.
 * @property {number} spread - The distance up to which that light hardly falls off.
 * @property {number} amount - How much of it a surface at a distance of 1 receives.
 * @property {number} frame - The last frame it was in the scene.
 */
const _color = new Color();

/**
 * The GPU state of the surface cache, and the compute passes updating it each frame. See
 * SurfaceCacheGiEffect for the overview, and surface-cache-wgsl.js for the passes.
 *
 * @ignore
 */
class SurfaceCacheRenderer {
    /** @type {GraphicsDevice} */
    device;

    /** @type {Scene} */
    scene;

    /** @type {CameraComponent} */
    cameraComponent;

    /** @type {SurfaceCacheWorld} */
    world;

    /** @type {SurfaceCacheMeshlets} */
    meshlets;

    // settings, see SurfaceCacheGiEffect
    patchSize = 0.25;

    rays = 2;

    guiding = true;

    history = 128;

    maxAge = 120;

    maxRadiance = 32;

    bounce = 1;

    bounceAllocation = true;

    denoiseSteps = 1;

    /**
     * The light of the surfaces the camera sees, at a low resolution, as of the last update. See scScreen in the
     * shaders.
     *
     * @type {Texture}
     */
    screenTexture;

    buildBudget = 4;

    debugMode = SC_DEBUG_NONE;

    /** xyz = the camera position, w = the size of the finest cells. */
    grid = new Float32Array(4);

    /** The number of cells and cascades, the number of patches less one, and the frame. */
    gridSize = new Float32Array(4);

    /** The view the light was last gathered for, see scView in the shaders. */
    view = new Float32Array(16);

    /** The size of the view in low resolution pixels, see scLitSize in the shaders. */
    litSize = new Float32Array(4);

    /** @private */
    _frame = 0;

    /** @private */
    _screenSize = new Float32Array(4);

    /** @private */
    _evictParams = new Float32Array(4);

    /** @private */
    _estimateParams = new Float32Array(4);

    /** @private */
    _estimateLights = new Float32Array(4);

    /** @private */
    _directional = new Float32Array(SC_MAX_DIRECTIONAL * 8);

    /** @private */
    _punctual = new Float32Array(SC_MAX_PUNCTUAL * 16);

    /** @private */
    _punctualCount = new Float32Array(4);

    /** @private */
    _sky = new Float32Array(4);

    /** @private */
    _skyColor = new Float32Array(4);

    /**
     * How much the sky and the directional lights changed over the last frames, relative to their total. The others
     * change only a part of the scene, see SurfaceCacheChanges.
     *
     * @private
     */
    _lightChange = 0;

    /** @private */
    _lightState = new Float32Array(SC_MAX_DIRECTIONAL * 3 + 3);

    /** The frames to go for which the patches start over, as those lights changed at once. @private */
    _switchFrames = 0;

    /** The part of their light which did. @private */
    _switchedPart = 0;

    /** What the patches bounce of the other lights. @type {Map<Light, KnownLight>} @private */
    _knownLights = new Map();

    /** @private */
    _changedParams = new Float32Array(4);

    /** @type {Set<Light>} @private */
    _lights = new Set();

    /** @type {Set<MeshInstance>} @private */
    _meshInstances = new Set();

    /** @type {Shader[]} @private */
    _shaders = [];

    /** @type {Compute[]} @private */
    _computes = [];

    /** @type {Compute[]} @private */
    _dispatch = [];

    /** Whether the cache is to be emptied before the next frame. @private */
    _clear = true;

    /** The frames to go for which the light follows the instances traced, see SC_CHANGED_FRAMES. @private */
    _changedFrames = 0;

    /** The frames since the lights or what the rays see last changed. @private */
    _stillFrames = 0;

    /** The lights of the last frame, to tell whether they are the same. @private */
    _lastLights = new Float32Array(SC_MAX_DIRECTIONAL * 8 + 4 + 4 + 9);

    /** @type {Texture|null} @private */
    _lastAtlas = null;

    /** @private */
    _historyParams = new Float32Array(4);

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {Scene} scene - The scene.
     * @param {SurfaceCacheWorld} world - What the rays see of it, which outlives the renderer.
     * @param {SurfaceCacheMeshlets} meshlets - The meshlets of the scene.
     * @param {CameraComponent} cameraComponent - The camera.
     * @param {object} options - The sizes, which are fixed for the life of the renderer.
     * @param {number} options.resolution - The number of cells along each axis of a cascade, a power
     * of two.
     * @param {number} options.cascades - The number of cascades.
     * @param {number} options.maxPatches - The number of patches, a power of two.
     * @param {number} options.downsample - The size in pixels of the blocks lit by the cache.
     */
    constructor(device, scene, world, meshlets, cameraComponent, options) {
        this.device = device;
        this.scene = scene;
        this.world = world;
        this.meshlets = meshlets;
        this.cameraComponent = cameraComponent;
        this.downsample = options.downsample;
        this.lampProbe = new SurfaceCacheLampProbe(device, this.world);

        const { resolution, cascades, maxPatches } = options;
        this.gridSize[0] = resolution;
        this.gridSize[1] = cascades;
        this.gridSize[2] = maxPatches - 1;

        const storage = (words, usage = 0) => new StorageBuffer(device, words * 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST | usage);
        this.lookupBuffer = storage(resolution ** 3 * cascades * SC_ANGLES);
        this.patchBuffer = storage(maxPatches * SC_PATCH_WORDS);
        this.ringBuffer = storage(6);
        this._argumentBuffer = storage(6, BUFFERUSAGE_INDIRECT);
        this._selectedArgumentBuffer = storage(3, BUFFERUSAGE_INDIRECT);
        this._selectedBuffer = storage(maxPatches + 2);
        this._lightSampleBuffer = storage(SC_LIGHT_RAYS * 8);

        const texture = (name, arrayLength) => new Texture(device, {
            name,
            width: 1,
            height: 1,
            arrayLength,
            format: PIXELFORMAT_RGBA16F,
            mipmaps: false,
            storage: arrayLength > 0,
            minFilter: FILTER_LINEAR,
            magFilter: FILTER_LINEAR,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE
        });
        this._screenTextures = [texture('SurfaceCacheScreen0', 4), texture('SurfaceCacheScreen1', 4)];
        this.screenTexture = this._screenTextures[0];

        // stands in for the environment atlas when the scene has none
        this._blackTexture = texture('SurfaceCacheBlack', 0);

        this._createComputes();
    }

    destroy() {
        this.lampProbe.destroy();
        this._computes.forEach(compute => compute.destroy());
        this._shaders.forEach(shader => shader.destroy());
        this.lookupBuffer.destroy();
        this.patchBuffer.destroy();
        this.ringBuffer.destroy();
        this._argumentBuffer.destroy();
        this._selectedBuffer.destroy();
        this._selectedArgumentBuffer.destroy();
        this._lightSampleBuffer.destroy();
        this._screenTextures.forEach(texture => texture.destroy());
        this._blackTexture.destroy();
    }

    /**
     * The number of meshes the rays do not see yet, and of assets with meshlets.
     *
     * @type {number}
     */
    get pending() {
        return this.world.pending + this.meshlets.pending;
    }

    /** @private */
    _createComputes() {
        const { device } = this;
        const createShader = (name, cshader) => {
            const shader = new Shader(device, { name, shaderLanguage: SHADERLANGUAGE_WGSL, cshader });
            this._shaders.push(shader);
            return shader;
        };

        // a compute can be dispatched once a frame, so the passes which run more often need more
        const create = (name, source, count = 1) => {
            const shader = createShader(name, source);
            const computes = [];
            for (let i = 0; i < count; i++) {
                const compute = new Compute(device, shader, name);
                compute.setParameter('scGrid', this.grid);
                compute.setParameter('scGridSize', this.gridSize);
                compute.setParameter('scPatches', this.patchBuffer);
                compute.setParameter('scLookup', this.lookupBuffer);
                compute.setParameter('scRing', this.ringBuffer);
                compute.setParameter('scSelected', this._selectedBuffer);
                compute.setParameter('scView[0]', this.view);
                compute.setParameter('scScreenSize', this._screenSize);
                compute.setParameter('scLightSamples', this._lightSampleBuffer);
                computes.push(compute);
            }
            this._computes.push(...computes);
            return computes;
        };

        this._ringPasses = create('SurfaceCacheRing', ringWGSL, 3);
        this._ringPasses.forEach((compute, i) => {
            compute.setParameter('scArguments', this._argumentBuffer);
            compute.setParameter('scSelectedArguments', this._selectedArgumentBuffer);
            compute.setParameter('scRingPass', [i === 0 ? 1 : 0, 0, 0, 0]);
        });

        [this._evictPass] = create('SurfaceCacheEvict', evictWGSL);
        this._evictPass.setParameter('scEvict', this._evictParams);
        this._evictPass.setParameter('scChanged', this._changedParams);
        this._evictPass.setParameter('scChanges[0]', this.world.changes.data);

        [this._defragmentPass] = create('SurfaceCacheDefragment', defragmentWGSL);
        [this._allocatePass] = create('SurfaceCacheAllocate', allocatePassWGSL);

        [this._aroundPass] = create('SurfaceCacheAround', aroundWGSL);

        [this._selectPass] = create('SurfaceCacheSelect', selectWGSL);
        this._selectPass.setParameter('scSelectedArguments', this._selectedArgumentBuffer);

        [this._lightsPass] = create('SurfaceCacheLights', lightsWGSL);
        this._lightsPass.setParameter('scPunctual[0]', this._punctual);
        this._lightsPass.setParameter('scPunctualCount', this._punctualCount);

        [this._estimatePass] = create('SurfaceCacheEstimate', estimateWGSL);
        this._estimatePass.setParameter('scEstimate', this._estimateParams);
        this._estimatePass.setParameter('scEstimateLights', this._estimateLights);
        this._estimatePass.setParameter('scHistory', this._historyParams);
        this._selectPass.setParameter('scHistory', this._historyParams);
        this._estimatePass.setParameter('scDirectional[0]', this._directional);
        this._estimatePass.setParameter('scSky', this._sky);
        this._estimatePass.setParameter('scSkyColor', this._skyColor);

        [this._filterPass] = create('SurfaceCacheFilter', filterWGSL);
        this._filterPass.setParameter('scEstimate', this._estimateParams);
        [this._screenPass] = create('SurfaceCacheScreen', screenWGSL);

        const wide = create('SurfaceCacheDenoiseWide', denoiseWideWGSL, MAX_DENOISE_STEPS - 1);
        wide.forEach((compute, i) => compute.setParameter('scDenoise', [2 << i, 0, 0, 0]));
        this._denoisePasses = [...create('SurfaceCacheDenoise', denoiseWGSL), ...wide];
    }

    /**
     * Empties the cache, and forgets the scene.
     */
    reset() {
        this.world.reset();
        this.meshlets.reset();
        this._clear = true;
    }

    /**
     * Updates the cache for a frame, and gathers the light of the surfaces the camera sees.
     *
     * @param {Texture} depthTexture - The linear depth of the scene, or its reciprocal, as the camera sees
     * it from where it is now.
     * @param {boolean} reciprocal - True when the texture holds the reciprocal.
     */
    update(depthTexture, reciprocal) {
        if (this._clear) {
            this._clear = false;
            this._stillFrames = 0;
            this.lookupBuffer.clear();
            this.patchBuffer.clear();
            this.ringBuffer.clear();
            this._argumentBuffer.clear();
        }

        this._frame = (this._frame + 1) % 0x800000;
        this._collectScene();
        this._updateWorld();
        this._updateView(depthTexture, reciprocal);
        this._updateLights();
        this._updateSky();
        this._updateLightChange();
        this._updateChanged();
        this._updateStill();

        const { world, _dispatch: dispatch } = this;
        const [width, height] = [this._screenSize[1], this._screenSize[2]];
        dispatch.length = 0;

        // a housing is about what the patches do not resolve
        const reach = this.patchSize * 2;
        this.lampProbe.update(reach, dispatch);
        this._estimatePass.setParameter('scLampReach', reach);

        // make room in the ring
        const push = (compute, x, y) => {
            compute.setupDispatch(x, y);
            dispatch.push(compute);
        };
        const pushIndirect = (compute, slot, buffer = this._argumentBuffer) => {
            compute.setupIndirectDispatch(slot, buffer);
            dispatch.push(compute);
        };
        push(this._ringPasses[0], 1);
        this._evictParams[0] = this.maxAge;
        // what was out of demand when something changed no longer holds
        this._evictParams[1] = Math.min(this._stillFrames, SC_STILL_AGE);
        pushIndirect(this._evictPass, 0);
        pushIndirect(this._defragmentPass, 1);
        push(this._ringPasses[1], 1);

        // the patches the camera sees
        this._allocatePass.setParameter('scDepth', depthTexture);
        push(this._allocatePass, Math.ceil(width / 16), Math.ceil(height / 16));
        if (this.view[7] < 0.5) {
            // those it would see if it turned. An orthographic one has no point to look from
            world.bind(this._aroundPass);
            push(this._aroundPass, SC_AROUND_RAYS / 64);
        }
        push(this._ringPasses[2], 1);

        // their light
        pushIndirect(this._selectPass, 0);
        if (this._punctualCount[0] > 0) {
            world.bind(this._lightsPass);
            push(this._lightsPass, SC_LIGHT_RAYS / 64);
        }
        const estimate = this._estimateParams;
        estimate[0] = this.rays;
        this._updateHistory();
        estimate[2] = this.maxRadiance;
        estimate[3] = this.bounceAllocation ? 1 : 0;
        this._estimateLights[1] = this._punctualCount[0] > 0 ? 1 : 0;
        this._estimateLights[2] = this.bounce;
        this._estimateLights[3] = this.guiding ? 1 : 0;
        world.bind(this._estimatePass);
        pushIndirect(this._estimatePass, 0, this._selectedArgumentBuffer);
        pushIndirect(this._filterPass, 0);

        // the light of the pixels
        const [first, second] = this._screenTextures;
        this._screenPass.setParameter('scDepth', depthTexture);
        this._screenPass.setParameter('scScreenOut', first);
        push(this._screenPass, Math.ceil(width / 8), Math.ceil(height / 8));
        for (let i = 0; i < this.denoiseSteps; i++) {
            const denoise = this._denoisePasses[i];
            denoise.setParameter('scScreenIn', i & 1 ? second : first);
            denoise.setParameter('scScreenOut', i & 1 ? first : second);
            push(denoise, Math.ceil(width / 8), Math.ceil(height / 8));
        }

        // materials can read it only in the next frame, when the number of steps may be another one
        this.screenTexture = this.denoiseSteps & 1 ? second : first;

        this.device.computeDispatch(dispatch, 'SurfaceCache');
    }

    /**
     * Brings what the rays see up to date with the scene.
     *
     * @private
     */
    _updateWorld() {
        const { world, meshlets } = this;
        const deadline = performance.now() + this.buildBudget;
        meshlets.update(world, this.cameraComponent.entity.getPosition(), this.patchSize, this.reach, deadline);
        world.viewpoint = this.cameraComponent.entity.getPosition();
        world.update(this._meshInstances, meshlets, deadline);
        world.emissive[2] = meshlets.error;

        // The light of what stood in for the instances while they were loading is not worth keeping. Those which
        // come and go as the camera moves are few
        const changes = world.takeChanges();
        if (meshlets.selected && changes > SC_CHANGED_PART) {
            this._changedFrames = SC_CHANGED_FRAMES;
        } else if (this._changedFrames > 0) {
            this._changedFrames--;
        }
    }

    /**
     * How far the finest cascade reaches from the camera along each axis.
     *
     * @type {number}
     */
    get reach() {
        return (this.gridSize[0] / 2 - 1) * this.patchSize;
    }

    /**
     * The distance at which the light of the cache has made way for that of the environment, along each axis, or 0
     * when it just ends there. Only large scenes go on beyond the last cascade.
     *
     * @type {number}
     */
    get fadeDistance() {
        return this.meshlets.selected ? this.reach * 2 ** (this.gridSize[1] - 1) : 0;
    }

    /**
     * Collects the mesh instances and the lights of the layers the camera renders.
     *
     * @private
     */
    _collectScene() {
        const { _meshInstances: meshInstances, _lights: lights } = this;
        meshInstances.clear();
        lights.clear();
        for (const id of this.cameraComponent.layers) {
            const layer = this.scene.layers.getLayerById(id);
            if (!layer?.enabled || id === LAYERID_SKYBOX) continue;
            for (const meshInstance of layer.meshInstances) {
                meshInstances.add(meshInstance);
            }
            for (const light of /** @type {any} */ (layer)._lights) {
                if (light.enabled) lights.add(light);
            }
        }
    }

    /**
     * @param {Texture} depthTexture - The depth of the scene.
     * @param {boolean} reciprocal - True when the texture holds the reciprocal of the depth.
     * @private
     */
    _updateView(depthTexture, reciprocal) {
        const { camera, entity } = this.cameraComponent;
        const position = entity.getPosition();
        const { grid, gridSize, view, downsample } = this;
        grid[0] = position.x;
        grid[1] = position.y;
        grid[2] = position.z;
        grid[3] = this.patchSize;
        gridSize[3] = this._frame;

        const p = camera.projectionMatrix.data;
        const orthographic = camera.projection === PROJECTION_ORTHOGRAPHIC;
        const { forward, right, up } = entity;
        view[0] = position.x;
        view[1] = position.y;
        view[2] = position.z;
        view[3] = camera.farClip;
        view[4] = forward.x;
        view[5] = forward.y;
        view[6] = forward.z;
        view[7] = orthographic ? 1 : 0;
        view[8] = right.x / p[0];
        view[9] = right.y / p[0];
        view[10] = right.z / p[0];
        view[11] = orthographic ? -p[12] : p[8];
        view[12] = up.x / p[5];
        view[13] = up.y / p[5];
        view[14] = up.z / p[5];
        view[15] = orthographic ? -p[13] : p[9];

        const width = Math.ceil(depthTexture.width / downsample);
        const height = Math.ceil(depthTexture.height / downsample);
        this._screenSize[0] = downsample;
        this._screenSize[1] = width;
        this._screenSize[2] = height;
        this._screenSize[3] = reciprocal ? 1 : 0;
        this.litSize[0] = depthTexture.width / downsample;
        this.litSize[1] = depthTexture.height / downsample;
        this.litSize[2] = (Math.floor(downsample / 2) + 0.5) / downsample;
        for (const texture of this._screenTextures) {
            if (texture.width !== width || texture.height !== height) {
                texture.resize(width, height);
            }
        }
    }

    /** @private */
    _updateLights() {
        const { _directional: directional, _punctual: punctual } = this;
        let directionalCount = 0;
        let punctualCount = 0;
        for (const light of this._lights) {
            const color = light._colorLinear;
            const transform = light._node.getWorldTransform();

            // lights shine down their negative Y axis
            transform.getY(_axis).normalize();
            if (light._type === LIGHTTYPE_DIRECTIONAL) {
                if (directionalCount === SC_MAX_DIRECTIONAL) continue;
                const o = directionalCount++ * 8;
                directional[o] = _axis.x;
                directional[o + 1] = _axis.y;
                directional[o + 2] = _axis.z;
                directional.set(color, o + 4);
            } else {
                if (punctualCount === SC_MAX_PUNCTUAL) continue;
                const o = punctualCount++ * 16;
                const spot = light._type === LIGHTTYPE_SPOT;
                const { data } = transform;
                punctual[o] = data[12];
                punctual[o + 1] = data[13];
                punctual[o + 2] = data[14];
                punctual[o + 3] = light.attenuationEnd;
                punctual.set(color, o + 4);
                punctual[o + 7] = light._falloffMode === LIGHTFALLOFF_INVERSESQUARED ? 1 : 0;
                punctual[o + 8] = -_axis.x;
                punctual[o + 9] = -_axis.y;
                punctual[o + 10] = -_axis.z;
                punctual[o + 11] = spot ? light._outerConeAngleCos : -1;
                punctual[o + 12] = light._innerConeAngleCos;
                this._updatePunctualChange(light, punctual, o);
            }
        }
        this._estimateLights[0] = directionalCount;
        this._punctualCount[0] = punctualCount;

        for (const [light, known] of this._knownLights) {
            if (known.frame !== this._frame) {
                this.world.changes.addLight(known.position, known.spread, known.amount, true);
                this._knownLights.delete(light);
            }
        }
    }

    /**
     * Tells the patches how much of what the surfaces bounce of a light other than a directional one changed.
     *
     * @param {Light} light - The light.
     * @param {Float32Array} data - Holds it as the passes read it.
     * @param {number} o - Where.
     * @private
     */
    _updatePunctualChange(light, data, o) {
        const { changes } = this.world;
        let known = this._knownLights.get(light);
        if (!known) {
            known = { position: new Vec3(), direction: new Vec3(), spread: 0, amount: 0, frame: 0 };
            this._knownLights.set(light, known);
        }

        // Mostly from surfaces some way off, which reflect a part of it. Up to that distance it hardly falls off
        const range = data[o + 3];
        const spread = range * 0.3;
        const luminance = data[o + 4] * 0.2126 + data[o + 5] * 0.7152 + data[o + 6] * 0.0722;
        const amount = luminance * 0.1 * (data[o + 7] > 0.5 ? 16 : spread * spread);
        _position.set(data[o], data[o + 1], data[o + 2]);
        _axis.set(data[o + 8], data[o + 9], data[o + 10]);
        const change = Math.abs(amount - known.amount);
        if (change > 0) {
            changes.addLight(_position, spread, change, change > 0.5 * Math.max(amount, known.amount));
        }
        const turned = data[o + 11] > -1 ? _axis.distance(known.direction) : 0;
        const moved = Math.min(_position.distance(known.position) / Math.max(spread, 1e-3) + turned, 1);
        if (known.amount > 0) changes.addLight(_position, spread, moved * amount, false);
        known.position.copy(_position);
        known.direction.copy(_axis);
        known.spread = spread;
        known.amount = amount;
        known.frame = this._frame;
    }

    /**
     * Compares the sky and the directional lights to those of the last frame.
     *
     * @private
     */
    _updateLightChange() {
        const { _lightState: state, _directional: directional } = this;
        let change = 0;
        let total = 0;
        let index = 0;
        const add = (value) => {
            change += Math.abs(value - state[index]);
            total += Math.max(Math.abs(value), Math.abs(state[index]));
            state[index++] = value;
        };
        for (let i = 0; i < SC_MAX_DIRECTIONAL; i++) {
            const o = i * 8;
            const luminance = i < this._estimateLights[0] ? directional[o + 4] + directional[o + 5] + directional[o + 6] : 0;
            for (let axis = 0; axis < 3; axis++) {
                add(directional[o + axis] * luminance);
            }
        }
        for (let i = 0; i < 3; i++) {
            add(this._sky[0] ? this._sky[2] : this._skyColor[i]);
        }

        // Turned on or off, or another time of the day: the patches start over. When they change little by little, the
        // history gets shorter instead
        const part = total > 0 ? change / total : 0;
        if (part > SC_SWITCHED_PART) {
            this._switchFrames = SC_SWITCH_FRAMES;
            this._switchedPart = part;
            this._lightChange = 0;
        } else {
            if (this._switchFrames > 0) this._switchFrames--;
            this._lightChange = Math.max(this._lightChange * 0.93, part);
            if (this._lightChange < 1e-4) this._lightChange = 0;
        }
    }

    /**
     * Has the patches forget the light which changed.
     *
     * @private
     */
    _updateChanged() {
        const { changes } = this.world;
        changes.update(this.cameraComponent.entity.getPosition());
        this._changedParams[0] = this._switchFrames > 0 ? this._switchedPart : 0;
        this._changedParams[1] = changes.count;
    }

    /**
     * Counts the frames nothing changed for which the light of the whole scene depends on.
     *
     * @private
     */
    _updateStill() {
        const { scene, world, _lastLights: last } = this;
        let index = 0;
        let same = true;
        const compare = (values) => {
            for (let i = 0; i < values.length; i++) {
                same &&= last[index] === values[i];
                last[index++] = values[i];
            }
        };
        compare(this._directional);
        compare(this._sky);
        compare(this._skyColor);
        compare(scene._skyboxRotationMat3.data);
        same &&= this._lastAtlas === scene.envAtlas;
        this._lastAtlas = scene.envAtlas;

        // while the camera moves through a large scene, it always waits for some mesh far away
        const loading = world.pending > 0 && !this.meshlets.selected;
        const changes = world.touched || loading || this._changedFrames > 0 || this._switchFrames > 0 || this._lightChange > 0;
        world.touched = false;
        this._stillFrames = same && !changes ? this._stillFrames + 1 : 0;
    }

    /**
     * Updates how many times each patch traced rays its light is accumulated over.
     *
     * @private
     */
    _updateHistory() {
        const { _historyParams: params, _stillFrames: still } = this;

        // a short history while the lights change, for the cache to follow them
        const history = this._changedFrames > 0 ? Math.min(this.history, SC_CHANGED_HISTORY) : this.history;
        params[0] = math.lerp(history, Math.min(history, 8), Math.min(this._lightChange * 10, 1));
        params[1] = Math.min(params[0], SC_UNSEEN_HISTORY);
        params[2] = 0;
        params[3] = 64;
        if (still > SC_STILL_FRAMES) {
            // the light was still finding its way after the last change, so that part is forgotten
            params[0] = math.clamp(still / 3, history, history * SC_STILL_HISTORY);
            params[2] = 1;
            params[3] = 256;
        }
    }

    /** @private */
    _updateSky() {
        const { scene, _sky: sky } = this;
        const atlas = scene.envAtlas;
        sky[0] = atlas ? 1 : 0;
        sky[1] = atlas ? encodings[atlas.encoding] ?? 0 : 0;
        sky[2] = scene.physicalUnits ? scene.skyboxLuminance : scene.skyboxIntensity;
        _color.linear(scene.ambientLight);
        this._skyColor[0] = _color.r;
        this._skyColor[1] = _color.g;
        this._skyColor[2] = _color.b;
        this._estimatePass.setParameter('scSkyAtlas', atlas ?? this._blackTexture);
        this._estimatePass.setParameter('scSkyRotation', scene._skyboxRotationMat3.data);
    }
}

export { SurfaceCacheRenderer, MAX_DENOISE_STEPS };
