import { Color } from '../../../core/math/color.js';
import { math } from '../../../core/math/math.js';
import { Vec3 } from '../../../core/math/vec3.js';
import {
    ADDRESS_CLAMP_TO_EDGE, BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, BUFFERUSAGE_INDIRECT, FILTER_NEAREST,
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
    SC_ANGLES, SC_DEBUG_NONE, SC_LIGHT_RAYS, SC_MAX_DIRECTIONAL, SC_MAX_PUNCTUAL, SC_PATCH_WORDS
} from './constants.js';
import { SurfaceCacheLampProbe } from './surface-cache-lamp-probe.js';
import { SurfaceCacheWorld } from './surface-cache-world.js';
import {
    allocatePassWGSL, defragmentWGSL, denoiseWGSL, denoiseWideWGSL, estimateWGSL, evictWGSL, filterWGSL, lightsWGSL,
    ringWGSL, screenWGSL, selectWGSL
} from './wgsl/surface-cache-wgsl.js';

/**
 * @import { CameraComponent } from '../../../framework/components/camera/component.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { Light } from '../../../scene/light.js'
 * @import { MeshInstance } from '../../../scene/mesh-instance.js'
 * @import { Scene } from '../../../scene/scene.js'
 */

// the encodings of the environment atlas, as scDecodeSky knows them
const encodings = { linear: 0, srgb: 1, rgbm: 2, rgbp: 3, rgbe: 4 };

const MAX_DENOISE_STEPS = 4;

const _axis = new Vec3();
const _color = new Color();
const _lamps = { change: 0, total: 0 };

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

    // settings, see SurfaceCacheGiEffect
    patchSize = 0.25;

    rays = 2;

    history = 128;

    maxAge = 120;

    maxRadiance = 32;

    bounce = 1;

    bounceAllocation = true;

    denoiseSteps = 1;

    buildBudget = 4;

    debugMode = SC_DEBUG_NONE;

    /** xyz = the camera position, w = the size of the finest cells. */
    grid = new Float32Array(4);

    /** The number of cells and cascades, the number of patches less one, and the frame. */
    gridSize = new Float32Array(4);

    /** The view of the camera, see scView in the shaders. */
    view = new Float32Array(16);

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
     * How much the lights changed over the last frames, relative to their total. Movement counts for
     * the directional lights only, as others change only a part of the scene.
     *
     * @private
     */
    _lightChange = 0;

    /** @private */
    _lightState = new Float32Array(SC_MAX_DIRECTIONAL * 3 + SC_MAX_PUNCTUAL * 3 + 3);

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

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {Scene} scene - The scene.
     * @param {CameraComponent} cameraComponent - The camera.
     * @param {object} options - The sizes, which are fixed for the life of the renderer.
     * @param {number} options.resolution - The number of cells along each axis of a cascade, a power
     * of two.
     * @param {number} options.cascades - The number of cascades.
     * @param {number} options.maxPatches - The number of patches, a power of two.
     * @param {number} options.downsample - The size in pixels of the blocks lit by the cache.
     */
    constructor(device, scene, cameraComponent, options) {
        this.device = device;
        this.scene = scene;
        this.cameraComponent = cameraComponent;
        this.downsample = options.downsample;
        this.world = new SurfaceCacheWorld(device);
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
        this._selectedBuffer = storage(maxPatches + 1);
        this._lightSampleBuffer = storage(SC_LIGHT_RAYS * 8);

        const texture = (name, arrayLength) => new Texture(device, {
            name,
            width: 1,
            height: 1,
            arrayLength,
            format: PIXELFORMAT_RGBA16F,
            mipmaps: false,
            storage: arrayLength > 0,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE
        });
        this._screenTextures = [texture('SurfaceCacheScreen0', 4), texture('SurfaceCacheScreen1', 4)];

        // stands in for the environment atlas when the scene has none
        this._blackTexture = texture('SurfaceCacheBlack', 0);

        this._createComputes();
    }

    destroy() {
        this.lampProbe.destroy();
        this.world.destroy();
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
     * The light of the surfaces the camera sees, at a low resolution, see scScreen in the shaders.
     *
     * @type {Texture}
     */
    get screenTexture() {
        return this._screenTextures[this.denoiseSteps & 1];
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

        [this._defragmentPass] = create('SurfaceCacheDefragment', defragmentWGSL);
        [this._allocatePass] = create('SurfaceCacheAllocate', allocatePassWGSL);

        [this._selectPass] = create('SurfaceCacheSelect', selectWGSL);
        this._selectPass.setParameter('scSelectedArguments', this._selectedArgumentBuffer);

        [this._lightsPass] = create('SurfaceCacheLights', lightsWGSL);
        this._lightsPass.setParameter('scPunctual[0]', this._punctual);
        this._lightsPass.setParameter('scPunctualCount', this._punctualCount);

        [this._estimatePass] = create('SurfaceCacheEstimate', estimateWGSL);
        this._estimatePass.setParameter('scEstimate', this._estimateParams);
        this._estimatePass.setParameter('scEstimateLights', this._estimateLights);
        this._estimatePass.setParameter('scDirectional[0]', this._directional);
        this._estimatePass.setParameter('scSky', this._sky);
        this._estimatePass.setParameter('scSkyColor', this._skyColor);

        [this._filterPass] = create('SurfaceCacheFilter', filterWGSL);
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
        this._clear = true;
    }

    /**
     * Updates the cache for a frame, and binds the light of the surfaces the camera sees for the lit
     * shaders.
     *
     * @param {Texture} depthTexture - The linear depth of the prepass.
     */
    update(depthTexture) {
        if (this._clear) {
            this._clear = false;
            this.lookupBuffer.clear();
            this.patchBuffer.clear();
            this.ringBuffer.clear();
            this._argumentBuffer.clear();
        }

        this._frame = (this._frame + 1) % 0x800000;
        this._collectScene();
        this.world.update(this._meshInstances, this.buildBudget);
        this._updateView(depthTexture);
        this._updateLights();
        this._updateSky();
        this._updateLightChange();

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
        pushIndirect(this._evictPass, 0);
        pushIndirect(this._defragmentPass, 1);
        push(this._ringPasses[1], 1);

        // the patches the camera sees
        this._allocatePass.setParameter('scDepth', depthTexture);
        push(this._allocatePass, Math.ceil(width / 16), Math.ceil(height / 16));
        push(this._ringPasses[2], 1);

        // their light
        pushIndirect(this._selectPass, 0);
        if (this._punctualCount[0] > 0) {
            world.bind(this._lightsPass);
            push(this._lightsPass, SC_LIGHT_RAYS / 64);
        }
        const estimate = this._estimateParams;
        estimate[0] = this.rays;
        // a short history while the lights change, for the cache to follow them
        estimate[1] = math.lerp(this.history, Math.min(this.history, 8), Math.min(this._lightChange * 10, 1));
        estimate[2] = this.maxRadiance;
        estimate[3] = this.bounceAllocation ? 1 : 0;
        this._estimateLights[1] = this._punctualCount[0] > 0 ? 1 : 0;
        this._estimateLights[2] = this.bounce;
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

        this.device.computeDispatch(dispatch, 'SurfaceCache');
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
     * @param {Texture} depthTexture - The depth of the prepass.
     * @private
     */
    _updateView(depthTexture) {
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
            }
        }
        this._estimateLights[0] = directionalCount;
        this._punctualCount[0] = punctualCount;
    }

    /**
     * Compares the lights to those of the last frame.
     *
     * @private
     */
    _updateLightChange() {
        const { _lightState: state, _directional: directional, _punctual: punctual } = this;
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
        for (let i = 0; i < SC_MAX_PUNCTUAL; i++) {
            for (let channel = 0; channel < 3; channel++) {
                add(i < this._punctualCount[0] ? punctual[i * 16 + 4 + channel] : 0);
            }
        }
        for (let i = 0; i < 3; i++) {
            add(this._sky[0] ? this._sky[2] : this._skyColor[i]);
        }
        // the luminance of the lamps, and the sum of the channels of the others
        const lamps = _lamps;
        lamps.change = lamps.total = 0;
        this.world.addLampChange(this.cameraComponent.entity.getPosition(), lamps);
        change += lamps.change * 3;
        total += lamps.total * 3;
        this._lightChange = Math.max(this._lightChange * 0.93, total > 0 ? change / total : 0);
        if (this._lightChange < 1e-4) this._lightChange = 0;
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
