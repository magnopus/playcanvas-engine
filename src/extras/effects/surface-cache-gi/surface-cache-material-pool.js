import { Debug } from '../../../core/debug.js';
import {
    ADDRESS_REPEAT, FILTER_LINEAR, PIXELFORMAT_RGBA8, SHADERLANGUAGE_WGSL
} from '../../../platform/graphics/constants.js';
import { Compute } from '../../../platform/graphics/compute.js';
import { Shader } from '../../../platform/graphics/shader.js';
import { Texture } from '../../../platform/graphics/texture.js';
import { SC_MATERIAL_SIZE } from './constants.js';
import { materialPoolWGSL } from './wgsl/surface-cache-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 */

/**
 * @typedef {object} PoolLayer
 * @property {Texture} color - The texture of the color.
 * @property {Texture|null} opacity - The texture of the opacity.
 * @property {number} opacityChannel - The channel of the opacity.
 * @ignore
 */

const INITIAL_LAYERS = 16;

/**
 * Low resolution copies of the albedo and emissive maps of the materials, in the layers of one
 * texture array. WebGPU has no bindless resources, so this is what lets a ray read the material of
 * whatever it hits.
 *
 * @ignore
 */
class SurfaceCacheMaterialPool {
    /** @type {GraphicsDevice} */
    device;

    /** @type {Texture} */
    texture;

    /**
     * @type {PoolLayer[]}
     * @private
     */
    _layers = [];

    /**
     * The layer of each combination of textures.
     *
     * @type {Map<string, number>}
     * @private
     */
    _lookup = new Map();

    /**
     * The first layer not copied to the texture array yet.
     *
     * @private
     */
    _pending = 0;

    /**
     * The compute instances of the last update, destroyed by the next one.
     *
     * @type {Compute[]}
     * @private
     */
    _computes = [];

    /** @param {GraphicsDevice} device - The graphics device. */
    constructor(device) {
        this.device = device;
        this._maxLayers = /** @type {any} */ (device).limits?.maxTextureArrayLayers ?? 256;
        this._shader = new Shader(device, {
            name: 'SurfaceCacheMaterialPool',
            shaderLanguage: SHADERLANGUAGE_WGSL,
            cshader: materialPoolWGSL
        });
        this.texture = this._createTexture(INITIAL_LAYERS);
    }

    destroy() {
        this._destroyComputes();
        this._shader.destroy();
        this.texture.destroy();
    }

    /** @private */
    _destroyComputes() {
        this._computes.forEach(compute => compute.destroy());
        this._computes.length = 0;
    }

    /**
     * @param {number} arrayLength - The number of layers.
     * @returns {Texture} The texture array.
     * @private
     */
    _createTexture(arrayLength) {
        return new Texture(this.device, {
            name: 'SurfaceCacheMaterialPool',
            width: SC_MATERIAL_SIZE,
            height: SC_MATERIAL_SIZE,
            arrayLength,
            format: PIXELFORMAT_RGBA8,
            mipmaps: false,
            storage: true,
            minFilter: FILTER_LINEAR,
            magFilter: FILTER_LINEAR,
            addressU: ADDRESS_REPEAT,
            addressV: ADDRESS_REPEAT
        });
    }

    reset() {
        this._layers.length = 0;
        this._lookup.clear();
        this._pending = 0;
    }

    /**
     * Returns the layer holding a map, allocating it when it is new.
     *
     * @param {Texture} color - The texture of the color.
     * @param {Texture|null} opacity - The texture of the opacity, stored in the alpha channel.
     * @param {string} channel - The channel of the opacity.
     * @returns {number} The layer, or -1 when the pool is full.
     */
    getLayer(color, opacity = null, channel = 'a') {
        const opacityChannel = Math.max('rgba'.indexOf(channel[0]), 0);
        const key = `${color.id}_${opacity ? opacity.id : ''}_${opacityChannel}`;
        let layer = this._lookup.get(key);
        if (layer === undefined) {
            layer = this._layers.length;
            if (layer >= this._maxLayers) {
                Debug.warnOnce('SurfaceCacheGiEffect: the scene has more textures than a texture array has layers, some materials use their plain colors.');
                return -1;
            }
            this._layers.push({ color, opacity, opacityChannel });
            this._lookup.set(key, layer);
        }
        return layer;
    }

    /**
     * Copies the new maps to the texture array.
     */
    update() {
        this._destroyComputes();
        const { device, _layers: layers } = this;
        if (this._pending === layers.length) return;

        if (layers.length > this.texture.arrayLength) {
            let count = this.texture.arrayLength;
            while (count < layers.length) count *= 2;
            this.texture.destroy();
            this.texture = this._createTexture(Math.min(count, this._maxLayers));
            this._pending = 0;
        }

        for (let i = this._pending; i < layers.length; i++) {
            const { color, opacity, opacityChannel } = layers[i];

            // the mip level closest to the size of a layer, less the 4x4 samples each texel takes
            const size = Math.max(color.width, color.height);
            const lod = Math.max(Math.log2(size / (SC_MATERIAL_SIZE * 4)), 0);

            const compute = new Compute(device, this._shader, 'SurfaceCacheMaterialPool');
            compute.setParameter('scSource', color);
            compute.setParameter('scSourceOpacity', opacity ?? color);
            compute.setParameter('scCopy', [i, lod, opacity ? opacityChannel : -1, color.encoding === 'srgb' ? 1 : 0]);
            compute.setParameter('scMaps', this.texture);
            compute.setupDispatch(SC_MATERIAL_SIZE / 8, SC_MATERIAL_SIZE / 8);
            this._computes.push(compute);
        }
        this._pending = layers.length;
        device.computeDispatch(this._computes, 'SurfaceCacheMaterialPool');
    }
}

export { SurfaceCacheMaterialPool };
