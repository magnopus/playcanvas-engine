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
 * @property {string} key - The combination of textures it holds.
 * @property {number} users - The number of maps of materials it is in use for.
 * @ignore
 */

/**
 * A map to copy to a layer.
 *
 * @typedef {object} PoolCopy
 * @property {number} layer - The layer.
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
 * The maps no material uses any more stay until others need their layers, so those of what is only gone for a
 * moment are not copied again.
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
     * The layers nothing uses, those which are not for the longest time first.
     *
     * @type {Set<number>}
     * @private
     */
    _unused = new Set();

    /**
     * The maps not copied to the texture array yet.
     *
     * @type {PoolCopy[]}
     * @private
     */
    _pending = [];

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
        this._unused.clear();
        this._pending.length = 0;
    }

    /**
     * Returns the layer holding a map, allocating it when it is new. It is kept until it is released as often.
     *
     * @param {Texture} color - The texture of the color.
     * @param {Texture|null} opacity - The texture of the opacity, stored in the alpha channel.
     * @param {string} channel - The channel of the opacity.
     * @returns {number} The layer, or -1 when the pool is full, or the map is new and its texture destroyed.
     */
    acquire(color, opacity = null, channel = 'a') {
        const opacityChannel = Math.max('rgba'.indexOf(channel[0]), 0);
        const key = `${color.id}_${opacity ? opacity.id : ''}_${opacityChannel}`;
        let layer = this._lookup.get(key);
        if (layer === undefined) {
            // destroyed textures have no device, and cannot be copied any more
            if (!color.device || (opacity && !opacity.device)) return -1;
            layer = this._findLayer();
            if (layer < 0) {
                Debug.warnOnce('SurfaceCacheGiEffect: the scene has more textures than a texture array has layers, some materials use their plain colors.');
                return -1;
            }
            this._layers[layer] = { key, users: 0 };
            this._lookup.set(key, layer);
            this._pending.push({ layer, color, opacity, opacityChannel });
        }
        this._layers[layer].users++;
        this._unused.delete(layer);
        return layer;
    }

    /**
     * @param {number} layer - A layer which was acquired, or -1.
     */
    release(layer) {
        if (layer >= 0 && --this._layers[layer].users === 0) this._unused.add(layer);
    }

    /**
     * @returns {number} A layer for a new map, or -1 when there is none.
     * @private
     */
    _findLayer() {
        const { _layers: layers, _unused: unused } = this;
        if (layers.length >= this.texture.arrayLength && unused.size > 0) {
            const [layer] = unused;
            this._lookup.delete(layers[layer].key);
            return layer;
        }
        return layers.length < this._maxLayers ? layers.length : -1;
    }

    /**
     * Copies the new maps to the texture array.
     */
    update() {
        this._destroyComputes();
        const { device, _layers: layers, _pending: pending } = this;
        if (pending.length === 0) return;

        const { arrayLength } = this.texture;
        if (layers.length > arrayLength) {
            let count = arrayLength;
            while (count < layers.length) count *= 2;

            // what is there already is kept, as the textures it is from may be destroyed
            const previous = this.texture;
            this.texture = this._createTexture(Math.min(count, this._maxLayers));
            for (let layer = 0; layer < arrayLength; layer++) this.texture.copy(previous, { layer });
            previous.destroy();
        }

        for (const { layer, color, opacity, opacityChannel } of pending) {
            // the mip level closest to the size of a layer, less the 4x4 samples each texel takes
            const size = Math.max(color.width, color.height);
            const lod = Math.max(Math.log2(size / (SC_MATERIAL_SIZE * 4)), 0);

            const compute = new Compute(device, this._shader, 'SurfaceCacheMaterialPool');
            compute.setParameter('scSource', color);
            compute.setParameter('scSourceOpacity', opacity ?? color);
            compute.setParameter('scCopy', [layer, lod, opacity ? opacityChannel : -1, color.encoding === 'srgb' ? 1 : 0]);
            compute.setParameter('scMaps', this.texture);
            compute.setupDispatch(SC_MATERIAL_SIZE / 8, SC_MATERIAL_SIZE / 8);
            this._computes.push(compute);
        }
        pending.length = 0;
        device.computeDispatch(this._computes, 'SurfaceCacheMaterialPool');
    }
}

export { SurfaceCacheMaterialPool };
