import {
    BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, SHADERLANGUAGE_WGSL
} from '../../../platform/graphics/constants.js';
import { Compute } from '../../../platform/graphics/compute.js';
import { Shader } from '../../../platform/graphics/shader.js';
import { StorageBuffer } from '../../../platform/graphics/storage-buffer.js';
import { SC_PROBED_TRIANGLES } from './constants.js';
import { lampProbeWGSL } from './wgsl/surface-cache-wgsl.js';

/**
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { SurfaceCacheWorld } from './surface-cache-world.js'
 */

/**
 * Measures how much of the light of the emissive triangles leaves their surroundings, by a few short rays
 * from each, for the light tree. Runs over a number of frames when the lamps of the scene changed, once
 * the scene has settled.
 *
 * @ignore
 */
class SurfaceCacheLampProbe {
    /** The version of the emissive triangles being measured. @private */
    _version = -1;

    /** The next triangle to measure, or -1 when all are. @private */
    _next = -1;

    /** @type {StorageBuffer|null} @private */
    _buffer = null;

    /** @private */
    _params = new Float32Array(4);

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {SurfaceCacheWorld} world - The world the lamps are in.
     */
    constructor(device, world) {
        this.device = device;
        this.world = world;
        this._shader = new Shader(device, {
            name: 'SurfaceCacheLampProbe',
            shaderLanguage: SHADERLANGUAGE_WGSL,
            cshader: lampProbeWGSL
        });
        this._compute = new Compute(device, this._shader, 'SurfaceCacheLampProbe');
        this._compute.setParameter('scProbe', this._params);
    }

    destroy() {
        this._version = -1;
        this._compute.destroy();
        this._shader.destroy();
        this._buffer?.destroy();
        this._buffer = null;
    }

    /**
     * @param {number} reach - How far the surroundings of a lamp reach.
     * @param {Compute[]} dispatch - Receives the compute to dispatch, if any.
     */
    update(reach, dispatch) {
        const { world } = this;
        const count = world.emissiveCount;
        if (this._version !== world.emissiveVersion) {
            if (!world.lampsSettled) return;
            this._version = world.emissiveVersion;
            this._next = 0;
        }
        if (this._next < 0) return;

        if (this._next < count) {
            if (!this._buffer || this._buffer.byteSize < count * 4) {
                this._buffer?.destroy();
                this._buffer = new StorageBuffer(this.device, count * 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
            }
            this._params[0] = this._next;
            this._params[1] = count;
            this._params[2] = reach;
            world.bind(this._compute);
            this._compute.setParameter('scOpenness', this._buffer);
            this._compute.setupDispatch(Math.ceil(Math.min(count - this._next, SC_PROBED_TRIANGLES) / 64));
            dispatch.push(this._compute);
            this._next += SC_PROBED_TRIANGLES;
        } else {
            this._next = -1;
            if (count > 0) this._read(count);
        }
    }

    /**
     * @param {number} count - The number of triangles.
     * @private
     */
    async _read(count) {
        const version = this._version;
        const rays = await this._buffer.read(0, count * 4, new Uint32Array(count));

        // the lamps may have changed in the meantime
        if (this._version === version && this.world.emissiveVersion === version) {
            this.world.setOpenness(rays);
        }
    }
}

export { SurfaceCacheLampProbe };
