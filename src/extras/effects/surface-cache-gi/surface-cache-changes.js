import { SC_CHANGE_LIGHT, SC_CHANGE_SURFACE, SC_CHANGE_SWITCH, SC_MAX_CHANGES, SC_SWITCH_FRAMES } from './constants.js';

/**
 * @import { Vec3 } from '../../../core/math/vec3.js'
 */

/**
 * A change of the scene, which falls off with the square of the distance.
 *
 * @typedef {object} Change
 * @property {number} x - The X coordinate of its center.
 * @property {number} y - The Y coordinate.
 * @property {number} z - The Z coordinate.
 * @property {number} spread - The square of the distance up to which it hardly falls off.
 * @property {number} amount - For surfaces, the part of the directions they cover at a distance of 1. For lights, the
 * light a surface at that distance receives from them.
 * @property {number} kind - One of the SC_CHANGE constants.
 * @property {number} frames - The number of frames it still has to be told about.
 * @property {number} weight - How much it matters to what the camera sees.
 */

const byWeight = (a, b) => b.weight - a.weight;

/**
 * What changed in the scene since the last frame, for the patches to forget as much of their light as it affects. The
 * patches far away keep theirs, so an object which never stops moving, or a lamp which flickers, does not leave the
 * whole scene without a history.
 *
 * @ignore
 */
class SurfaceCacheChanges {
    /**
     * For each change, the center, the spread, the amount and the kind, as evictWGSL reads them.
     */
    data = new Float32Array(SC_MAX_CHANGES * 2 * 8);

    /** The number of changes in there. */
    count = 0;

    /** @type {Change[]} @private */
    _surfaces = [];

    /** @type {Change[]} @private */
    _lights = [];

    /**
     * Adds a surface which came, went, moved or looks different.
     *
     * @param {Vec3} center - Its center.
     * @param {number} radius - Its radius.
     * @param {number} strength - How different the scene is there, 0-1.
     */
    addSurface({ x, y, z }, radius, strength) {
        if (strength <= 0) return;
        const spread = radius * radius * 0.5;
        this._surfaces.push({ x, y, z, spread, amount: spread * strength, kind: SC_CHANGE_SURFACE, frames: 1, weight: 0 });
    }

    /**
     * Adds a light which came, went or changed.
     *
     * @param {Vec3} center - Its center.
     * @param {number} spread - The distance up to which its light hardly falls off.
     * @param {number} amount - The light a surface at a distance of 1 receives more or less than before.
     * @param {boolean} switched - Whether it was turned on or off, rather than changing little by little. Its light then
     * goes at once, and with it what the surfaces bounced of it.
     */
    addLight({ x, y, z }, spread, amount, switched) {
        if (amount <= 0) return;
        const kind = switched ? SC_CHANGE_SWITCH : SC_CHANGE_LIGHT;
        this._lights.push({ x, y, z, spread: spread * spread, amount, kind, frames: switched ? SC_SWITCH_FRAMES : 1, weight: 0 });
    }

    /**
     * Writes the changes of this frame.
     *
     * @param {Vec3} viewpoint - Where the camera is.
     */
    update(viewpoint) {
        this.count = 0;
        this._surfaces = this._write(this._surfaces, viewpoint);
        this._lights = this._write(this._lights, viewpoint);
    }

    /** Forgets all changes. */
    clear() {
        this._surfaces.length = 0;
        this._lights.length = 0;
        this.count = 0;
    }

    /**
     * @param {Change[]} changes - The changes of either surfaces or lights.
     * @param {Vec3} viewpoint - Where the camera is.
     * @returns {Change[]} Those to tell about again in the next frame.
     * @private
     */
    _write(changes, viewpoint) {
        if (changes.length === 0) return changes;
        let written = changes;
        if (changes.length > SC_MAX_CHANGES) {
            // those which matter the most, each together with the others around it
            for (const change of changes) {
                const { x, y, z, spread, amount } = change;
                change.weight = amount / ((x - viewpoint.x) ** 2 + (y - viewpoint.y) ** 2 + (z - viewpoint.z) ** 2 + spread + 1);
            }
            changes.sort(byWeight);
            written = changes.slice(0, SC_MAX_CHANGES).map(change => ({ ...change }));
            for (let i = SC_MAX_CHANGES; i < changes.length; i++) {
                const { x, y, z, amount, kind } = changes[i];
                let closest = written[0];
                let least = Infinity;
                for (const other of written) {
                    const distance = (other.x - x) ** 2 + (other.y - y) ** 2 + (other.z - z) ** 2;
                    if (distance < least) {
                        least = distance;
                        closest = other;
                    }
                }
                closest.amount += amount;
                closest.spread = Math.max(closest.spread, least);
                closest.kind = Math.max(closest.kind, kind);
            }
        }
        for (const { x, y, z, spread, amount, kind } of written) {
            this.data.set([x, y, z, spread, amount, kind], this.count++ * 8);
        }
        return changes.filter(change => --change.frames > 0);
    }
}

export { SurfaceCacheChanges };
