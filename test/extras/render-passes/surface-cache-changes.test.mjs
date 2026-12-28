import { expect } from 'chai';

import { Vec3 } from '../../../src/core/math/vec3.js';
import {
    SC_CHANGE_LIGHT, SC_CHANGE_SURFACE, SC_CHANGE_SWITCH, SC_MAX_CHANGES, SC_SWITCH_FRAMES
} from '../../../src/extras/effects/surface-cache-gi/constants.js';
import { SurfaceCacheChanges } from '../../../src/extras/effects/surface-cache-gi/surface-cache-changes.js';

describe('SurfaceCacheChanges', function () {

    /** @type {SurfaceCacheChanges} */
    let changes;

    beforeEach(function () {
        changes = new SurfaceCacheChanges();
    });

    const read = () => Array.from({ length: changes.count }, (_, i) => {
        const [x, y, z, spread, amount, kind] = changes.data.subarray(i * 8, i * 8 + 6);
        return { x, y, z, spread, amount, kind };
    });

    it('tells about a surface once', function () {
        changes.addSurface(new Vec3(1, 2, 3), 2, 0.5);
        changes.addSurface(new Vec3(1, 2, 3), 2, 0);
        changes.update(Vec3.ZERO);
        expect(read()).to.deep.equal([{ x: 1, y: 2, z: 3, spread: 2, amount: 1, kind: SC_CHANGE_SURFACE }]);
        changes.update(Vec3.ZERO);
        expect(changes.count).to.equal(0);
    });

    it('tells about a light which was turned off until its light is gone', function () {
        changes.addLight(new Vec3(1, 2, 3), 2, 5, true);
        changes.addLight(new Vec3(4, 5, 6), 1, 3, false);
        changes.update(Vec3.ZERO);
        const off = { x: 1, y: 2, z: 3, spread: 4, amount: 5, kind: SC_CHANGE_SWITCH };
        expect(read()).to.deep.equal([off, { x: 4, y: 5, z: 6, spread: 1, amount: 3, kind: SC_CHANGE_LIGHT }]);
        for (let i = 1; i < SC_SWITCH_FRAMES; i++) {
            changes.update(Vec3.ZERO);
            expect(read()).to.deep.equal([off]);
        }
        changes.update(Vec3.ZERO);
        expect(changes.count).to.equal(0);
    });

    it('puts together what there is no room for', function () {
        for (let i = 0; i < SC_MAX_CHANGES * 3; i++) {
            changes.addSurface(new Vec3(i, 0, 0), 1, 1);
            changes.addLight(new Vec3(i, 0, 0), 1, 1, i === SC_MAX_CHANGES * 3 - 1);
        }
        changes.update(Vec3.ZERO);
        const all = read();
        expect(all.length).to.equal(SC_MAX_CHANGES * 2);
        const surfaces = all.slice(0, SC_MAX_CHANGES);
        const lights = all.slice(SC_MAX_CHANGES);
        expect(surfaces.reduce((sum, { amount }) => sum + amount, 0)).to.equal(SC_MAX_CHANGES * 3 * 0.5);
        expect(lights.reduce((sum, { amount }) => sum + amount, 0)).to.equal(SC_MAX_CHANGES * 3);

        // the closest ones are on their own, and the last of them stands for those behind it
        expect(surfaces.slice(0, -1).map(({ x }) => x)).to.deep.equal(Array.from({ length: SC_MAX_CHANGES - 1 }, (_, i) => i));
        expect(lights[SC_MAX_CHANGES - 1].spread).to.equal((SC_MAX_CHANGES * 2) ** 2);
        expect(lights[SC_MAX_CHANGES - 1].kind).to.equal(SC_CHANGE_SWITCH);

        // the next frames start over from what was added
        changes.update(Vec3.ZERO);
        expect(read()).to.deep.equal([{ x: SC_MAX_CHANGES * 3 - 1, y: 0, z: 0, spread: 1, amount: 1, kind: SC_CHANGE_SWITCH }]);
    });
});
