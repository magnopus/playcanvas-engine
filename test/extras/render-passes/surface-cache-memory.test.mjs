import { expect } from 'chai';

import { SurfaceCacheMemory } from '../../../src/extras/effects/surface-cache-gi/surface-cache-memory.js';

describe('SurfaceCacheMemory', function () {

    it('uses the smallest hole a range fits', function () {
        const memory = new SurfaceCacheMemory();
        const [a, , c] = [40, 4, 20, 4].map(size => memory.append(size));
        expect(memory.reuse(4)).to.equal(-1);
        memory.free(a, 40);
        memory.free(c, 20);
        expect(memory.reuse(16)).to.equal(c);
        expect(memory.reuse(16)).to.equal(a);
        expect(memory.reuse(28)).to.equal(-1);
        expect(memory.reuse(24)).to.equal(a + 16);
        expect(memory.reuse(4)).to.equal(c + 16);
        expect(memory.reuse(4)).to.equal(-1);
        expect(memory.end).to.equal(68);
        expect(memory.used).to.equal(68);
    });

    it('never hands out the same memory twice, and gets all of it back', function () {
        const memory = new SurfaceCacheMemory();
        const owners = new Uint32Array(4096);
        const ranges = [];
        let seed = 1;
        const random = (n) => {
            seed = (seed * 48271) % 2147483647;
            return seed % n;
        };
        const check = (id, offset, size, expected) => {
            for (let i = offset; i < offset + size; i++) {
                if (owners[i] !== expected) throw new Error(`${i} belongs to ${owners[i]} instead of ${expected}`);
                owners[i] = expected === 0 ? id : 0;
            }
        };
        for (let id = 1; id < 5000; id++) {
            if (ranges.length > 0 && (ranges.length > 60 || random(2) === 0)) {
                const [range] = ranges.splice(random(ranges.length), 1);
                check(0, range.offset, range.size, range.id);
                memory.free(range.offset, range.size);
            } else {
                const size = 1 + random(50);
                const hole = memory.reuse(size);
                const offset = hole >= 0 ? hole : memory.append(size);
                check(id, offset, size, 0);
                ranges.push({ id, offset, size });
            }
            expect(memory.used).to.equal(ranges.reduce((sum, { size }) => sum + size, 0));
            expect(memory.end).to.equal(ranges.reduce((end, { offset, size }) => Math.max(end, offset + size), 0));
        }
        ranges.forEach(({ offset, size }) => memory.free(offset, size));
        expect([memory.end, memory.used, memory._holes.length]).to.deep.equal([0, 0, 0]);
    });
});
