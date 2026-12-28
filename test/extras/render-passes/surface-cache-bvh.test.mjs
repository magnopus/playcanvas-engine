import { expect } from 'chai';

import { Mat4 } from '../../../src/core/math/mat4.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { SC_EMPTY, SC_ENTRY_WORDS, SC_LEAF, SC_NODE_WORDS } from '../../../src/extras/effects/surface-cache-gi/constants.js';
import {
    BvhBuilder, readWideBox, refitBvh, refitWideBvh, splitTriangles, widenBvh
} from '../../../src/extras/effects/surface-cache-gi/surface-cache-bvh.js';
import { SurfaceCacheTopLevel } from '../../../src/extras/effects/surface-cache-gi/surface-cache-top-level.js';

describe('BvhBuilder', function () {

    // a repeatable pseudorandom sequence
    let seed = 1;
    const random = () => {
        seed = (seed * 16807) % 2147483647;
        return seed / 2147483647;
    };

    beforeEach(function () {
        seed = 1;
    });

    // does all of the work of a generator
    const finish = (work) => {
        while (true) {
            const { done, value } = work.next();
            if (done) return value;
        }
    };

    const createBoxes = (count, spread = 10) => {
        const bounds = new Float32Array(count * 6);
        for (let i = 0; i < count; i++) {
            for (let axis = 0; axis < 3; axis++) {
                bounds[i * 6 + axis] = random() * spread;
                bounds[i * 6 + axis + 3] = bounds[i * 6 + axis] + random();
            }
        }
        return bounds;
    };

    // the primitives of the hierarchy whose leaf boxes overlap a box, and the depth of the tree
    const query = ({ nodesF32, nodesU32 }, order, box) => {
        const found = [];
        let depth = 0;
        const visit = (node, level) => {
            depth = Math.max(depth, level);
            for (const slot of [0, 1]) {
                const o = node * SC_NODE_WORDS + slot * 8;
                if ([0, 1, 2].some(i => nodesF32[o + i] > box[i + 3] || nodesF32[o + 4 + i] < box[i])) continue;
                const ref = nodesU32[node * SC_NODE_WORDS + (slot ? 7 : 3)];
                if (ref >= SC_LEAF) {
                    const first = ref & 0x0fffffff;
                    const count = ((ref >>> 28) & 7) + 1;
                    for (let i = first; i < first + count; i++) {
                        found.push(order ? order[i] : i);
                    }
                } else {
                    visit(ref, level + 1);
                }
            }
        };
        visit(0, 1);
        return { found, depth };
    };

    const overlapping = (bounds, count, box) => {
        const result = [];
        for (let i = 0; i < count; i++) {
            if ([0, 1, 2].every(a => bounds[i * 6 + a] <= box[a + 3] && bounds[i * 6 + a + 3] >= box[a])) {
                result.push(i);
            }
        }
        return result;
    };

    const everything = [-1e6, -1e6, -1e6, 1e6, 1e6, 1e6];

    for (const count of [0, 1, 2, 4, 5, 9, 1000]) {
        it(`holds each of ${count} primitives once, and finds the ones in a region`, function () {
            const bounds = createBoxes(count);
            const builder = new BvhBuilder(bounds, count, 4);
            expect(builder.step()).to.equal(true);

            const all = query(builder, builder.order, everything).found.sort((a, b) => a - b);
            expect(all).to.deep.equal(Array.from({ length: count }, (_, i) => i));

            for (let i = 0; i < 20; i++) {
                const box = Array.from(createBoxes(1));
                expect(query(builder, builder.order, box).found).to.include.members(overlapping(bounds, count, box));
            }
        });
    }

    it('bounds the depth of the tree when all primitives are at the same place', function () {
        const count = 5000;
        const bounds = new Float32Array(count * 6).fill(1);
        const builder = new BvhBuilder(bounds, count, 4);
        builder.step();
        const { found, depth } = query(builder, builder.order, everything);
        expect(found.length).to.equal(count);
        expect(depth).to.be.below(32);
    });

    it('builds the same hierarchy over a number of steps', function () {
        const count = 20000;
        const bounds = createBoxes(count);
        const whole = new BvhBuilder(bounds, count, 4);
        whole.step();
        const parts = new BvhBuilder(bounds, count, 4);
        let steps = 1;
        while (!parts.step(0)) steps++;
        expect(steps).to.be.above(1);
        expect(parts.nodeCount).to.equal(whole.nodeCount);
        expect(parts.nodesU32).to.deep.equal(whole.nodesU32);
    });

    it('is refitted to primitives which moved', function () {
        const count = 300;
        const builder = new BvhBuilder(createBoxes(count), count, 1);
        builder.step();
        const { order, nodesF32, nodesU32, nodeCount } = builder;

        // the leaves refer to the slots of the order, so the boxes are given in that order
        const moved = createBoxes(count, 30);
        refitBvh(nodesF32, nodesU32, nodeCount, moved, new Uint8Array(nodeCount).fill(1));
        expect(order.length).to.equal(count);
        for (let i = 0; i < 50; i++) {
            const box = Array.from(createBoxes(1, 30));
            const { found } = query(builder, null, box);
            expect(found.sort((a, b) => a - b)).to.deep.equal(overlapping(moved, count, box));
        }
    });

    // the primitives of a wide hierarchy below a node whose leaf boxes overlap a box, and the depth
    const queryWide = ({ nodesF32, nodesU32 }, box, start = 0) => {
        const found = [];
        let depth = 0;
        const add = (ref) => {
            const first = ref & 0x0fffffff;
            for (let i = 0; i <= ((ref >>> 28) & 7); i++) found.push(first + i);
        };
        const b = new Float64Array(6);
        const visit = (node, level) => {
            depth = Math.max(depth, level);
            for (let child = 0; child < 4; child++) {
                const ref = nodesU32[node * SC_NODE_WORDS + 12 + child];
                if (ref === SC_EMPTY) continue;
                readWideBox(nodesU32, nodesF32, node, child, b, 0);
                if ([0, 1, 2].some(i => b[i] > box[i + 3] || b[i + 3] < box[i])) continue;
                if (ref >= SC_LEAF) {
                    add(ref);
                } else {
                    visit(ref, level + 1);
                }
            }
        };
        if (start >= SC_LEAF) {
            add(start);
        } else {
            visit(start, 1);
        }
        return { found, depth };
    };

    for (const [count, breadth] of [[0, 512], [1, 512], [4, 512], [5, 512], [9, 1], [3000, 1], [3000, 64], [3000, 1e6]]) {
        it(`converts ${count} primitives to wide nodes, the first ${breadth} by their depth`, function () {
            const bounds = createBoxes(count);
            const builder = new BvhBuilder(bounds, count, 4);
            builder.step();
            const wide = finish(widenBvh(builder.nodesF32, builder.nodesU32, builder.nodeCount, breadth));
            expect(wide.nodeCount).to.be.at.most(builder.nodeCount);

            const all = queryWide(wide, everything);
            expect(all.found.sort((a, b) => a - b)).to.deep.equal(Array.from({ length: count }, (_, i) => i));
            expect(all.depth).to.be.at.most(query(builder, builder.order, everything).depth);
            for (let i = 0; i < 50; i++) {
                const box = Array.from(createBoxes(1));
                const found = queryWide(wide, box).found.map(p => builder.order[p]);
                expect(found).to.include.members(overlapping(bounds, count, box));
            }

            // the children follow their parent
            for (let node = 0; node < wide.nodeCount; node++) {
                for (let child = 0; child < 4; child++) {
                    const ref = wide.nodesU32[node * SC_NODE_WORDS + 12 + child];
                    if (ref < SC_LEAF) expect(ref).to.be.above(node);
                }
            }
        });
    }

    it('refits wide nodes', function () {
        const count = 300;
        const builder = new BvhBuilder(createBoxes(count), count, 1);
        builder.step();
        const { nodesF32, nodesU32, nodeCount } = builder;
        const wide = finish(widenBvh(nodesF32, nodesU32, nodeCount, nodeCount));
        const moved = createBoxes(count, 30);
        refitBvh(nodesF32, nodesU32, nodeCount, moved, new Uint8Array(nodeCount).fill(1));
        const updated = new Uint32Array(wide.nodeCount);
        expect(refitWideBvh(wide, nodesF32, new Uint8Array(wide.nodeCount).fill(1), updated)).to.equal(wide.nodeCount);
        for (let i = 0; i < 50; i++) {
            const box = Array.from(createBoxes(1, 30));
            expect(queryWide(wide, box).found).to.include.members(overlapping(moved, count, box));
        }
    });

    describe('splitTriangles', function () {

        // slivers through a room, as those of the frames around windows, among small triangles
        const createTriangles = (count, slivers) => {
            const positions = [];
            for (let i = 0; i < count; i++) {
                const size = i < slivers ? 8 : 0.1;
                const x = random() * 10, y = random() * 10, z = random() * 10;
                positions.push(x, y, z, x + size, y + size * random(), z + size * random(), x + 0.05, y + 0.05, z);
            }
            return positions;
        };

        const volume = (bounds, i) => [0, 1, 2].reduce((product, k) => product * (bounds[i * 6 + 3 + k] - bounds[i * 6 + k]), 1);

        it('covers each triangle with its boxes', function () {
            const positions = createTriangles(200, 50);
            const { bounds, sources, count } = finish(splitTriangles(positions, i => i, 200, 1));
            expect(count).to.be.within(300, 400);
            for (let t = 0; t < 200; t++) {
                const parts = [];
                for (let i = 0; i < count; i++) {
                    if (sources[i] === t) parts.push(i);
                }
                for (let n = 0; n < 50; n++) {
                    let u = random();
                    let v = random();
                    if (u + v > 1) {
                        u = 1 - u;
                        v = 1 - v;
                    }
                    const point = [0, 1, 2].map(k => positions[t * 9 + k] * (1 - u - v) + positions[t * 9 + 3 + k] * u + positions[t * 9 + 6 + k] * v);
                    const inside = parts.some(i => point.every((value, k) => value >= bounds[i * 6 + k] - 1e-5 && value <= bounds[i * 6 + 3 + k] + 1e-5));
                    expect(inside).to.equal(true);
                }
            }
        });

        it('spends the boxes on the triangles their box fits badly', function () {
            const positions = createTriangles(200, 20);
            const whole = finish(splitTriangles(positions, i => i, 200, 0));
            const split = finish(splitTriangles(positions, i => i, 200, 1));
            expect(whole.count).to.equal(200);
            let before = 0;
            let after = 0;
            const parts = new Array(200).fill(0);
            for (let i = 0; i < 200; i++) before += volume(whole.bounds, i);
            for (let i = 0; i < split.count; i++) {
                after += volume(split.bounds, i);
                parts[split.sources[i]]++;
            }
            expect(after).to.be.below(before * 0.25);
            expect(Math.min(...parts.slice(0, 20))).to.be.above(Math.max(...parts.slice(20)));
        });

        it('is done in many pieces', function () {
            const positions = createTriangles(10000, 100);
            const work = splitTriangles(positions, i => i, 10000, 1);
            let pieces = 1;
            while (!work.next().done) pieces++;
            expect(pieces).to.be.above(25);
        });

        it('leaves flat triangles along the axes and degenerate ones alone', function () {
            const positions = [0, 0, 0, 5, 0, 0, 0, 0, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1];
            expect(finish(splitTriangles(positions, i => i, 2, 4)).count).to.equal(2);
        });
    });

    describe('SurfaceCacheTopLevel', function () {

        const createTransform = () => new Mat4().setTRS(
            new Vec3(random() * 50, random() * 50, random() * 50),
            { x: 0, y: 0.6, z: 0, w: 0.8 },
            new Vec3(1 + random(), 1 + random(), -1 - random())
        );

        // instances of a mesh of boxes, and the world space boxes of the primitives of each
        const createInstances = (count, primitives) => {
            const bounds = createBoxes(primitives);
            const builder = new BvhBuilder(bounds, primitives, 4);
            builder.step();
            const wide = finish(widenBvh(builder.nodesF32, builder.nodesU32, builder.nodeCount, 512));
            const instances = [];
            for (let i = 0; i < count; i++) {
                instances.push({
                    transform: createTransform(),
                    nodeBase: 100 + i,
                    triBase: 200 + i,
                    box: Float32Array.from([0, 1, 2, 3, 4, 5], k => bounds.reduce((r, v, j) => (j % 6 !== k ? r : k < 3 ? Math.min(r, v) : Math.max(r, v)), k < 3 ? Infinity : -Infinity)),
                    nodes: wide.nodesU32.slice(0, Math.min(wide.nodeCount, 512) * SC_NODE_WORDS)
                });
            }
            return { instances, wide, order: builder.order, bounds, primitives };
        };

        // every primitive of every instance is found once, and at its center in the world
        const check = ({ instances, wide, order, bounds, primitives }, topLevel) => {
            const { entries, bvh, count } = topLevel;
            const reached = queryWide(bvh, everything).found;
            expect(reached.length).to.equal(count);
            const found = instances.map(() => []);
            for (const entry of reached) {
                const [instance, node, nodeBase, triBase] = entries.subarray(entry * SC_ENTRY_WORDS);
                expect(nodeBase).to.equal(100 + instance);
                expect(triBase).to.equal(200 + instance);
                found[instance].push(...queryWide(wide, everything, node).found);
            }
            const all = Array.from({ length: primitives }, (_, i) => i);
            found.forEach(list => expect(list.sort((a, b) => a - b)).to.deep.equal(all));

            for (let i = 0; i < 100; i++) {
                const instance = Math.floor(random() * instances.length);
                const primitive = Math.floor(random() * primitives);
                const b = order[primitive] * 6;
                const center = new Vec3(bounds[b] + bounds[b + 3], bounds[b + 1] + bounds[b + 4], bounds[b + 2] + bounds[b + 5]).mulScalar(0.5);
                const { x, y, z } = instances[instance].transform.transformPoint(center);
                const hits = queryWide(bvh, [x, y, z, x, y, z]).found.filter(entry => entries[entry * SC_ENTRY_WORDS] === instance);
                expect(hits.some(entry => queryWide(wide, everything, entries[entry * SC_ENTRY_WORDS + 1]).found.includes(primitive))).to.equal(true);
            }
        };

        for (const [count, primitives, parts] of [[1, 1, 8], [1, 5000, 1], [1, 5000, 3000], [20, 3, 160], [40, 300, 40], [40, 300, 320]]) {
            it(`splits ${count} instances of ${primitives} primitives to ${parts} parts`, function () {
                const scene = createInstances(count, primitives);
                const topLevel = new SurfaceCacheTopLevel(scene.instances, parts);
                expect(topLevel.step()).to.equal(true);
                expect(topLevel.count).to.be.within(count, Math.max(parts, count) + 3);
                if (primitives / 4 * count > parts * 2) expect(topLevel.count).to.be.at.least(parts);
                check(scene, topLevel);
            });
        }

        it('is built the same in steps', function () {
            const scene = createInstances(3000, 300);
            const whole = new SurfaceCacheTopLevel(scene.instances, 6000);
            whole.step();
            const sliced = new SurfaceCacheTopLevel(scene.instances, 6000);
            let steps = 1;
            while (!sliced.step(0)) {
                expect(sliced.bvh).to.equal(null);
                steps++;
            }
            expect(steps).to.be.above(8);
            expect(sliced.entries).to.deep.equal(whole.entries);
            expect(sliced.bvh.nodesU32).to.deep.equal(whole.bvh.nodesU32);
        });

        it('follows instances which move, once it is complete', function () {
            const scene = createInstances(40, 300);
            const topLevel = new SurfaceCacheTopLevel(scene.instances, 320);
            const move = (i) => {
                scene.instances[i].transform = createTransform();
                topLevel.move(i, scene.instances[i].transform);
            };
            topLevel.step();
            check(scene, topLevel);

            for (let i = 5; i < 20; i++) move(i);
            topLevel.refit();
            expect(topLevel.refits).to.equal(1);
            check(scene, topLevel);
        });

        it('updates only what is above the instances which moved', function () {
            const scene = createInstances(1000, 300);
            const topLevel = new SurfaceCacheTopLevel(scene.instances, 2000);
            topLevel.step();
            for (const moved of [[3], [], [0, 500, 999], [3]]) {
                const before = topLevel.bvh.nodesU32.slice();
                for (const i of moved) {
                    scene.instances[i].transform = createTransform();
                    topLevel.move(i, scene.instances[i].transform);
                }
                topLevel.refit();

                const updated = Array.from(topLevel.updated.subarray(0, topLevel.updatedCount));
                expect(updated.length).to.be.at.most(moved.length * 60);
                expect(updated).to.deep.equal(updated.slice().sort((a, b) => a - b));
                const isUpdated = new Set(updated);
                const after = topLevel.bvh.nodesU32.slice();
                const missed = after.findIndex((word, i) => word !== before[i] && !isUpdated.has(Math.floor(i / SC_NODE_WORDS)));
                expect(missed).to.equal(-1);

                // the same as when all of them are updated
                scene.instances.forEach(({ transform }, i) => topLevel.move(i, transform));
                topLevel.refit();
                expect(topLevel.updatedCount).to.equal(topLevel.bvh.nodeCount);
                expect(topLevel.bvh.nodesU32).to.deep.equal(after);
            }
            check(scene, topLevel);
        });
    });
});
