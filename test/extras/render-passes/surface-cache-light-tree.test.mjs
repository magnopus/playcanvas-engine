import { expect } from 'chai';

import { Mat4 } from '../../../src/core/math/mat4.js';
import { Quat } from '../../../src/core/math/quat.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { SC_EMISSIVE_WORDS, SC_LEAF, SC_LIGHT_NODE_WORDS } from '../../../src/extras/effects/surface-cache-gi/constants.js';
import { SurfaceCacheLightTree, createLightTopology } from '../../../src/extras/effects/surface-cache-gi/surface-cache-light-tree.js';

describe('SurfaceCacheLightTree', function () {

    // a repeatable pseudorandom sequence
    let seed = 1;
    const random = () => {
        seed = (seed * 16807) % 2147483647;
        return seed / 2147483647;
    };

    beforeEach(function () {
        seed = 1;
    });

    // triangles which all face up in local space, more or less
    const createEmitter = (count, options = {}) => {
        const positions = [];
        for (let i = 0; i < count; i++) {
            const x = random() * 4, y = random(), z = random() * 4;
            positions.push(x, y, z, x, y + random() * 0.1, z + 0.2 + random(), x + 0.2 + random(), y + random() * 0.1, z);
        }
        const triangles = { count, positions, uvs: null, index: i => i };
        return {
            triangles,
            topology: createLightTopology(triangles),
            transform: new Mat4().data,
            material: 3,
            luminance: 2,
            twoSided: false,
            openness: null,
            ...options
        };
    };

    const transform = (x, scaleX) => new Mat4().setTRS(new Vec3(x, 0, 0), new Quat().setFromEulerAngles(20, 30, 0), new Vec3(scaleX, 1, 1)).data;

    const write = (emitters) => {
        const tree = new SurfaceCacheLightTree();
        tree.setEmitters(emitters);
        const nodeBase = tree.triangleCount * SC_EMISSIVE_WORDS;
        const f32 = new Float32Array(nodeBase + tree.nodeCount * SC_LIGHT_NODE_WORDS);
        const u32 = new Uint32Array(f32.buffer);
        emitters.forEach((emitter, i) => tree.writeEmitter(i, emitter, f32, u32, 0, nodeBase));
        tree.writeTop(f32, u32, nodeBase);
        return { tree, f32, u32, nodeBase };
    };

    const readTriangle = (f32, i) => {
        const o = i * SC_EMISSIVE_WORDS;
        const a = new Vec3(f32[o], f32[o + 1], f32[o + 2]);
        const e1 = new Vec3(f32[o + 4], f32[o + 5], f32[o + 6]);
        const e2 = new Vec3(f32[o + 8], f32[o + 9], f32[o + 10]);
        const normal = new Vec3().cross(e1, e2);
        const area = normal.length() * 0.5;
        return { vertices: [a, a.clone().add(e1), a.clone().add(e2)], normal: normal.normalize(), area };
    };

    const unpackCone = (packed) => {
        const x = (packed & 2047) / 2047 * 2 - 1;
        const y = ((packed >>> 11) & 2047) / 2047 * 2 - 1;
        const axis = new Vec3(x, y, 1 - Math.abs(x) - Math.abs(y));
        if (axis.z < 0) {
            axis.x = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
            axis.y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
        }
        return { axis: axis.normalize(), angle: Math.acos((packed >>> 22) / 1023 * 2 - 1) };
    };

    // the triangles below a node, checking that what each child says of its own holds
    const visit = ({ f32, u32, nodeBase }, node, luminance, oneSided) => {
        const found = [];
        for (let slot = 0; slot < 2; slot++) {
            const o = nodeBase + node * SC_LIGHT_NODE_WORDS + slot * 8;
            if (f32[o + 4] === 0) continue;
            const reference = u32[o + 7];
            const below = reference >= SC_LEAF ? [(reference & 0x0fffffff) >>> 0] : visit({ f32, u32, nodeBase }, reference, luminance, oneSided);
            const center = new Vec3(f32[o], f32[o + 1], f32[o + 2]);
            const { axis, angle } = unpackCone(u32[o + 6]);
            let power = 0;
            for (const i of below) {
                const { vertices, normal, area } = readTriangle(f32, i);
                power += area * luminance(i);
                vertices.forEach(vertex => expect(vertex.distance(center)).to.be.below(f32[o + 3] * 1.001 + 1e-4));
                const between = Math.acos(Math.min(Math.max(normal.dot(axis), -1), 1));
                expect(between).to.be.below(angle + 3e-3);
                if (!oneSided(i)) expect(angle).to.be.above(3.1);
            }
            expect(f32[o + 4]).to.be.closeTo(power, power * 1e-3);
            found.push(...below);
        }
        return found;
    };

    for (const counts of [[1], [2], [300], [1, 1], [1, 40, 7, 1, 90]]) {
        it(`holds the light of emitters of ${counts.join(', ')} triangles`, function () {
            const emitters = counts.map((count, i) => createEmitter(count, {
                transform: transform(i * 6, i % 2 ? -1 : 2),
                luminance: i + 1,
                twoSided: i === 2
            }));
            const written = write(emitters);
            const owner = i => counts.findIndex((count, e) => i < written.tree.getRange(e).triangle + count);
            const found = visit(written, 0, i => owner(i) + 1, i => owner(i) !== 2);
            const total = counts.reduce((sum, count) => sum + count, 0);
            expect(found.sort((a, b) => a - b)).to.deep.equal(Array.from({ length: total }, (_, i) => i));
        });
    }

    it('keeps the side mirrored emitters face', function () {
        for (const scale of [1, -1]) {
            const { f32 } = write([createEmitter(20, { transform: new Mat4().setScale(scale, 1, 1).data })]);
            for (let i = 0; i < 20; i++) {
                expect(readTriangle(f32, i).normal.y).to.be.above(0.8);
            }
        }
    });

    it('holds the light which leaves the surroundings', function () {
        const open = createEmitter(1);
        const closed = { ...open, openness: new Float32Array([0.25]) };
        const { f32, nodeBase } = write([open, closed]);
        const parts = [0, 8].map(slot => f32[nodeBase + slot + 5] / f32[nodeBase + slot + 4]);
        expect(parts.sort((a, b) => a - b)).to.deep.equal([0.25, 1]);
    });
});
