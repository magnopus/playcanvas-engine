import { expect } from 'chai';

import { encodeMeshletLighting } from './meshlet-lighting-fixture.mjs';
import {
    MESHLET_LIGHTING_FLAG_EMISSIVE, MESHLET_LIGHTING_FLAG_OPACITY, MESHLET_LIGHTING_FLAG_TWO_SIDED,
    MESHLET_LIGHTING_FLAG_WIDE_INDICES
} from '../../../src/scene/meshlet/constants.js';
import { MeshletLightingTable } from '../../../src/scene/meshlet/meshlet-lighting.js';

describe('MeshletLightingTable', function () {

    const positions = [-1, 2, 0, 3, 2, 0, -1, 2, 5, 3, 2, 5];
    const opaque = { positions, indices: [0, 2, 1, 1, 2, 3], colors: [0xff112233, 0xff445566], error: 0.02 };
    const lamp = {
        positions,
        indices: [0, 2, 1],
        colors: [0x80ffffff],
        emission: [0x84020100],
        flags: MESHLET_LIGHTING_FLAG_EMISSIVE | MESHLET_LIGHTING_FLAG_OPACITY | MESHLET_LIGHTING_FLAG_TWO_SIDED | MESHLET_LIGHTING_FLAG_WIDE_INDICES
    };
    const triangle = (x, error, part = 0) => ({ positions: [x, 0, 0, x + 1, 0, 0, x, 0, 1], indices: [0, 2, 1], colors: [0xff000000 + x], error, part });

    it('describes the proxies of the primitives, and reads their triangles', function () {
        const { file, tableByteLength } = encodeMeshletLighting([null, opaque, lamp]);
        const table = new MeshletLightingTable(file.subarray(0, tableByteLength));
        expect([0, 1, 2].map(i => table.getPartCount(i))).to.deep.equal([0, 1, 1]);
        expect(table.partCount).to.equal(2);
        expect(table.triangleCount).to.equal(3);

        const [first] = table.getLevels(table.getFirstPart(1));
        expect(first.triangleCount).to.equal(2);
        expect([first.twoSided, first.translucent, first.emissive]).to.deep.equal([false, false, false]);
        expect(first.error).to.be.closeTo(0.02, 1e-6);
        [-1, 2, 0, 3, 2, 5].forEach((x, i) => expect(first.box[i]).to.be.closeTo(x, 1e-4));

        expect(first.loaded).to.equal(false);
        first.load(file, 0);
        expect(first.loaded).to.equal(true);
        expect(first.indices).to.be.an.instanceof(Uint16Array);
        expect(Array.from(first.indices)).to.deep.equal(opaque.indices);
        expect(Array.from(first.colors)).to.deep.equal(opaque.colors);
        expect(first.emission).to.equal(null);
        first.getPositions().forEach((x, i) => expect(x).to.be.closeTo(positions[i], 1e-4));

        const [second] = table.getLevels(table.getFirstPart(2));
        second.load(file, 0);
        expect([second.twoSided, second.translucent, second.emissive]).to.deep.equal([true, true, true]);
        expect(second.indices).to.be.an.instanceof(Uint32Array);
        expect(Array.from(second.indices)).to.deep.equal(lamp.indices);
        expect(Array.from(second.emission)).to.deep.equal(lamp.emission);

        second.unload();
        expect(second.loaded).to.equal(false);
        expect(second.triangleCount).to.equal(1);
    });

    it('describes the parts and levels of primitives', function () {
        const { file } = encodeMeshletLighting([
            [triangle(0, 0.08, 0), triangle(1, 0.32, 0), triangle(2, 0.08, 1)], null, null, [triangle(3, 0.02), triangle(4, 0.08), triangle(5, 0.32)], null
        ]);
        const table = new MeshletLightingTable(file);
        expect([0, 1, 2, 3, 4].map(i => table.getPartCount(i))).to.deep.equal([2, 0, 0, 1, 0]);
        expect(table.getFirstPart(0)).to.equal(0);
        expect(table.getFirstPart(3)).to.equal(2);
        expect(table.triangleCount).to.equal(3);
        const errors = part => table.getLevels(part).map(level => Math.round(level.error * 100));
        expect([0, 1, 2].map(errors)).to.deep.equal([[8, 32], [8], [2, 8, 32]]);
        expect(table.getLevels(2)).to.equal(table.getLevels(2));
    });

    it('reads the triangles of a level from the part of the file which holds them', function () {
        const { file, tableByteLength } = encodeMeshletLighting([[triangle(0, 0.02), triangle(1, 0.08)], lamp, opaque]);
        const table = new MeshletLightingTable(file);
        const levels = [0, 1, 2].flatMap(part => table.getLevels(part));

        // they fill the file, the coarsest first
        const sorted = levels.slice().sort((a, b) => a.byteOffset - b.byteOffset);
        expect(sorted[0]).to.equal(levels[1]);
        let end = tableByteLength;
        for (const { byteOffset, byteLength } of sorted) {
            expect(byteOffset).to.equal(end);
            end += byteLength;
        }
        expect(end).to.equal(file.length);

        for (const [level, source] of [[levels[0], triangle(0, 0.02)], [levels[1], triangle(1, 0.08)], [levels[2], lamp], [levels[3], opaque]]) {
            level.load(file.slice(level.byteOffset, level.byteOffset + level.byteLength), level.byteOffset);
            expect(Array.from(level.colors)).to.deep.equal(source.colors);
            expect(Array.from(level.indices)).to.deep.equal(source.indices);
            expect(level.getPositions()[0]).to.be.closeTo(source.positions[0], 1e-4);
        }
    });

    it('rejects what is not a complete table of a known version', function () {
        const { file, tableByteLength } = encodeMeshletLighting([opaque, opaque]);
        const change = (word, value) => {
            const words = new Uint32Array(file.slice().buffer);
            words[word] = value;
            return new Uint8Array(words.buffer);
        };
        expect(() => new MeshletLightingTable(change(0, 1))).to.throw('known version');
        expect(() => new MeshletLightingTable(change(1, 1))).to.throw('known version');
        expect(() => new MeshletLightingTable(file.subarray(0, tableByteLength - 4))).to.throw('bytes instead of');
        expect(() => new MeshletLightingTable(change(4 + 14, 5))).to.throw('order of the primitives');
        expect(() => new MeshletLightingTable(change(4 + 14, 1))).to.not.throw();
        expect(() => new MeshletLightingTable(change(4 + 16 + 14, 0))).to.not.throw();
    });
});
