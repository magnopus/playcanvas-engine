import { expect } from 'chai';

import { createCutFixture } from './meshlet-cut-fixture.mjs';
import {
    MESHLET_BUCKET_MASKED, MESHLET_BUCKET_OPAQUE, MESHLET_DATA as M, MESHLET_DATA_U32S, MESHLET_FLAG_SLOPPY, MESHLET_NO_PARENT, MESHLET_REF_SLOT_SHIFT
} from '../../../src/scene/meshlet/constants.js';
import { buildMeshletGroups, collectFloorPages, MeshletCutData } from '../../../src/scene/meshlet/meshlet-cut-data.js';
import { buildCutTable } from '../../../src/scene/meshlet/meshlet-cut-table.js';

describe('meshlet replacement groups', function () {
    const makeDevice = () => ({
        buffers: new Set(),
        _vram: { sb: 0 },
        createBufferImpl: () => ({
            allocate() {},
            destroy() {},
            write(device, offset, data) {
                this.words = data.slice();
            }
        })
    });

    it('charges roots to the resolved material bucket without changing the baked meshlets', function () {
        const { meshlets, instances } = createCutFixture();
        const flags = meshlets[M.FLAGS];
        const table = buildCutTable(meshlets);
        const source = {
            count: meshlets.length / MESHLET_DATA_U32S,
            get: () => meshlets,
            done: () => {},
            cutTable: () => ({ table, pageBase: 0, bucket: MESHLET_BUCKET_MASKED })
        };
        const cut = new MeshletCutData(makeDevice(), source, instances);
        try {
            const words = cut.groups.impl.words;
            expect(words[words[0] + 5]).to.equal(MESHLET_BUCKET_MASKED);
            expect(meshlets[M.FLAGS]).to.equal(flags);
        } finally {
            cut.destroy();
        }
    });

    it('checks each shared page and parent representative once per replacement', function () {
        const { meshlets, instances } = createCutFixture();
        // Every meshlet shares a page, and the two coarse members share one parent.
        for (let m = 0; m < 10; m++) meshlets[m * MESHLET_DATA_U32S + M.PAGE] = 0;
        meshlets[5 * MESHLET_DATA_U32S + M.PARENT] = 8;
        const device = makeDevice();
        const cut = new MeshletCutData(device, meshlets, instances);
        try {
            const words = cut.groups.impl.words;
            const group0 = 1;
            expect(words[group0 + 1], 'unique ancestor count').to.equal(1);
            expect(words[group0 + 3], 'unique finer page count').to.equal(1);
            const roots = words[0];
            expect(words[roots + 3], 'unique root page count').to.equal(1);
            expect(words[roots + 4], 'root index cost').to.equal(6);
            expect(words[roots + 5], 'draw bucket of the root flags').to.equal(MESHLET_BUCKET_OPAQUE);
            // one chunk of both roots, each with its birth group (its own) and page ref
            const rootOwned = words[roots + 2] + words[roots + 3];
            const chunks = rootOwned + 1 + words[rootOwned];
            expect(Array.from(words.subarray(chunks, chunks + 6))).to.deep.equal([1, 2, 8, 0, 9, 0]);
        } finally {
            cut.destroy();
        }
    });

    it('stores the coarse cost each parent contributes to a replacement', function () {
        const { meshlets, instances } = createCutFixture();
        const device = makeDevice();
        const cut = new MeshletCutData(device, meshlets, instances);
        try {
            // Word 0 is the instance's root offset; group 4 starts at word 1 and replaces
            // coarse members 4 (under root 8) and 5 (under root 9) with 0 and 1. The header
            // carries the group's shared bounds, error, level and triangle size after its costs. Its children
            // follow its (empty) owned task list: each born in no group, alone on its page.
            const one = new Uint32Array(new Float32Array([1]).buffer)[0];
            const words = Array.from(cut.groups.impl.words.slice(1, 30));
            // both members have a unit sphere and one triangle: the side of a disc's area
            const size = new Uint32Array(new Float32Array([Math.sqrt(Math.PI)]).buffer)[0];
            expect(words).to.deep.equal([
                4, 2, 22, 2, 12, 6, 2, 2, 0, 0, 0, one, one, 1, size,
                8, 3, 1, 9, 3, 1,
                0, 1,
                0,
                2, MESHLET_NO_PARENT, 0 << MESHLET_REF_SLOT_SHIFT, MESHLET_NO_PARENT, 1 << MESHLET_REF_SLOT_SHIFT
            ]);
        } finally {
            cut.destroy();
        }
    });

    it('recovers all coarse members and cross-linked fine dependencies', function () {
        const { groups, roots } = buildMeshletGroups(createCutFixture().meshlets);
        expect(roots).to.deep.equal([8, 9]);
        expect(groups).to.deep.equal([
            { start: 4, count: 2, level: 1, children: [0, 1] },
            { start: 6, count: 2, level: 1, children: [2, 3] },
            { start: 8, count: 1, level: 2, children: [4, 6] },
            { start: 9, count: 1, level: 2, children: [5, 7] }
        ]);
    });

    it('rejects a coarse boundary inconsistent with the stored group bounds', function () {
        const { meshlets } = createCutFixture();
        meshlets[5 * MESHLET_DATA_U32S + M.GROUP_SPHERE] = 1;
        expect(() => buildMeshletGroups(meshlets)).to.throw('inconsistent error or bounds');
    });

    it('rejects cycles and parents outside the primitive', function () {
        for (const parent of [0, 100]) {
            const { meshlets } = createCutFixture();
            meshlets[M.PARENT] = parent;
            expect(() => buildMeshletGroups(meshlets)).to.throw('invalid parent');
        }
    });
});

describe('meshlet playable floor', function () {

    // fixture: G4 = {4,5} replaces {0,1}, G6 = {6,7} replaces {2,3}, G8 = {8} replaces {4,6},
    // G9 = {9} replaces {5,7}; roots 8 and 9; page = meshlet index
    const floor = (sloppy) => {
        const { meshlets } = createCutFixture();
        for (const m of sloppy) meshlets[m * MESHLET_DATA_U32S + M.FLAGS] |= MESHLET_FLAG_SLOPPY;
        const { groups } = buildMeshletGroups(meshlets);
        const pages = new Map();
        collectFloorPages(meshlets, groups, pages);
        return [...pages.keys()].sort((a, b) => (pages.get(b) - pages.get(a)) || (a - b));
    };

    it('is the roots alone when nothing is sloppy', function () {
        expect(floor([])).to.deep.equal([8, 9]);
    });

    it('refines a sloppy root down to its replaced clusters', function () {
        expect(floor([8])).to.deep.equal([8, 9, 4, 6]);
    });

    it('taints every coarser group built from sloppy clusters', function () {
        // G4 is sloppy, and both roots replace one of its clusters: all four paths down to
        // level 0 under G4 are needed, while G6's clean level 1 clusters stop there
        expect(floor([4])).to.deep.equal([8, 9, 4, 5, 6, 7, 0, 1]);
    });
});
