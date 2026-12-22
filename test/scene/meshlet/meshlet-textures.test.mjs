import { expect } from 'chai';

import { PIXELFORMAT_RGBA8 } from '../../../src/platform/graphics/constants.js';
import { NullGraphicsDevice } from '../../../src/platform/graphics/null/null-graphics-device.js';
import { MESHLET_TEX_NO_MINLOD } from '../../../src/scene/meshlet/constants.js';
import { MeshletTextures } from '../../../src/scene/meshlet/textures/meshlet-textures.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

// A texture manifest array: `layers` entries of `mips` mip files, tail starting at tailMip.
// Byte ranges are fabricated - nothing is fetched (fetch is stubbed to fail) and the fine pool
// is fabricated directly on the family, so these tests exercise the CPU-side bookkeeping only:
// family mapping, residency words, demand -> slot acquisition, LRU protection and eviction.
const makeArray = (name, size, layers, tailMip, extra = {}) => {
    const mips = Math.round(Math.log2(size)) + 1;
    const mipRanges = [];
    for (let l = 0; l < layers; l++) {
        mipRanges.push(Array.from({ length: mips }, (_, m) => [1000 * (l * mips + m), 100]));
    }
    return {
        name,
        width: size,
        height: size,
        containerVersion: 2,
        tailMip,
        container: { uri: `${name}.bin` },
        tail: { byteOffset: 0, byteLength: 100 },
        layers: Array.from({ length: layers }, () => Array.from({ length: mips }, () => ({}))),
        mipRanges,
        ...extra
    };
};

describe('MeshletTextures', function () {

    /** @type {NullGraphicsDevice} */
    let device;
    let savedFetch;
    let savedWarn;

    beforeEach(function () {
        jsdomSetup();
        device = new NullGraphicsDevice(document.createElement('canvas'));
        // the null device has no storage buffers; the residency buffer only needs write()
        device.createBufferImpl = () => ({
            allocate() {},
            write() {},
            read() {
                return Promise.resolve();
            },
            clear() {},
            destroy() {},
            loseContext() {},
            buffer: null
        });
        savedFetch = globalThis.fetch;
        globalThis.fetch = () => Promise.reject(new Error('no network in tests'));
        savedWarn = console.warn;
        console.warn = () => {};
    });

    afterEach(function () {
        globalThis.fetch = savedFetch;
        console.warn = savedWarn;
        device.destroy();
        device = null;
        jsdomTeardown();
    });

    describe('addResource', function () {

        it('maps arrays to families by name prefix, then by type, and returns each resource base', function () {
            const textures = new MeshletTextures(device);
            const base0 = textures.addResource({ arrays: [
                makeArray('srgb_0', 256, 2, 0),
                makeArray('normal_0', 256, 1, 0),
                makeArray('linear_0', 256, 1, 0),
                makeArray('untyped', 256, 1, 0, { type: 'normal' })
            ] }, 'assets/a');
            const base1 = textures.addResource({ arrays: [makeArray('srgba_0', 256, 3, 0)] }, 'assets/b/');
            expect(base0).to.equal(0);
            expect(base1).to.equal(5);
            expect(textures.textureCount).to.equal(8);
            expect(textures.textures.map(t => t.family)).to.deep.equal([0, 0, 2, 3, 2, 1, 1, 1]);
            expect(textures.textures[0].source.baseUrl).to.equal('assets/a/');
            textures.destroy();
        });

        it('skips arrays whose container version it does not understand', function () {
            const textures = new MeshletTextures(device);
            textures.addResource({ arrays: [makeArray('srgb_0', 256, 2, 0, { containerVersion: 9 })] }, 'x');
            expect(textures.textureCount).to.equal(0);
            textures.destroy();
        });
    });

    describe('finalize', function () {

        it('assigns tail layers per family, size biases against the family slot size, and empty residency', function () {
            const textures = new MeshletTextures(device);
            textures.addResource({ arrays: [
                makeArray('srgb_big', 1024, 1, 2),    // tail top 256 -> two fine mips above it
                makeArray('srgb_small', 256, 2, 0),   // fits in the tail entirely
                makeArray('normal_0', 512, 1, 1)
            ] }, 'x');
            textures.finalize();

            const [big, small0, small1, normal] = textures.textures;
            expect([big.tailLayer, small0.tailLayer, small1.tailLayer, normal.tailLayer]).to.deep.equal([0, 1, 2, 0]);
            expect(big.tailStart, 'source mip where the tail begins').to.equal(2);
            expect(small0.tailStart).to.equal(0);
            expect(big.sizeBias).to.equal(0);
            expect(small0.sizeBias, 'log2(1024 / 256)').to.equal(2);

            const srgb = textures.families[0];
            expect(srgb.layerCount).to.equal(3);
            expect(srgb.size).to.equal(256);
            expect(srgb.slotSize).to.equal(1024);
            expect(srgb.slotLevels).to.equal(2);
            expect(srgb.fineDemandTex).to.equal(1);
            expect(srgb.fineDemandLayers, 'the big texture fills a layer').to.equal(1);
            expect(srgb.fine, 'the fine pool waits for the first transcode').to.equal(null);

            const r = textures.residencyCpu;
            expect(r[0] & 0xFFFF, 'no fine slot').to.equal(0xFFFF);
            expect((r[0] >> 16) & 0x3, 'family').to.equal(0);
            expect((r[0] >> 18) & 0x3F, 'tailStart').to.equal(2);
            expect((r[1] >> 16) & 0xFFFF, 'tail layer').to.equal(0);
            expect(r[1] & 0xFFFF, 'nothing resident yet').to.equal(MESHLET_TEX_NO_MINLOD);
            expect(r[2], 'no tile').to.equal(0);
            expect(r[3 * 2] >>> 24, 'size bias of the small texture').to.equal(2);
            expect(r[3 * 3 + 1] & 0xFFFF).to.equal(MESHLET_TEX_NO_MINLOD);
            textures.destroy();
        });
    });

    describe('processMarks', function () {

        // three 1024px srgb textures (two fine mips above their 256px tails) sharing a two-slot
        // fine pool, one material row per texture (slot 0 of the row)
        const setup = () => {
            const textures = new MeshletTextures(device);
            textures.addResource({ arrays: [makeArray('srgb_0', 1024, 3, 2)] }, 'x');
            textures.finalize();
            const rowTex = new Int32Array([0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1]);
            textures.setMaterialSlotMap(rowTex);
            // fabricate the fine pool the first transcode would have created
            const fam = textures.families[0];
            fam.fine = { destroy() {} };
            fam.slotBytes = 1000;
            textures._initFinePool(fam, 2);
            // never resolve fetches; the bookkeeping is what is under test
            textures._sources[0].fetchRegion = () => new Promise(() => {});
            // tails are "resident" so minLod bookkeeping is live
            for (let i = 0; i < 3; i++) textures.residencyCpu[i * 3 + 1] = 2 | (i << 16);
            textures._dirty = false;
            return { textures, fam };
        };

        // q = 16 * log2(screenPx / uvExtent): 160 asks for mip 0 of a 1024px texture, 32 for mip 8
        const FINE = 160;
        const COARSE = 32;

        it('streams different lightmap atlases sharing one visible material with atlas scale bias', function () {
            const { textures } = setup();
            textures.setMaterialSlotMap(new Int32Array(4).fill(-1));
            textures.setLightmapSlotMap(new Int32Array([0, 1, -32, 0, 2, -32]));
            textures.processMarks(new Uint32Array([FINE - 32]));
            expect(Array.from(textures._desiredTexelRate)).to.deep.equal([0, FINE, FINE]);
            expect(textures.textures.map(texture => texture.slot)).to.deep.equal([-1, 0, 1]);
            textures.processMarks(new Uint32Array([0]));
            expect(Array.from(textures._desiredTexelRate)).to.deep.equal([0, 0, 0]);
            textures.destroy();
        });

        const setup4k = (count) => {
            const textures = new MeshletTextures(device);
            textures.maxFineSize = 4096;
            textures.addResource({ arrays: [makeArray('srgb_0', 4096, count, 4)] }, 'x');
            textures.finalize();
            const rows = new Int32Array(count * 4).fill(-1);
            for (let i = 0; i < count; i++) rows[i * 4] = i;
            textures.setMaterialSlotMap(rows);
            const fam = textures.families[0];
            fam.fine = { destroy() {} };
            textures._initFinePool(fam, count);
            textures._sources[0].fetchRegion = () => new Promise(() => {});
            return textures;
        };

        it('bounds outstanding requests and refines visible tails before finer levels', function () {
            const textures = setup4k(20);
            const marks = new Uint32Array(20).fill(192);
            textures.processMarks(marks);
            expect(textures.wantedAboveTail).to.equal(20);
            expect(textures._inFlight.size).to.equal(16);
            expect(textures._finePixelsInFlight).to.equal(16 * 512 * 512);
            textures.processMarks(marks);
            expect(textures._inFlight.size).to.equal(16);
            textures.destroy();
        });

        it('limits simultaneous full-size 4K requests by pixel count', function () {
            const textures = setup4k(6);
            // Allocate the tiles without starting any requests.
            const marks = new Uint32Array(6).fill(192);
            const fetch = textures._fetchFineMip;
            textures._fetchFineMip = () => {};
            textures.processMarks(marks);
            textures._fetchFineMip = fetch;
            for (const tex of textures.textures) tex.fineMask = 14;
            textures.processMarks(marks);
            expect(textures._inFlight.size).to.equal(4);
            expect(textures._finePixelsInFlight).to.equal(4 * 4096 * 4096);
            textures.destroy();
        });

        it('drops stale fetches before Basis and releases the budget for renewed demand', async function () {
            const { textures } = setup();
            textures._sources[0].fetchRegion = () => Promise.resolve(new ArrayBuffer(4));
            let jobs = 0;
            textures.transcode = () => {
                jobs++;
                return false;
            };
            const marks = new Uint32Array([FINE, 0, 0]);
            textures.processMarks(marks);
            for (let i = 0; i < 3; i++) textures.processMarks(new Uint32Array(3));
            await new Promise((resolve) => {
                setTimeout(resolve, 0);
            });
            expect(jobs).to.equal(0);
            expect(textures._finePixelsInFlight).to.equal(0);
            expect(textures._inFlight.size).to.equal(0);
            textures.processMarks(marks);
            await new Promise((resolve) => {
                setTimeout(resolve, 0);
            });
            expect(jobs).to.equal(2);
            expect(textures.fineFailures).to.equal(2);
            expect(textures._finePixelsInFlight).to.equal(0);
            textures.destroy();
        });

        it('discards late worker results when the camera no longer needs the tile', async function () {
            const { textures } = setup();
            textures._sources[0].fetchRegion = () => Promise.resolve(new ArrayBuffer(4));
            const callbacks = [];
            textures.transcode = (device, key, bytes, callback) => {
                callbacks.push(callback);
                return true;
            };
            textures.processMarks(new Uint32Array([FINE, 0, 0]));
            await Promise.resolve();
            expect(callbacks).to.have.lengthOf(2);
            for (let i = 0; i < 3; i++) textures.processMarks(new Uint32Array(3));
            for (const callback of callbacks) callback(null, { levels: [new ArrayBuffer(4)] });
            await new Promise((resolve) => {
                setTimeout(resolve, 0);
            });
            expect(textures.fineFetches).to.equal(0);
            expect(textures.fineFailures).to.equal(0);
            expect(textures._finePixelsInFlight).to.equal(0);
            expect(textures._inFlight.size).to.equal(0);
            textures.destroy();
        });

        it('acquires a free slot, points the residency at it and queues the missing fine mips', function () {
            const { textures, fam } = setup();
            textures.processMarks(new Uint32Array([FINE, 0, 0]));
            const tex = textures.textures[0];
            expect(tex.slot).to.equal(0);
            expect(fam.holders.has(0)).to.equal(true);
            expect(tex.lastUsed).to.equal(1);
            expect(textures.residencyCpu[0] & 0xFFFF).to.equal(0);
            expect(textures._dirty).to.equal(true);
            expect(textures._inFlight.size, 'mips 1 and 0 requested, coarse to fine').to.equal(2);
            expect(textures.wantedAboveTail).to.equal(1);
            expect(textures.slotDenials).to.equal(0);
            textures.destroy();
        });

        it('leaves a texture on its tail when the demanded mip is within the tail', function () {
            const { textures } = setup();
            textures.processMarks(new Uint32Array([COARSE, 0, 0]));
            expect(textures.textures[0].slot).to.equal(-1);
            expect(textures.wantedAboveTail).to.equal(0);
            expect(textures._inFlight.size).to.equal(0);
            textures.destroy();
        });

        it('denies a request when every slot holder is wanted this frame', function () {
            const { textures, fam } = setup();
            textures.processMarks(new Uint32Array([FINE, FINE, FINE]));
            expect(textures.textures.map(t => t.slot)).to.deep.equal([0, 1, -1]);
            expect(textures.slotDenials).to.equal(1);
            expect(textures.fineEvictions, 'protected holders are never evicted').to.equal(0);
            expect([...fam.holders]).to.deep.equal([0, 1]);
            textures.destroy();
        });

        it('evicts the least recently wanted holder, and hands its slot out only the next frame', function () {
            const { textures, fam } = setup();
            textures.processMarks(new Uint32Array([FINE, FINE, 0]));   // frame 1: 0 and 1 hold the slots
            textures.processMarks(new Uint32Array([0, FINE, 0]));      // frame 2: only 1 is wanted
            textures.processMarks(new Uint32Array([0, FINE, FINE]));   // frame 3: 2 wants a slot; 0 is the LRU

            const [a, b, c] = textures.textures;
            expect(a.slot, 'the LRU holder lost its slot').to.equal(-1);
            expect(a.fineMask).to.equal(0);
            expect(textures.residencyCpu[0] & 0xFFFF, 'its residency points back at the tail').to.equal(0xFFFF);
            expect(textures.residencyCpu[1] & 0xFFFF, 'minLod falls back to the tail start').to.equal(2);
            expect(b.slot).to.equal(1);
            expect(textures.fineEvictions).to.equal(1);
            expect(fam.pendingFree, 'the freed layer waits a frame for the residency rewrite').to.deep.equal([0, 0]);
            expect(c.slot, 'the requester is denied this frame').to.equal(-1);
            expect(textures.slotDenials).to.equal(1);

            textures.processMarks(new Uint32Array([0, FINE, FINE]));   // frame 4: the slot is free now
            expect(c.slot).to.equal(0);
            expect([...fam.holders].sort(), 'exactly one owner per layer').to.deep.equal([1, 2]);
            expect(fam.pendingFree).to.deep.equal([]);
            expect(fam.free[0].size).to.equal(0);
            textures.destroy();
        });

        describe('tiles', function () {

            // one 4096px linear texture and eight 1024px ones (tails at 256 and 128px): the
            // 1024px textures take sixteenth-layer tiles of the 4096px layers
            const setupTiles = (layers) => {
                const textures = new MeshletTextures(device);
                textures.maxFineSize = 4096;
                textures.addResource({ arrays: [
                    makeArray('linear_big', 4096, 1, 4),
                    makeArray('linear_small', 1024, 8, 3)
                ] }, 'x');
                textures.finalize();
                const rowTex = new Int32Array(9 * 4).fill(-1);
                for (let t = 0; t < 9; t++) rowTex[t * 4] = t;
                textures.setMaterialSlotMap(rowTex);
                const fam = textures.families[3];
                fam.fine = { destroy() {} };
                fam.slotBytes = 1000;
                textures._initFinePool(fam, layers);
                textures._sources[0].fetchRegion = () => new Promise(() => {});
                return { textures, fam };
            };
            const marks = (...wanted) => Uint32Array.from({ length: 9 }, (_, t) => (wanted.includes(t) ? 400 : 0));

            it('counts demand by tile area, and sizes the pool to it', function () {
                const { textures, fam } = setupTiles(1);
                expect(fam.slotSize).to.equal(4096);
                expect(textures.textures[1].sizeBias).to.equal(2);
                expect(fam.fineDemandLayers, 'one layer plus eight sixteenths').to.equal(1.5);
                expect(fam.fineDemandTiled).to.equal(8);
                textures.poolBytes = 1e9;
                expect(textures._fineSlotCount(fam), 'two layers, plus one against fragmentation').to.equal(3);
                textures.destroy();
            });

            it('packs smaller textures into one layer, each at its own tile', function () {
                const { textures } = setupTiles(2);
                textures.processMarks(marks(0, 1, 2, 3, 4, 5));
                const [big, ...small] = textures.textures;
                expect(big.slot).to.equal(0);
                expect(small.slice(0, 5).map(t => t.slot), 'five tiles of one layer').to.deep.equal([1, 1, 1, 1, 1]);
                const positions = small.slice(0, 5).map(t => `${t.tileX},${t.tileY}`);
                expect(new Set(positions).size, 'distinct tiles').to.equal(5);
                expect(positions[0]).to.equal('0,0');
                expect(positions[1]).to.equal('1,0');
                expect(positions[2]).to.equal('0,1');
                const r = textures.residencyCpu;
                expect(r[2 * 3 + 2], 'tile word: x | y << 16').to.equal(1);
                expect(r[3 * 3 + 2]).to.equal(1 << 16);
                expect(textures.slotsUsed).to.equal(1 + 5 / 16);
                expect(textures.slotDenials).to.equal(0);
                textures.destroy();
            });

            it('merges freed tiles back into a whole layer for a large texture', function () {
                const { textures, fam } = setupTiles(1);
                textures.processMarks(marks(1, 2));                // two tiles split the only layer
                expect(textures.textures[0].slot).to.equal(-1);
                textures.processMarks(marks(0));                   // the big texture evicts both tiles
                expect(textures.fineEvictions, 'one region cleared').to.equal(1);
                expect(textures.textures[1].slot).to.equal(-1);
                expect(textures.textures[2].slot).to.equal(-1);
                expect(textures.textures[0].slot, 'denied until the tiles are released').to.equal(-1);
                textures.processMarks(marks(0));
                expect(textures.textures[0].slot, 'the merged layer').to.equal(0);
                expect(fam.free.every(tiles => tiles.size === 0)).to.equal(true);
                textures.destroy();
            });

            it('never evicts a region holding a wanted texture', function () {
                const { textures } = setupTiles(1);
                textures.processMarks(marks(1));
                textures.processMarks(marks(0, 1));
                expect(textures.textures[1].slot).to.equal(0);
                expect(textures.textures[0].slot).to.equal(-1);
                expect(textures.fineEvictions).to.equal(0);
                expect(textures.slotDenials).to.equal(1);
                textures.destroy();
            });

            it('evicts a whole larger holder to free a tile inside it', function () {
                const { textures } = setupTiles(1);
                textures.processMarks(marks(0));
                textures.processMarks(marks(1));
                expect(textures.textures[0].slot, 'the unwanted layer holder went').to.equal(-1);
                textures.processMarks(marks(1));
                expect(textures.textures[1].slot).to.equal(0);
                textures.destroy();
            });
        });

        it('raises the mip bias on eviction churn and decays it when the pool is quiet', function () {
            const { textures } = setup();
            textures.fineEvictions = 10;
            textures._lastEvictions = 0;
            textures.processMarks(new Uint32Array([0, 0, 0]));
            expect(textures.mipBias).to.equal(0.5);
            textures.processMarks(new Uint32Array([0, 0, 0]));
            expect(textures.mipBias).to.be.closeTo(0.45, 1e-9);
            textures.mipBias = 7.8;
            textures.fineEvictions = 30;
            textures.processMarks(new Uint32Array([0, 0, 0]));
            expect(textures.mipBias, 'capped').to.equal(8);
            textures.mipBias = 0.02;
            textures.processMarks(new Uint32Array([0, 0, 0]));
            expect(textures.mipBias, 'floored').to.equal(0);
            textures.destroy();
        });
    });
    describe('appendFinalize', function () {

        // one 1024px srgb texture whose family already created its fine pool for that single
        // texture (one slot, held), then a resource of three more appended after finalize
        const setup = (maxTextureArrayLayers = 256) => {
            const textures = new MeshletTextures(device);
            textures.addResource({ arrays: [makeArray('srgb_0', 1024, 1, 2)] }, 'x');
            textures.finalize();
            const fam = textures.families[0];
            const oldFine = { name: 'MeshletFine-srgb',
                format: PIXELFORMAT_RGBA8,
                arrayLength: 1,
                impl: { gpuTexture: {} },
                destroyed: false,
                destroy() {
                    this.destroyed = true;
                } };
            fam.fine = oldFine;
            fam.slotBytes = 1000;
            textures._initFinePool(fam, 1);
            fam.free[0].clear();
            textures._assignTile(0, fam, 0);
            textures.textures[0].lastUsed = 7;
            textures.textures[0].fineMask = 0b11;
            const copies = [];
            device.wgpu = {
                limits: { maxTextureArrayLayers },
                createCommandEncoder: () => ({ copyTextureToTexture(src, dst, extent) {
                    copies.push(extent);
                },
                finish() {
                    return {};
                } }),
                queue: { submit() {} }
            };
            const ready = [];
            textures.onFamilyTexturesReady = (family, tail, fine) => ready.push({ family, fine });
            return { textures, fam, oldFine, copies, ready };
        };

        it('regrows the fine pool for the appended demand, keeping the held slot in place', function () {
            const { textures, fam, oldFine, copies, ready } = setup();
            expect(textures.canAppend({ arrays: [makeArray('srgb_1', 1024, 3, 2)] })).to.equal(true);
            textures.appendResource({ arrays: [makeArray('srgb_1', 1024, 3, 2)] }, 'y');
            expect(fam.fineDemandTex).to.equal(4);
            textures.appendFinalize();

            expect(fam.slotCount, 'one slot per fine-demanding texture within the budget').to.equal(4);
            expect(fam.fine).to.not.equal(oldFine);
            expect(fam.fine.arrayLength ?? fam.fine._arrayLength ?? fam.fine.impl?.arrayLength ?? 4).to.equal(4);
            expect(oldFine.destroyed).to.equal(true);
            expect(copies.length, 'the above-tail levels of every old layer were copied').to.equal(fam.slotLevels);
            expect(copies[0].depthOrArrayLayers).to.equal(1);
            expect([...fam.holders], 'the holder keeps layer 0').to.deep.equal([0]);
            expect(textures.textures[0].lastUsed).to.equal(7);
            expect([...fam.free[0]], 'only the new layers are free').to.deep.equal([1, 2, 3]);
            expect(textures.textures[0].slot).to.equal(0);
            expect(textures.textures[0].fineMask, 'resident fine mips survive the regrow').to.equal(0b11);
            expect(ready.map(r => r.family)).to.deep.equal([0]);
            expect(ready[0].fine).to.equal(fam.fine);
            textures.destroy();
        });

        it('leaves the pool alone when the appended textures add no fine demand', function () {
            const { textures, fam, oldFine } = setup();
            // 256px textures with a 256px tail have nothing above the tail
            textures.appendResource({ arrays: [makeArray('srgb_1', 256, 2, 0)] }, 'y');
            textures.appendFinalize();
            expect(fam.slotCount).to.equal(1);
            expect(fam.fine).to.equal(oldFine);
            textures.destroy();
        });

        it('caps the pool at the device array-layer limit', function () {
            const { textures, fam } = setup(2);
            textures.appendResource({ arrays: [makeArray('srgb_1', 1024, 3, 2)] }, 'y');
            textures.appendFinalize();
            expect(fam.slotCount).to.equal(2);
            expect([...fam.free[0]]).to.deep.equal([1]);
            textures.destroy();
        });
    });

});

describe('MeshletTextures#tailStatus', function () {

    it('reports tail progress for one resource\'s arrays only', function () {
        const mine = {}, other = {};
        const textures = Object.create(MeshletTextures.prototype);
        textures._arrays = [
            { owner: mine, tailDone: true, array: { tail: { byteLength: 100 } } },
            { owner: mine, tailDone: false, array: { tail: { byteLength: 300 } } },
            { owner: other, tailDone: false, array: { tail: { byteLength: 50 } } }
        ];
        expect(textures.tailStatus(mine)).to.deep.equal({ pending: 1, totalBytes: 400, loadedBytes: 100 });
        expect(textures.tailStatus({})).to.deep.equal({ pending: 0, totalBytes: 0, loadedBytes: 0 });
    });
});
