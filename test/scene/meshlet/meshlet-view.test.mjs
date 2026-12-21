import { expect } from 'chai';

import { makeBucketMaterials, makeComputeDevice, makeViewWorld } from './meshlet-test-utils.mjs';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { BoundingBox } from '../../../src/core/shape/bounding-box.js';
import { BUFFERUSAGE_COPY_SRC, FUNC_EQUAL, STENCILOP_REPLACE, STENCILOP_ZERO } from '../../../src/platform/graphics/constants.js';
import {
    CUT_BUDGET, MESHLET_BUCKET_COUNT, MESHLET_COLOR_MODE, MESHLET_COUNTER, MESHLET_COUNTER_U32S, MESHLET_VISIBLE_CELLS_BASE, RECORD_U32S, ROOT_LIST_U32S
} from '../../../src/scene/meshlet/constants.js';
import { MeshletCullShaders } from '../../../src/scene/meshlet/meshlet-cull-shaders.js';
import { MeshletShadowView } from '../../../src/scene/meshlet/meshlet-shadow-view.js';
import { MeshletView } from '../../../src/scene/meshlet/meshlet-view.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

const PAIRS = 1000;
const makeWorld = (device, overrides) => makeViewWorld(overrides);
const materials = makeBucketMaterials;

const counters = (indices, records) => {
    const data = new Uint32Array(MESHLET_COUNTER_U32S);
    data[MESHLET_COUNTER.RECORDS] = 0;
    data[MESHLET_COUNTER.RECORD_DEMAND] = records;
    indices.forEach((n, b) => {
        data[MESHLET_COUNTER.DEMAND_BASE + b] = n;
    });
    return data;
};

describe('MeshletView', function () {

    let device;
    let log;
    let shaders;
    let world;

    beforeEach(function () {
        jsdomSetup();
        ({ device, log } = makeComputeDevice());
        shaders = new MeshletCullShaders(device);
        world = makeWorld(device);
    });

    afterEach(function () {
        shaders.destroy();
        device.destroy();
        device = null;
        jsdomTeardown();
    });

    const makeView = (options = {}, w = world) => new MeshletView(device, w, null, { cullShaders: shaders, ...options });

    it('starts at the world\'s initial allocation, whatever the scene\'s worst case', function () {
        const view = makeView();
        expect(view.indexCapacity).to.deep.equal([300, 60, 30]);
        expect(view.recordCapacity).to.equal(100);
        view.destroy();
    });

    it('never grows its records or cut queue past the budget\'s ceilings', function () {
        const view = makeView({}, makeWorld(device, { recordCeiling: 150, cutQueueCeiling: 500 }));
        expect(view.recordCapacity).to.equal(100);
        expect(view.growRecordsBuffer(1000)).to.equal(true);
        expect(view.recordCapacity, 'grown to the ceiling, not to demand').to.equal(150);
        expect(view.growRecordsBuffer(5000)).to.equal(false);
        expect(view.cutQueueCapacity, 'starts no larger than its ceiling').to.equal(500);
        expect(view.growCutQueue(10000)).to.equal(false);
        view.destroy();
    });

    it('sizes its frame buffers from the layout constants and the world', function () {
        const view = makeView();
        const pairWords = Math.ceil(PAIRS / 32);
        // the counters, then the visible-cell list (one cell in the mock world) and no chunks
        expect(view.countersBuffer.byteSize).to.equal((MESHLET_VISIBLE_CELLS_BASE + 1) * 4);
        // the root list holds one entry per instance
        expect(view.rootListBuffer.byteSize).to.equal(7 * ROOT_LIST_U32S * 4);
        expect(view.rootListCapacity).to.equal(7);
        expect(view.recordCapacity, 'starts at the initial record count').to.equal(100);
        expect(view.recordsBuffer.byteSize).to.equal(100 * RECORD_U32S * 4);
        expect(view.selectedMeshletsBuffer.byteSize).to.equal(100 * 8);
        // pair bits, admission bits, then one off-frustum refinement flag per pair
        expect(view.claimBitsBuffer.byteSize).to.equal((Math.ceil((PAIRS * 2 + 7) / 32) + 2 * Math.ceil(7 / 32)) * 4, 'transient bits, then two persistent admission regions');
        expect(view.visBitsBuffer.byteSize).to.equal(pairWords * 4);
        expect(view.indexCapacity).to.deep.equal([300, 60, 30]);
        expect(view.indexBuffer.numIndices).to.equal(390);
        expect(view.meshInstances, 'three buckets, two phases').to.have.lengthOf(2 * MESHLET_BUCKET_COUNT);
        expect(view.meshInstances.map(mi => mi.material)).to.deep.equal([...world.litMaterials, ...world.litMaterials]);
        expect(view.meshInstances.every(mi => mi.getParameter('records').data === view.recordsBuffer)).to.equal(true);
        expect(view.meshInstances.every(mi => !mi.castShadows && !mi.cull)).to.equal(true);
        view.destroy();
    });

    it('starts a single-phase view on the shared placeholders with one set of instances', function () {
        const shared = { claim: { byteSize: 8, destroy() {} }, rootList: { byteSize: 7 * ROOT_LIST_U32S * 4, destroy() {} } };
        const view = makeView({
            singlePhase: true, castShadow: true, sharedClaimBits: shared.claim, sharedRootList: shared.rootList, initialIndexScale: 0.5
        });
        expect(view.visBitsBuffer).to.equal(world.dummyBits);
        expect(view.claimBitsBuffer).to.equal(shared.claim);
        expect(view.rootListBuffer).to.equal(shared.rootList);
        expect(view.indexCapacity).to.deep.equal([150, 30, 15]);
        expect(view.meshInstances).to.have.lengthOf(MESHLET_BUCKET_COUNT);
        expect(view.meshInstances.every(mi => mi.castShadows && mi.cull), 'casters keep cull on').to.equal(true);
        let destroyed = 0;
        shared.claim.destroy = shared.rootList.destroy = () => destroyed++;
        view.destroy();
        expect(destroyed, 'borrowed buffers survive the view').to.equal(0);
    });

    it('carries capacities and visibility bits across a rebuild, capped at the worst case', function () {
        const carry = { buffer: { byteSize: 40, bufferUsage: BUFFERUSAGE_COPY_SRC, impl: { buffer: 'old-bits' } }, words: 20 };
        const view = makeView({ capCarry: [5000, 10, 100], visCarry: carry });
        expect(view.indexCapacity, 'max(initial, carry) then min(worst)').to.deep.equal([3000, 60, 100]);
        expect(log.copies).to.have.lengthOf(1);
        expect(log.copies[0].src).to.equal('old-bits');
        expect(log.copies[0].size, 'min(carry words, own words, carry bytes / 4) * 4').to.equal(10 * 4);
        view.destroy();
    });

    it('scales the capacities down to the ceiling, preferring the view share when set', function () {
        const view = makeView({}, makeWorld(device, { indexCeiling: 195 }));
        expect(view.indexCapacity, 'half of every bucket').to.deep.equal([150, 30, 15]);
        view.indexShare = 39;
        const capacity = [100, 50, 45];
        expect(view._clampToCeiling(capacity)).to.equal(true);
        expect(capacity).to.deep.equal([20, 10, 9]);
        expect(view._clampToCeiling([1, 1, 1])).to.equal(false);
        view.destroy();
    });

    it('grows the index buffer to the demand, honouring maxIndices and the worst case', function () {
        const view = makeView();
        const first = view.indexBuffer;
        expect(view.growIndexBuffer([100, 10, 10]), 'nothing above the current capacity').to.equal(false);
        expect(view.indexBuffer).to.equal(first);
        expect(view.growIndexBuffer([600, 10, 10])).to.equal(true);
        expect(view.indexCapacity).to.deep.equal([600, 60, 30]);
        expect(view.indexBuffer).to.not.equal(first);
        expect(view._mesh.indexBuffer[0]).to.equal(view.indexBuffer);
        expect(view.growIndexBuffer([9999, 9999, 9999]), 'worst case caps every bucket').to.equal(true);
        expect(view.indexCapacity).to.deep.equal([3000, 600, 300]);

        world.maxIndices = 1950;
        const capped = makeView();
        capped.growIndexBuffer([3000, 600, 300]);
        expect(capped.indexCapacity, 'scaled to maxIndices').to.deep.equal([1500, 300, 150]);
        capped.destroy();
        view.destroy();
    });

    it('keeps the buffer at the ceiling when demand over it only shifts between buckets', function () {
        const view = makeView({}, makeWorld(device, { indexCeiling: 195 }));
        view.lastDemand = { indices: [900, 300, 100], records: 0, cutQueue: 0 };
        // the first growth takes the buffer to the ceiling
        view.indexCapacity = [100, 20, 10];
        expect(view.growIndexBuffer([900, 300, 100])).to.equal(true);
        expect(view.indexTotal()).to.equal(195);
        const atCeiling = view.indexBuffer;
        // demand still over the ceiling, split differently: the same total needs no new buffer
        view.lastDemand = { indices: [100, 900, 300], records: 0, cutQueue: 0 };
        expect(view.growIndexBuffer([100, 900, 300])).to.equal(false);
        expect(view.indexBuffer, 'not reallocated').to.equal(atCeiling);
        expect(view.indexTotal()).to.equal(195);
        view.destroy();
    });

    it('shrinks only after a sustained low, never below the initial allocation', function () {
        const view = makeView();
        view.growIndexBuffer([3000, 600, 300]);
        view.shrinkFrames = 3;
        const demand = [100, 10, 5];
        const target = [160, 16, 8];
        expect(view.shrinkIndexBuffer(demand, target)).to.equal(false);
        expect(view.shrinkIndexBuffer(demand, target)).to.equal(false);
        expect(view.shrinkIndexBuffer([3000, 0, 0], target), 'demand back up resets the streak').to.equal(false);
        expect(view.shrinkIndexBuffer(demand, target)).to.equal(false);
        expect(view.shrinkIndexBuffer(demand, target)).to.equal(false);
        expect(view.shrinkIndexBuffer(demand, target)).to.equal(true);
        expect(view.indexCapacity, 'max(target, world initial)').to.deep.equal([300, 60, 30]);
        view.destroy();
    });

    it('grows a shadow bucket when refunds hide a failed reservation', async function () {
        const view = makeView({ singlePhase: true, castShadow: true });
        const data = counters([100, 10, 10], 10);
        data[CUT_BUDGET.OVERFLOW_BASE] = 340;
        view.readbackPool.read = () => Promise.resolve(data);
        view.monitorIndexDemand();
        await Promise.resolve();
        expect(view.lastDemand.indices).to.deep.equal([340, 10, 10]);
        view.applyPendingGrowth();
        expect(view.indexCapacity[0]).to.be.at.least(340);
        view.destroy();
    });

    it('sizes the index buffer to the hybrid raster\'s hardware subset, and back to the whole cut', async function () {
        const big = makeWorld(device, { indexCapacity: [400000, 60000, 30000], indexWorst: [4000000, 600000, 300000], indexCeiling: 1e7 });
        const view = makeView({}, big);
        let binds = 0;
        view.culler.bindIndexState = () => binds++;
        const readback = (hw, extra = {}) => {
            const data = counters([200000, 20000, 10000], 90);
            hw.forEach((n, b) => {
                data[MESHLET_COUNTER.HW_DEMAND_BASE + b] = n;
            });
            data[MESHLET_COUNTER.SW_DEMOTED] = extra.demoted ?? 0;
            data[MESHLET_COUNTER.DROPPED] = extra.dropped ?? 0;
            view.readbackPool.read = () => Promise.resolve(data);
        };
        const full = view.indexBuffer;
        expect(view.indexAllocations).to.equal(1);

        // entering keeps the buffer until a hybrid frame's demand is read
        view.applyPendingGrowth(true);
        expect(view.hwIndexSizing).to.equal(true);
        expect(view.indexBuffer).to.equal(full);
        expect(view.hwIndexCapacity).to.deep.equal([400000, 60000, 30000]);
        // a readback of a hardware frame does not size it
        readback([0, 0, 0]);
        view.monitorIndexDemand();
        await Promise.resolve();
        view.applyPendingGrowth(true);
        expect(view.indexBuffer).to.equal(full);

        // a hybrid frame's: each bucket drops to demand * growTo (floored)
        view.swRaster = true;
        readback([100000, 10, 9000], { demoted: 3, dropped: 1 });
        view.monitorIndexDemand();
        await Promise.resolve();
        expect(view.lastDemand.hwValid).to.equal(true);
        expect(view.lastDemand.demoted).to.equal(3);
        expect(view.lastDemand.dropped).to.equal(1);
        binds = 0;
        view.applyPendingGrowth(true);
        // the floor of buckets 1 and 2 is past the cut's own ranges, which bound them
        expect(view.hwIndexCapacity).to.deep.equal([160000, 60000, 30000]);
        expect(view.indexCapacity, 'the cut keeps its capacity').to.deep.equal([400000, 60000, 30000]);
        expect(view.indexBuffer).to.not.equal(full);
        expect(view.indexBuffer.numIndices).to.equal(160000 + 60000 + 30000);
        expect(binds).to.equal(1);
        expect(view.indexAllocations).to.equal(2);

        // demand rising past growAt grows by the step; within the band nothing moves
        readback([120000, 10, 9000]);
        view.monitorIndexDemand();
        await Promise.resolve();
        view.applyPendingGrowth(true);
        expect(view.indexAllocations).to.equal(3);
        expect(view.hwIndexCapacity[0]).to.be.at.least(192000);
        readback([130000, 10, 9000]);
        view.monitorIndexDemand();
        await Promise.resolve();
        view.applyPendingGrowth(true);
        expect(view.indexAllocations).to.equal(3);

        // leaving restores the whole cut's ranges before the frame encodes
        view.applyPendingGrowth(false);
        expect(view.hwIndexSizing).to.equal(false);
        expect(view.hwIndexCapacity).to.equal(view.indexCapacity);
        expect(view.indexBuffer.numIndices).to.equal(490000);
        view.destroy();
    });

    it('shrinks a hardware subset bucket that grew and came back while another stays steady', async function () {
        const big = makeWorld(device, { indexCapacity: [4000000, 600000, 300000], indexWorst: [4000000, 600000, 300000], indexCeiling: 1e8 });
        const view = makeView({}, big);
        view.shrinkFrames = 3;
        view.swRaster = true;
        const step = async (hw) => {
            const data = counters([200000, 20000, 10000], 90);
            hw.forEach((n, b) => {
                data[MESHLET_COUNTER.HW_DEMAND_BASE + b] = n;
            });
            view.readbackPool.read = () => Promise.resolve(data);
            view.monitorIndexDemand();
            await Promise.resolve();
            view.applyPendingGrowth(true);
        };
        // sized tight: the steady masked bucket then sits at 1 / growTo occupancy for good
        await step([100000, 100000, 100000]);
        expect(view.hwIndexCapacity).to.deep.equal([160000, 160000, 160000]);
        // the opaque bucket's demand rises and returns
        await step([2000000, 100000, 100000]);
        const grown = view.hwIndexCapacity[0];
        expect(grown).to.be.at.least(3200000);
        expect(view.hwIndexCapacity[2], 'a steady bucket keeps its range').to.equal(160000);
        const allocations = view.indexAllocations;
        await step([100000, 100000, 100000]);
        await step([100000, 100000, 100000]);
        expect(view.hwIndexCapacity[0], 'not before shrinkFrames').to.equal(grown);
        await step([100000, 100000, 100000]);
        expect(view.hwIndexCapacity).to.deep.equal([160000, 160000, 160000]);
        expect(view.indexAllocations).to.equal(allocations + 1);
        // at its target, a bucket never counts as shrinkable: no further reallocation
        await step([100000, 100000, 100000]);
        await step([100000, 100000, 100000]);
        await step([100000, 100000, 100000]);
        await step([100000, 100000, 100000]);
        expect(view.indexAllocations).to.equal(allocations + 1);
        view.destroy();
    });

    it('records demand from the readback and applies growth only at the top of a frame', async function () {
        const view = makeView();
        const bound = { index: 0, record: 0 };
        view.culler.bindIndexState = () => bound.index++;
        view.culler.bindRecordState = () => bound.record++;
        let resolveRead;
        view.readbackPool.read = (buffer, offset, size, data) => {
            expect(buffer).to.equal(view.countersBuffer);
            expect(size).to.equal(MESHLET_COUNTER_U32S * 4);
            return new Promise((resolve) => {
                resolveRead = () => resolve(counters([250, 10, 10], 90));
            });
        };
        view.monitorIndexDemand();
        view.monitorIndexDemand();
        expect(view._countersReadBusy, 'one readback in flight at a time').to.equal(true);
        const before = view.indexBuffer;
        resolveRead();
        await Promise.resolve();
        expect(view.lastDemand).to.deep.equal({
            indices: [250, 10, 10], records: 90, cutQueue: 0, hwIndices: [0, 0, 0], hwValid: false, demoted: 0, dropped: 0
        });
        expect(view.indexBuffer, 'no swap from the callback').to.equal(before);
        expect(view.indexDemand()).to.equal(270);
        expect(view.indexPressure()).to.be.closeTo(270 / 100000, 1e-9);

        view.applyPendingGrowth();
        // bucket 0 above growAt wants demand * growTo (400), and the buffer grows by at least
        // INDEX_GROW_STEP of its 390 total, so creeping demand does not reallocate every frame
        expect(view.indexCapacity, 'bucket 0 above growAt: grows by the step').to.deep.equal([542, 60, 30]);
        expect(bound.index).to.equal(1);
        expect(view.recordCapacity, 'records above growAt too').to.equal(144);
        expect(view.selectedMeshletsBuffer.byteSize).to.equal(144 * 8);
        expect(bound.record).to.equal(1);
        view.applyPendingGrowth();
        expect(bound.index, 'demand consumed').to.equal(1);
        view.destroy();
    });

    it('moves capacity between the buckets in place when the buffer already holds every target', async function () {
        const view = makeView();
        let bound = 0;
        view.culler.bindIndexState = () => bound++;
        // 390 indices as [300, 60, 30]; bucket 2 fills up while bucket 0 is nearly idle
        view.readbackPool.read = () => Promise.resolve(counters([20, 10, 150], 0));
        view.monitorIndexDemand();
        await Promise.resolve();
        const before = view.indexBuffer;
        view.applyPendingGrowth();
        expect(view.indexBuffer, 'same buffer').to.equal(before);
        expect(view.indexTotal()).to.be.at.most(390);
        expect(view.indexCapacity[2], 'bucket 2 holds its demand * growTo').to.be.at.least(240);
        expect(bound).to.be.at.least(1);
        view.destroy();
    });

    it('grows within the ceiling when rejected roots are the only demand', async function () {
        const view = makeView();
        view.indexShare = 1000;
        // the root admission counts rejected roots as demand, though nothing drew
        view.readbackPool.read = () => Promise.resolve(counters([2000, 0, 0], 200));
        view.monitorIndexDemand();
        await Promise.resolve();
        expect(view.indexDemand()).to.equal(2000);
        view.applyPendingGrowth();
        expect(view.indexTotal()).to.be.greaterThan(390).and.at.most(1000);
        expect(view.recordCapacity).to.equal(320);
        view.destroy();
    });

    it('reads the root admission counters back with the demand', async function () {
        const view = makeView();
        const data = counters([500, 0, 0], 0);
        data[MESHLET_COUNTER.ROOT_ADMITTED_BASE] = 300;
        data[MESHLET_COUNTER.ROOT_REJECTED_BASE + 2] = 40;
        data[MESHLET_COUNTER.ROOT_CANDIDATES] = 9;
        data[MESHLET_COUNTER.ROOT_REJECTED_INSTANCES] = 2;
        data[MESHLET_COUNTER.ROOT_UNREADY_INSTANCES] = 3;
        data[MESHLET_COUNTER.ROOT_SUBPIXEL] = 4;
        data[MESHLET_COUNTER.ROOT_OCCLUDED] = 5;
        view.readbackPool.read = () => Promise.resolve(data);
        view.monitorIndexDemand();
        await Promise.resolve();
        expect(view.lastRoots).to.deep.equal({
            admitted: [300, 0, 0], rejected: [0, 0, 40], candidates: 9, rejectedInstances: 2, unready: 3, subpixel: 4, occluded: 5, waiting: 0
        });
        view.destroy();
    });

    it('measures LOD pressure above the roots, and holds it while roots are rejected', function () {
        const view = makeView();
        view.indexShare = 1000;
        view.lastDemand = { indices: [900, 0, 0], records: 0 };
        view.lastRoots.admitted = [500, 0, 0];
        expect(view.indexPressure(), 'refinement 400 of the 500 above the roots').to.be.closeTo(0.8, 1e-9);
        view.lastDemand = { indices: [1500, 0, 0], records: 0 };
        view.lastRoots.rejected = [200, 0, 0];
        view.lastRoots.rejectedInstances = 1;
        expect(view.indexPressure(), 'coarsening cannot help rejected roots').to.equal(0.7);
        view.destroy();
    });

    it('re-divides a capacity at its ceiling between the buckets by their demand', function () {
        const view = makeView();
        view.indexShare = 390;
        expect(view.indexCapacity).to.deep.equal([300, 60, 30]);
        expect(view._resliceBuckets([300, 62, 29]), 'small swings leave the ranges alone').to.equal(false);
        expect(view._resliceBuckets([30, 60, 300])).to.equal(true);
        expect(view.indexTotal()).to.be.at.most(390);
        expect(view.indexCapacity[2]).to.be.greaterThan(view.indexCapacity[0]);
        // below the ceiling the buffer grows instead
        view.indexShare = 100000;
        expect(view._resliceBuckets([300, 60, 30])).to.equal(false);
        view.destroy();
    });

    it('gates the hybrid raster\'s lit shade by depth unless asked for the stencil, and draws each phase\'s resolves indirectly', function () {
        const [exportMat, exportMat2, depth] = materials();
        const [stencil, pick] = materials();
        const lit = makeWorld(device, {
            colorMode: MESHLET_COLOR_MODE.LIT,
            swExportMaterials: [exportMat, exportMat2],
            litResolveMaterials: { depth, stencil, pick }
        });
        const view = makeView({}, lit);
        const first = view.ensureSwResolve();
        expect(view.ensureSwResolve(), 'created once').to.equal(first);
        expect(first.map(mi => mi.material)).to.deep.equal([exportMat, exportMat2]);
        const last = view.swResolveLast;
        expect(last).to.have.lengthOf(2);

        // by depth: nothing touches the stencil, as in hardware
        view.setSwShade(false);
        expect(last.every(mi => mi.material === depth)).to.equal(true);
        expect([...first, ...last, ...view.meshInstances].every(mi => !mi.stencilFront && !mi.stencilBack)).to.equal(true);

        // by stencil: the export marks the phase, the buckets and the shade zero it
        view.setSwShade(true);
        expect(last.every(mi => mi.material === stencil)).to.equal(true);
        first.forEach((mi, i) => {
            expect(mi.stencilFront.ref).to.equal(i + 1);
            expect(mi.stencilFront.zpass).to.equal(STENCILOP_REPLACE);
        });
        last.forEach((mi, i) => {
            expect(mi.stencilFront.func).to.equal(FUNC_EQUAL);
            expect(mi.stencilFront.ref).to.equal(i + 1);
            expect(mi.stencilFront.zpass).to.equal(STENCILOP_ZERO);
        });
        expect(view.meshInstances.every(mi => mi.stencilFront?.zpass === STENCILOP_ZERO)).to.equal(true);
        const params = first[0].stencilFront;
        view.setSwShade(true);
        expect(first[0].stencilFront, 'no allocation while the gate holds').to.equal(params);
        view.setSwShade(false);
        expect([...first, ...last, ...view.meshInstances].every(mi => !mi.stencilFront)).to.equal(true);

        // a phase's export and shade draw from the slot its software raster args write
        device.supportsIndirectDraw = true;
        view.setSwResolveDraw(2, 5);
        expect(first[1].getDrawCommands(null)?.slotIndex).to.equal(5);
        expect(last[1].getDrawCommands(null)?.slotIndex).to.equal(5);
        expect(first[0].getDrawCommands(null)).to.equal(undefined);
        view.destroy();
    });

    it('swaps the bucket materials only when the world changes them', function () {
        const view = makeView();
        const debug = materials();
        world.bucketMaterials = debug;
        view.syncMaterials();
        expect(view.meshInstances.map(mi => mi.material)).to.deep.equal([...debug, ...debug]);
        view.destroy();
    });
});

describe('MeshletShadowView', function () {

    let device;
    let shaders;
    let world;

    beforeEach(function () {
        jsdomSetup();
        ({ device } = makeComputeDevice());
        shaders = new MeshletCullShaders(device);
        world = makeWorld(device);
    });

    afterEach(function () {
        shaders.destroy();
        device.destroy();
        device = null;
        jsdomTeardown();
    });

    it('is a single-phase caster view routed to its own shadow camera and always lit', function () {
        const shadowCamera = {};
        const sceneCamera = {};
        const renderData = { shadowCamera };
        const light = { getRenderData: (camera, face) => ((camera === sceneCamera && face === 1) ? renderData : null) };
        world.bucketMaterials = materials(); // debug colour mode
        const view = new MeshletShadowView(device, world, light, 1, sceneCamera, { cullShaders: shaders });
        expect(view.singlePhase).to.equal(true);
        expect(view.meshInstances).to.have.lengthOf(MESHLET_BUCKET_COUNT);
        expect(view.meshInstances.map(mi => mi.material), 'lit, never the debug set').to.deep.equal(world.litMaterials);
        expect(view.shadowCamera).to.equal(shadowCamera);
        expect(view.meshInstances[0].isVisibleFunc(shadowCamera)).to.equal(true);
        expect(view.meshInstances[0].isVisibleFunc({})).to.equal(false);

        const aabb = new BoundingBox(new Vec3(1, 2, 3), new Vec3(4, 5, 6));
        view.setCasterBounds(aabb);
        expect(view.meshInstances.every(mi => mi._customAabb.center.equals(aabb.center) && mi._customAabb.halfExtents.equals(aabb.halfExtents))).to.equal(true);
        view.destroy();
    });
});
