import { expect } from 'chai';

import { MeshletBudgetManager } from '../../../src/scene/meshlet/meshlet-budget-manager.js';

// A fake streaming residency: the manager only reads counters and the in-flight set.
const makeResidency = () => ({ droppedNoSlot: 0, evictedPages: 0, fetchedPages: 0, lastMissingWanted: 0, inFlight: new Set() });

describe('MeshletBudgetManager', function () {

    it('coarsens fast while index demand is starved, whether or not the world streams', function () {
        const manager = new MeshletBudgetManager();
        manager.update(null, 0.9);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseFast, 1e-9);
        manager.update(makeResidency(), 0.9);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseFast ** 2, 1e-9);
    });

    it('holds in the band between eased and starved, and eases a resident world back once eased', function () {
        const manager = new MeshletBudgetManager();
        manager.pressureScale = 4;
        manager.update(null, 0.7);
        expect(manager.pressureScale, 'held').to.equal(4);
        manager.update(null, 0.5);
        expect(manager.pressureScale, 'decays rather than snapping back into the overflow').to.be.closeTo(4 * manager.decay, 1e-9);
        for (let i = 0; i < 10000; i++) manager.update(null, 0.5);
        expect(manager.pressureScale).to.equal(1);
    });

    it('coarsens fast on a hard denial and gently on eviction churn', function () {
        const manager = new MeshletBudgetManager();
        const residency = makeResidency();
        manager.update(residency);
        residency.droppedNoSlot = 1;
        manager.update(residency);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseFast, 1e-9);
        residency.evictedPages += manager.churnTolerance + 1;
        manager.update(residency);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseFast * manager.raiseSlow, 1e-9);
        residency.evictedPages += manager.churnTolerance;   // tolerated turnover: hold
        manager.update(residency);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseFast * manager.raiseSlow, 1e-9);
    });

    it('decays toward 1 only while nothing is evicted, denied or index-tight', function () {
        const manager = new MeshletBudgetManager();
        const residency = makeResidency();
        manager.pressureScale = 2;
        manager.update(residency, 0);
        expect(manager.pressureScale).to.be.closeTo(2 * manager.decay, 1e-9);
        manager.update(residency, 0.7);
        expect(manager.pressureScale, 'index-tight holds').to.be.closeTo(2 * manager.decay, 1e-9);
        manager.pressureScale = 1.001;
        manager.update(residency, 0);
        expect(manager.pressureScale, 'floored at 1').to.equal(1);
    });

    it('treats a pool as wedged only after the signature persists for wedgeFrames', function () {
        const manager = new MeshletBudgetManager();
        const residency = makeResidency();
        residency.lastMissingWanted = 5;   // outstanding demand, nothing moving, nothing in flight
        manager.update(residency);
        for (let i = 2; i < manager.wedgeFrames; i++) manager.update(residency);   // wedgeFrames - 1 ticks in total
        expect(manager.pressureScale, 'transient readback gaps look wedged too').to.equal(1);
        manager.update(residency);
        expect(manager.pressureScale).to.be.closeTo(manager.raiseSlow, 1e-9);
        // any movement resets the streak
        residency.fetchedPages = 1;
        manager.update(residency);
        expect(manager._wedgeFrames).to.equal(0);
    });

    it('never exceeds maxScale', function () {
        const manager = new MeshletBudgetManager();
        for (let i = 0; i < 500; i++) manager.update(null, 1);
        expect(manager.pressureScale).to.equal(manager.maxScale);
    });

    it('takes residency deltas against fresh counters after a reset', function () {
        const manager = new MeshletBudgetManager();
        const residency = makeResidency();
        residency.evictedPages = 100;
        manager.update(residency, 0);
        const scale = manager.pressureScale;
        manager.reset();
        // a rebuilt world's residency counts from zero: 3 evictions are 3, not -97
        const rebuilt = makeResidency();
        rebuilt.evictedPages = manager.churnTolerance + 1;
        manager.update(rebuilt, 0);
        expect(manager.pressureScale).to.be.closeTo(scale * manager.raiseSlow, 1e-9);
    });

    it('reports an infeasible budget after a streak of pinned, short frames', function () {
        const manager = new MeshletBudgetManager();
        expect(manager.checkFeasible(2, 0, 2), 'not pinned at maxScale').to.equal(false);
        expect(manager.checkFeasible(2, 0, 2)).to.equal(false);
        manager.pressureScale = manager.maxScale;
        expect(manager.checkFeasible(0.5, 3, 2)).to.equal(false);
        expect(manager.checkFeasible(0.5, 3, 2), 'pages short for 2 frames').to.equal(true);
        expect(manager.checkFeasible(2, 0, 2), 'the streak restarts after a report').to.equal(false);
    });

    it('adapts dense faces independently within the share left by the camera', function () {
        const manager = new MeshletBudgetManager();
        const view = demand => ({
            demand,
            growTo: 1.6,
            light: { _shadowResolution: 16 },
            indexDemand() {
                return this.demand;
            },
            indexPressure() {
                return this.demand / this.indexShare;
            }
        });
        const camera = view(4000);
        const dense = view(2000);
        const sparse = view(100);
        const cameras = new Map([[{}, camera]]);
        const distribute = () => manager.distributeIndexBudget(24000, cameras, [dense, sparse], null);
        distribute();
        expect(dense.indexShare).to.equal(3200);
        expect(sparse.indexShare).to.equal(2048);
        dense.demand = 30000;
        distribute();
        expect(camera.indexShare).to.equal(8000);
        expect(camera.indexShare + dense.indexShare + sparse.indexShare).to.be.at.most(24000);
        expect(manager.shadowIndexRatio).to.be.above(1);
        dense.demand = 100;
        distribute();
        expect(dense.indexShare).to.equal(2048);
    });

    it('budgets a point face against the actual atlas as it is assigned and resized', function () {
        const manager = new MeshletBudgetManager();
        const camera = { renderTarget: null };
        const face = {
            light: { _shadowResolution: 1024 },
            renderData: { shadowCamera: camera, shadowViewport: { z: 1 / 6, w: 1 / 6 } },
            indexShare: 0,
            indexDemand: () => 800000,
            indexPressure() {
                return this.indexDemand() / this.indexShare;
            }
        };
        const distribute = () => manager.distributeIndexBudget(4000000, new Map(), [face], 8);
        distribute();
        expect(face.indexShare).to.equal(Math.floor(1024 * 1024 * 8 / 36));
        camera.renderTarget = { width: 2048, height: 2048 };
        distribute();
        expect(face.indexShare).to.equal(Math.floor(2048 * 2048 * 8 / 36));
        expect(manager.shadowIndexRatio).to.be.below(1);
        camera.renderTarget = { width: 2048, height: 1024 };
        distribute();
        expect(face.indexShare).to.equal(Math.floor(2048 * 1024 * 8 / 36));
    });

    it('caps a shadow face\'s index share at its texels', function () {
        const manager = new MeshletBudgetManager();
        const view = (demand, extra = {}) => ({
            indexShare: 0,
            indexDemand: () => demand,
            indexPressure() {
                return demand / this.indexShare;
            },
            ...extra
        });
        const camera = view(100);
        const face = view(5000, { pressureScale: 1, light: { _shadowResolution: 16 }, renderData: { shadowViewport: { z: 0.5, w: 0.5 } } });
        manager.distributeIndexBudget(10000, new Map([[{}, camera]]), [face], 2);
        expect(face.indexShare, '2 indices for each of its 8x8 texels').to.equal(128);
        expect(manager.shadowIndexRatio).to.be.closeTo(5000 / 128, 1e-9);
        manager.updateShadowPressure([face]);
        expect(face.pressureScale).to.be.above(1);
        expect(manager.shadowPressureScale).to.equal(face.pressureScale);
    });
});
