import { expect } from 'chai';

import {
    MeshletShadowCache, shadowLevelCount, SHADOW_FOG_BIT, SHADOW_GRID, SHADOW_INTERIOR, SHADOW_LEVELS, SHADOW_PAGES, SHADOW_PITCH, SHADOW_PLANE
} from '../../../src/scene/meshlet/meshlet-shadow-cache.js';

describe('MeshletShadowCache', function () {
    const width = SHADOW_INTERIOR * SHADOW_PITCH;

    it('covers the far plane at the requested pitch even with wide frustum corners', function () {
        expect(shadowLevelCount(1, 0.1, 1)).to.equal(1);
        expect(shadowLevelCount(1000, 0.1, 1)).to.equal(8);
        expect(shadowLevelCount(60000, 0.1, 1)).to.equal(14);
        const count = shadowLevelCount(60000, 0.001, 2);
        const radius = (SHADOW_GRID / 2 - 1) * width * (1 << (count - 1));
        expect(radius).to.be.at.least(120000);
        expect(radius / 2).to.be.below(120000);
        expect(shadowLevelCount(1e9, 1, 1)).to.equal(SHADOW_LEVELS);
    });

    it('uses spare slots for fog without inflating pixel counts or displacing surfaces', function () {
        const cache = new MeshletShadowCache(2, 1);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts[0] = SHADOW_FOG_BIT;
        counts[1] = SHADOW_FOG_BIT + 5;
        cache.update(counts, 0, 0, true);
        expect(cache).to.include({ receivers: 5, fallback: 5, pages: 2 });
        expect(cache.resident[1]).to.equal(1);
        cache.update(counts, 0, 0, true);
        expect(cache.resident[0]).to.equal(1);
        counts[2] = 1;
        cache.update(counts, 0, 0, true);
        expect(cache.resident[0]).to.equal(0);
        expect(cache.resident[2]).to.equal(1);
        expect(cache).to.include({ receivers: 6, fallback: 1, pages: 2 });
        cache.update(counts, 0, 0, true);
        expect(cache.updates).to.equal(0);
    });

    it('reports fallback before refresh, favours coverage and keeps levels distinct', function () {
        const cache = new MeshletShadowCache(2, 1);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts[1] = 3;
        counts[SHADOW_PLANE + 1] = 15;
        counts[SHADOW_PAGES] = 2;
        cache.update(counts, 0, 0);
        expect(cache).to.include({ receivers: 20, pages: 2, newPages: 2, missing: 2, updates: 1, fallback: 20 });
        expect(cache.pixels[1]).to.equal(15);
        cache.update(counts, 0, 0);
        expect(cache).to.include({ newPages: 0, missing: 1, fallback: 5 });
        cache.update(counts, 0, 0);
        expect(cache).to.include({ missing: 0, fallback: 2, size: 2 });
    });

    it('retains overlapping negative tiles and rejects aliasing in either direction', function () {
        const cache = new MeshletShadowCache(2, 2);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts[SHADOW_PLANE - 1] = 1;
        cache.update(counts, 0, 0);
        expect(cache.x[SHADOW_PLANE - 1]).to.equal(-1);
        cache.update(counts, -width, width);
        expect(cache.missing).to.equal(0);
        cache.update(counts, -SHADOW_GRID * width, width);
        expect(cache).to.include({ missing: 1, newPages: 1, size: 1 });
        cache.update(counts, -SHADOW_GRID * width, SHADOW_GRID * width);
        expect(cache).to.include({ missing: 1, newPages: 1, size: 1 });
    });

    it('evicts the oldest idle tile, preserves requested tiles and tracks reuse gaps', function () {
        const cache = new MeshletShadowCache(2, 2);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts[0] = 1;
        cache.update(counts, 0, 0);
        counts[0] = 0;
        counts[1] = 1;
        cache.update(counts, 0, 0);
        counts[1] = 0;
        counts[2] = 1;
        cache.update(counts, 0, 0);
        counts[0] = counts[1] = 1;
        cache.update(counts, 0, 0);
        expect(cache).to.include({ pages: 3, newPages: 2, missing: 1, updates: 0, reused: 1, reuseGap: 1, size: 2 });
        cache.reset();
        cache.update(counts, 0, 0);
        expect(cache).to.include({ missing: 3, newPages: 3, updates: 2 });
    });

    it('refreshes streamed geometry in place even when coverage order reverses', function () {
        const cache = new MeshletShadowCache(3, 2);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts.set([30, 20, 10]);
        cache.update(counts, 0, 0);
        cache.update(counts, 0, 0);
        const slots = cache.slots.slice(0, 3);
        const before = cache.tickets[2];
        cache.refresh();
        counts.set([10, 20, 30]);
        cache.update(counts, 0, 0);
        expect(cache).to.include({ updates: 2, size: 3, missing: 0, fallback: 0 });
        expect([...cache.candidates.slice(0, 2)]).to.deep.equal([2, 1]);
        expect(cache.slots.slice(0, 3)).to.deep.equal(slots);
        cache.reject(2, before);
        expect(cache.retries[2]).to.equal(0);
        cache.reject(2, cache.tickets[2]);
        cache.update(counts, 0, 0);
        expect(cache).to.include({ updates: 1, size: 3, missing: 0, fallback: 0 });
        expect(cache.candidates[0]).to.equal(2);
        expect(cache.slots.slice(0, 3)).to.deep.equal(slots);
        cache.update(counts, 0, 0);
        expect(cache.candidates[0]).to.equal(0);
        cache.update(counts, 0, 0);
        expect(cache.updates).to.equal(0);
    });

    it('fills a new page before refreshing a resident and evicts only an unused page', function () {
        const cache = new MeshletShadowCache(2, 2);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts.set([10, 20]);
        cache.update(counts, 0, 0);
        const kept = cache.slots[1];
        const freed = cache.slots[0];
        cache.refresh();
        counts.set([0, 20, 1]);
        cache.update(counts, 0, 0);
        expect(cache).to.include({ updates: 2, size: 2, missing: 1, fallback: 1 });
        expect([...cache.candidates.slice(0, 2)]).to.deep.equal([2, 1]);
        expect(cache.slots[1]).to.equal(kept);
        expect(cache.slots[2]).to.equal(freed);
        cache.reject(2, cache.tickets[2]);
        expect(cache.size).to.equal(1);
        cache.reset();
        cache.update(counts, 0, 0);
        expect(cache.missing).to.equal(2);
    });

    it('keeps only admitted virtual pages across both mask words', function () {
        const cache = new MeshletShadowCache(512, 64);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts.fill(1, 0, 64);
        cache.update(counts, 0, 0);
        const tickets = new Uint32Array(128);
        for (let i = 0; i < 64; i++) {
            tickets[i * 2] = i;
            tickets[i * 2 + 1] = cache.tickets[i];
        }
        cache.retry(tickets, 64, new Uint32Array([0, 0x80000000, 0x80000001]), 1);
        expect(cache.size).to.equal(3);
        for (const id of [31, 32, 63]) expect(cache.resident[id]).to.equal(1);
        expect(cache.retries[33]).to.equal(1);
    });

    it('subdivides failed batches and ignores late failures after slot reuse or reset', function () {
        const cache = new MeshletShadowCache(4, 4);
        const counts = new Uint32Array(SHADOW_PAGES + 1);
        counts.fill(1, 0, 4);
        cache.update(counts, 0, 0);
        const tickets = cache.tickets.slice(0, 4);
        for (let i = 0; i < 4; i++) cache.reject(i, tickets[i]);
        cache.update(counts, 0, 0);
        expect(cache.updates).to.equal(2);
        cache.reject(0, tickets[0]);
        expect(cache.size).to.equal(2);
        cache.update(counts, 0, 0);
        expect(new Set(cache.slots.slice(0, 4)).size).to.equal(4);
        const old = cache.tickets[0];
        cache.reset();
        cache.update(counts, 0, 0);
        cache.reject(0, old);
        expect(cache.size).to.equal(4);
        expect(cache.retries[0]).to.equal(0);
    });
});
