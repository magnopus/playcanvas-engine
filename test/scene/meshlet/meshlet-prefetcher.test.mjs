import { expect } from 'chai';

import { Vec3 } from '../../../src/core/math/vec3.js';
import { PAGE_TABLE, PAGE_TABLE_FIELDS } from '../../../src/scene/meshlet/constants.js';
import { MeshletPrefetcher } from '../../../src/scene/meshlet/streaming/meshlet-prefetcher.js';

const PAGE = 64;

const tick = () => new Promise((resolve) => {
    setTimeout(resolve, 0);
});

describe('MeshletPrefetcher', function () {

    let downloads;
    let cache;
    let scheduler;

    beforeEach(function () {
        downloads = [];
        const stored = new Set();
        cache = {
            chunkSize: PAGE,
            maxBytes: 1e9,
            totalBytes: 0,
            hasRange: (url, offset) => stored.has(`${url}@${offset}`),
            download(url, offset, length, { cacheUrl }) {
                downloads.push(offset / PAGE);
                for (let o = offset; o < offset + length; o += PAGE) stored.add(`${cacheUrl}@${o}`);
                cache.totalBytes += length;
                return Promise.resolve(length);
            }
        };
        scheduler = { byteCache: cache, active: 0, queued: 0 };
    });

    /**
     * One world: a primitive per page, one instance each at the given x, all with equal error.
     * Pages sit two apart in the shard, so each is a download of its own.
     *
     * @param {number[]} xs - Instance positions.
     * @returns {object} A director.
     */
    const makeDirector = (xs) => {
        const pageTable = new Uint32Array(xs.length * PAGE_TABLE_FIELDS);
        xs.forEach((x, i) => {
            pageTable[i * PAGE_TABLE_FIELDS + PAGE_TABLE.OFFSET_LO] = i * 2 * PAGE;
        });
        const manifest = { blobs: [{ byteLength: xs.length * 2 * PAGE }], pageTable, pageCount: xs.length };
        const stream = { pageBase: 0, fetcher: { manifest, cacheVersion: 'v1', credentials: null, _blobUrl: () => 'pages.dat' } };
        const index = Uint32Array.from({ length: xs.length + 1 }, (_, i) => i);
        return {
            residency: { playable: true, _streams: [stream], _streamOf: () => stream },
            world: {
                finalized: true,
                pageSizeBytes: PAGE,
                cut: {
                    pageReach: {
                        pages: index.slice(0, -1),
                        bounds: Float32Array.from(xs.flatMap(() => [0, 0, 0, 1, 0.1])),
                        primStart: index,
                        instanceStart: index,
                        instances: index.slice(0, -1)
                    }
                },
                _instanceMatrix(instance, out) {
                    out.setTranslate(xs[instance], 0, 0);
                    return { aabbCenter: [0, 0, 0], aabbHalfExtents: [1, 1, 1] };
                }
            }
        };
    };

    const run = async (prefetcher, director, position = new Vec3(), frames = 20) => {
        for (let i = 0; i < frames; i++) {
            prefetcher.update([director], position);
            await tick(); // eslint-disable-line no-await-in-loop
        }
    };

    it('downloads the pages with the most visible error first, in every direction', async function () {
        const prefetcher = new MeshletPrefetcher(scheduler);
        prefetcher.maxBytes = Infinity;
        await run(prefetcher, makeDirector([100, -10, 1000, 30]));
        expect(downloads).to.deep.equal([2, 6, 0, 4]);
        expect(prefetcher.complete).to.equal(true);
        expect(prefetcher.downloadedBytes).to.equal(4 * PAGE);
        expect(prefetcher.sceneBytes).to.equal(8 * PAGE);
    });

    it('waits while the view streams or loads', async function () {
        const prefetcher = new MeshletPrefetcher(scheduler);
        prefetcher.maxBytes = Infinity;
        const director = makeDirector([1, 2]);
        const demand = scheduler;
        demand.queued = 1;
        await run(prefetcher, director);
        expect(downloads).to.deep.equal([]);
        demand.queued = 0;
        director.residency.playable = false;
        await run(prefetcher, director);
        expect(downloads).to.deep.equal([]);
        director.residency.playable = true;
        await run(prefetcher, director);
        expect(downloads.length).to.equal(2);
    });

    it('does nothing by default, and stops short of the cache limit', async function () {
        const prefetcher = new MeshletPrefetcher(scheduler);
        const director = makeDirector([1, 2, 3]);
        await run(prefetcher, director);
        expect(downloads).to.deep.equal([]);
        prefetcher.maxBytes = Infinity;
        cache.maxBytes = 100;
        cache.totalBytes = 90;
        await run(prefetcher, director);
        expect(downloads).to.deep.equal([]);
        expect(prefetcher.complete).to.equal(true);
    });

    it('gives up after repeated failures', async function () {
        const prefetcher = new MeshletPrefetcher(scheduler);
        prefetcher.maxBytes = Infinity;
        cache.download = () => Promise.reject(new Error('offline'));
        const director = makeDirector([1, 2, 3, 4, 5, 6, 7, 8]);
        await run(prefetcher, director);
        const after = prefetcher._failures;
        expect(after).to.be.within(1, 3);
        await run(prefetcher, director);
        expect(prefetcher._failures).to.equal(after);
    });
});
