import { Debug } from '../../../core/debug.js';
import { Mat4 } from '../../../core/math/mat4.js';
import { now } from '../../../core/time.js';
import { PAGE_TABLE, PAGE_TABLE_FIELDS } from '../constants.js';

/**
 * @import { ByteCache } from '../../../platform/net/byte-cache.js'
 * @import { MeshletDirector } from '../meshlet-director.js'
 * @import { MeshletFetchScheduler } from './meshlet-fetch-scheduler.js'
 * @import { Vec3 } from '../../../core/math/vec3.js'
 */

/** Main-thread time a frame may spend ordering and issuing downloads, in milliseconds. */
const FRAME_BUDGET_MS = 1;

/** Largest single download. Small enough that demand never waits long behind one. */
const MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024;

/** Downloads in flight. */
const MAX_DOWNLOADS = 3;

/** Share of the cache the prefetcher fills, leaving room for demand without evicting anything. */
const CACHE_SHARE = 0.85;

/** Least time between two orderings, in milliseconds. */
const RANK_INTERVAL_MS = 5000;

/** Wait after a failed download, in milliseconds, doubled per consecutive failure. */
const RETRY_BASE_MS = 2000;

/** Consecutive failures after which prefetching stops. */
const MAX_FAILURES = 5;

/** Priority levels: half octaves of projected error, highest first. */
const LEVELS = 64;

const _matrix = new Mat4();

/**
 * @param {Float32Array} m - A matrix.
 * @returns {number} Its largest axis scale.
 */
const maxScale = m => Math.max(Math.hypot(m[0], m[1], m[2]), Math.hypot(m[4], m[5], m[6]), Math.hypot(m[8], m[9], m[10]));

/**
 * Downloads the pages a camera is likely to need next into the byte cache while the network is
 * idle, so that streaming them later is a local read.
 *
 * Pages are ordered by the error their absence would show if the camera, wherever it now looks,
 * turned to them: the simplification error the page's groups remove over their distance. That
 * covers turning around and walking on, which demand (what the current view wants) does not. It
 * only fills the persistent cache; the page pool still holds nothing but what a view asked for.
 *
 * Ordering is spread over frames under {@link FRAME_BUDGET_MS}, downloads start only while no
 * demand request is queued or in flight, and with a store that has its own thread the bytes never
 * reach the main one.
 *
 * @ignore
 */
class MeshletPrefetcher {
    /**
     * Cache size to prefetch up to, in bytes. 0 turns prefetching off.
     *
     * @type {number}
     */
    maxBytes = 0;

    /** @type {number} - bytes downloaded so far. */
    downloadedBytes = 0;

    /** @type {number} - bytes of every page shard of the current worlds. */
    sceneBytes = 0;

    /** @type {boolean} - everything there is to download, or that fits, is stored. */
    complete = false;

    /** @type {MeshletFetchScheduler} @private */
    _scheduler;

    /** @type {Generator<void, void, void>|null} - ordering in progress. @private */
    _ranking = null;

    /** @type {{ url: string, cacheUrl: string, credentials: string|null, byteLength: number, first: number }[]} @private */
    _files = [];

    /** @type {Uint32Array} - chunks, most urgent first. @private */
    _order = new Uint32Array(0);

    /** @private */
    _next = 0;

    /** @type {Uint8Array} - per chunk its level plus one, 0 once issued or when not wanted. @private */
    _levels = new Uint8Array(0);

    /** @private */
    _rankedAt = -Infinity;

    /** @type {Float64Array} - camera position of the latest ordering. @private */
    _rankedFrom = new Float64Array(3);

    /** @type {object[]} - the worlds the latest ordering covers. @private */
    _rankedWorlds = [];

    /** @private */
    _active = 0;

    /** @private */
    _failures = 0;

    /** @private */
    _retryAt = 0;

    /** @private */
    _destroyed = false;

    /**
     * @param {MeshletFetchScheduler} scheduler - The scheduler demand requests go through; its
     * byte cache is the one filled.
     */
    constructor(scheduler) {
        this._scheduler = scheduler;
    }

    destroy() {
        this._destroyed = true;
        this._ranking = null;
    }

    /** @type {boolean} - whether the last frames downloaded or will download more. */
    get active() {
        return this.maxBytes > 0 && !this.complete && this._failures < MAX_FAILURES && !!this._scheduler.byteCache;
    }

    /**
     * Per-frame tick.
     *
     * @param {MeshletDirector[]} directors - The worlds' directors.
     * @param {Vec3|null} position - The main camera's world position.
     */
    update(directors, position) {
        const cache = this._scheduler.byteCache;
        if (!cache || !(this.maxBytes > 0) || !position || this._failures >= MAX_FAILURES) return;
        // loading and the current view come first
        if (directors.some(d => d.world.finalized && d.residency && !d.residency.playable)) return;

        const time = now();
        const worlds = directors.filter(d => d.world.finalized && d.residency && d.world.cut?.pageReach);
        const rebuilt = worlds.length !== this._rankedWorlds.length || worlds.some((d, i) => d.world !== this._rankedWorlds[i]);
        if (rebuilt) {
            this._ranking = null;
            this._rankedAt = -Infinity;
        }
        const from = this._rankedFrom;
        if (!this._ranking && time - this._rankedAt > RANK_INTERVAL_MS &&
            (rebuilt || position.x !== from[0] || position.y !== from[1] || position.z !== from[2])) {
            this._rankedAt = time;
            this._rankedWorlds = worlds.map(d => d.world);
            from[0] = position.x;
            from[1] = position.y;
            from[2] = position.z;
            this._ranking = this._rank(worlds, cache);
        }

        const deadline = time + FRAME_BUDGET_MS;
        while (this._ranking && now() < deadline) {
            if (this._ranking.next().done) this._ranking = null;
        }
        // the previous order stays in use until the new one is ready
        this._issue(cache, time, deadline);
    }

    /**
     * Starts downloads while nothing the view asked for is waiting on the network.
     *
     * @param {ByteCache} cache - The cache to fill.
     * @param {number} time - The current time.
     * @param {number} deadline - Time to stop looking for chunks not yet stored.
     * @private
     */
    _issue(cache, time, deadline) {
        const scheduler = this._scheduler;
        const order = this._order;
        const levels = this._levels;
        const limit = Math.min(this.maxBytes, cache.maxBytes * CACHE_SHARE);
        const chunkSize = cache.chunkSize;
        while (this._active < MAX_DOWNLOADS && scheduler.active === 0 && scheduler.queued === 0 && time >= this._retryAt) {
            if (cache.totalBytes + this._active * MAX_DOWNLOAD_BYTES >= limit || this._next >= order.length) {
                this.complete = !this._ranking && this._active === 0;
                return;
            }
            this.complete = false;
            const chunk = order[this._next++];
            if (levels[chunk]) {
                const file = this._fileOf(chunk);
                const level = levels[chunk];
                // take the neighbours that are nearly as urgent along with it
                const lastOfFile = file.first + Math.ceil(file.byteLength / chunkSize);
                const most = Math.min(lastOfFile, chunk + Math.max(1, Math.floor(MAX_DOWNLOAD_BYTES / chunkSize)));
                let end = chunk;
                while (end < most && levels[end] && levels[end] >= level - 2) levels[end++] = 0;
                const offset = (chunk - file.first) * chunkSize;
                const length = Math.min((end - file.first) * chunkSize, file.byteLength) - offset;
                if (!cache.hasRange(file.cacheUrl, offset, length)) this._download(cache, file, offset, length);
            }
            if (now() >= deadline) return;
        }
    }

    /**
     * @param {ByteCache} cache - The cache to fill.
     * @param {{ url: string, cacheUrl: string, credentials: string|null }} file - The shard.
     * @param {number} offset - First byte.
     * @param {number} length - Byte count.
     * @private
     */
    _download(cache, file, offset, length) {
        this._active++;
        cache.download(file.url, offset, length, { cacheUrl: file.cacheUrl, credentials: file.credentials }).then((bytes) => {
            this._failures = 0;
            this.downloadedBytes += bytes;
        }, (err) => {
            this._failures++;
            this._retryAt = now() + RETRY_BASE_MS * (1 << this._failures);
            // the chunks were taken off the list: a new ordering picks them up again
            this._rankedWorlds = [];
            if (this._failures >= MAX_FAILURES && !this._destroyed) {
                Debug.warn(`MeshletPrefetcher: stopped after ${this._failures} failed downloads: ${err?.message ?? err}`);
            }
        }).finally(() => {
            this._active--;
        });
    }

    /**
     * @param {number} chunk - A chunk.
     * @returns {{ url: string, cacheUrl: string, credentials: string|null, byteLength: number, first: number }} Its shard.
     * @private
     */
    _fileOf(chunk) {
        const files = this._files;
        let lo = 0;
        let hi = files.length - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (files[mid].first <= chunk) lo = mid; else hi = mid - 1;
        }
        return files[lo];
    }

    /**
     * Orders every chunk of the worlds' shards by urgency, yielding every few hundred steps.
     *
     * @param {MeshletDirector[]} directors - The worlds' directors.
     * @param {ByteCache} cache - The cache to fill.
     * @yields {void}
     * @private
     */
    *_rank(directors, cache) {
        const [cx, cy, cz] = this._rankedFrom;
        const chunkSize = cache.chunkSize;
        const files = [];
        let chunks = 0;
        let sceneBytes = 0;
        // per world and stream, its first file
        const firstFile = new Map();
        for (const { residency } of directors) {
            for (const stream of residency._streams) {
                const { fetcher } = stream;
                const { blobs } = fetcher.manifest;
                firstFile.set(stream, files.length);
                for (let i = 0; i < blobs.length; i++) {
                    const { byteLength } = blobs[i];
                    const url = fetcher._blobUrl(i);
                    files.push({
                        url,
                        cacheUrl: fetcher.cacheVersion ? `${url}#v=${fetcher.cacheVersion}` : url,
                        credentials: fetcher.credentials,
                        byteLength,
                        first: chunks
                    });
                    chunks += Math.ceil(byteLength / chunkSize);
                    sceneBytes += byteLength;
                }
            }
        }
        const levels = new Uint8Array(chunks);
        let steps = 0;

        for (const { residency, world } of directors) {
            const { pages, bounds, primStart, instanceStart, instances } = world.cut.pageReach;
            let stream = null;
            let table = null;
            for (let prim = 0; prim < primStart.length - 1; prim++) {
                // the nearest instance decides: it shows the most error
                let nearest = -1;
                let nearestDistance = Infinity;
                for (let i = instanceStart[prim]; i < instanceStart[prim + 1]; i++) {
                    const primitive = world._instanceMatrix(instances[i], _matrix);
                    const m = _matrix.data;
                    const [x, y, z] = primitive.aabbCenter;
                    const h = primitive.aabbHalfExtents;
                    const distance = Math.hypot(
                        m[0] * x + m[4] * y + m[8] * z + m[12] - cx,
                        m[1] * x + m[5] * y + m[9] * z + m[13] - cy,
                        m[2] * x + m[6] * y + m[10] * z + m[14] - cz
                    ) - Math.hypot(h[0], h[1], h[2]) * maxScale(m);
                    if (distance < nearestDistance) {
                        nearestDistance = distance;
                        nearest = instances[i];
                    }
                    if ((++steps & 255) === 0) yield;
                }
                if (nearest < 0) continue;

                world._instanceMatrix(nearest, _matrix);
                const m = _matrix.data;
                const s = maxScale(m);
                for (let e = primStart[prim]; e < primStart[prim + 1]; e++) {
                    const page = pages[e];
                    if (!stream || page < stream.pageBase || page >= stream.pageBase + stream.fetcher.manifest.pageCount) {
                        stream = residency._streamOf(page);
                        table = stream.fetcher.manifest.pageTable;
                    }
                    const x = bounds[e * 5], y = bounds[e * 5 + 1], z = bounds[e * 5 + 2];
                    const radius = bounds[e * 5 + 3] * s;
                    const error = bounds[e * 5 + 4] * s;
                    const distance = Math.hypot(
                        m[0] * x + m[4] * y + m[8] * z + m[12] - cx,
                        m[1] * x + m[5] * y + m[9] * z + m[13] - cy,
                        m[2] * x + m[6] * y + m[10] * z + m[14] - cz
                    ) - radius;
                    // inside the bounds the error is as good as at arm's length
                    const projected = error / Math.max(distance, radius * 0.05, 1e-6);
                    // half octaves, 1 (the whole view) down to 2^-31
                    const level = Math.min(Math.max(Math.round(LEVELS + 2 * Math.log2(projected || 1e-12)), 1), LEVELS);
                    const row = (page - stream.pageBase) * PAGE_TABLE_FIELDS;
                    const file = files[firstFile.get(stream) + table[row + PAGE_TABLE.BLOB]];
                    const offset = table[row + PAGE_TABLE.OFFSET_HI] * 0x100000000 + table[row + PAGE_TABLE.OFFSET_LO];
                    const last = file.first + Math.floor((offset + world.pageSizeBytes - 1) / chunkSize);
                    for (let c = file.first + Math.floor(offset / chunkSize); c <= last; c++) {
                        if (levels[c] < level) levels[c] = level;
                    }
                    if ((++steps & 255) === 0) yield;
                }
            }
        }

        // counting sort, most urgent first, dropping what is stored
        for (const file of files) {
            const end = file.first + Math.ceil(file.byteLength / chunkSize);
            for (let c = file.first; c < end; c++) {
                const offset = (c - file.first) * chunkSize;
                if (levels[c] && cache.hasRange(file.cacheUrl, offset, Math.min(chunkSize, file.byteLength - offset))) levels[c] = 0;
                if ((++steps & 255) === 0) yield;
            }
        }
        const starts = new Uint32Array(LEVELS + 2);
        for (let c = 0; c < chunks; c++) if (levels[c]) starts[LEVELS - levels[c] + 1]++;
        for (let l = 0; l <= LEVELS; l++) starts[l + 1] += starts[l];
        yield;
        const order = new Uint32Array(starts[LEVELS]);
        for (let c = 0; c < chunks; c++) if (levels[c]) order[starts[LEVELS - levels[c]]++] = c;

        this._files = files;
        this._levels = levels;
        this._order = order;
        this._next = 0;
        this.sceneBytes = sceneBytes;
        this.complete = false;
    }
}

export { MeshletPrefetcher };
