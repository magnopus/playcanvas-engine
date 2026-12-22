import { Debug } from '../../../core/debug.js';
import { now } from '../../../core/time.js';
import { WebgpuReadbackPool } from '../../../platform/graphics/webgpu/webgpu-readback-pool.js';
import { WebgpuWritePool } from '../../../platform/graphics/webgpu/webgpu-write-pool.js';
import { PAGE_NOT_RESIDENT, PAGE_REQUEST } from '../constants.js';
import { FETCH_PRIORITY_ROOTS } from './meshlet-fetch-scheduler.js';
import { MeshletPageFetcher } from './meshlet-page-fetcher.js';

/**
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { MeshletWorld } from '../meshlet-world.js'
 */

/**
 * Concurrent fetch runs. A soft cap: it gates entry to the pump, which then issues every run the
 * queued pages coalesce into, so a burst can briefly exceed it; the next readback (one to two
 * frames) is when a backlog gets another look.
 */
export const MAX_IN_FLIGHT_RUNS = 8;

/**
 * Minimum pool slots kept free of pinned roots for demand pages, so a pool too small for every
 * root still streams refinement.
 */
export const DEMAND_SLOT_RESERVE = 64;

/** Multiplier packing a slot index below its last-used frame in an eviction-queue key. */
const EVICT_SLOT_RANGE = 1 << 24;

/** Consecutive settled request readbacks that make a view count as converged. */
const SETTLED_READBACKS = 2;

// A growing page pool is sized to at least this many times its resident pages: when it grows,
// and once when the load first settles, so the pages a view's later moves stream in mostly fit
// without growing again. Each grow allocates and copies the whole pool (a visible stall at GB
// sizes), and doing it while loading, not while the camera moves, is the point.
const POOL_HEADROOM = 2;

/** Wait before retrying a failing stream, in milliseconds, doubled per consecutive failure. */
const RETRY_BASE_MS = 1000;

/** Consecutive failed fetches after which a stream is given up on. */
const MAX_STREAM_FAILURES = 4;

/**
 * One page's words out of a fetched run.
 *
 * @param {Uint8Array} bytes - The run's bytes, a view that may sit inside a larger buffer.
 * @param {number} byteOffset - The page's offset in the run.
 * @param {number} wordCount - Words per page.
 * @returns {Uint32Array} The page's words: a view of the run where it is 4-byte aligned in its
 * buffer, a copy where it is not.
 */
const pageWords = (bytes, byteOffset, wordCount) => {
    const start = bytes.byteOffset + byteOffset;
    return (start & 3) === 0 ?
        new Uint32Array(bytes.buffer, start, wordCount) :
        new Uint32Array(bytes.buffer.slice(start, start + wordCount * 4));
};

/**
 * The pages one request readback wanted, as a set with O(1) clear: each page holds the id of the
 * last readback that marked it. A Set rebuilt every readback costs more than the scan it serves.
 *
 * @ignore
 */
class WantedPages {
    /** @type {Uint32Array} */
    stamps;

    id = 1;

    /**
     * @param {number} count - Pages in the world.
     */
    constructor(count) {
        this.stamps = new Uint32Array(count);
    }

    clear() {
        if (++this.id === 0xFFFFFFFF) {
            this.stamps.fill(0);
            this.id = 1;
        }
    }

    /**
     * @param {number} page - The page.
     */
    add(page) {
        this.stamps[page] = this.id;
    }

    /**
     * @param {number} page - The page.
     * @returns {boolean} Whether the page was wanted.
     */
    has(page) {
        return this.stamps[page] === this.id;
    }
}

/**
 * Streaming residency for a meshlet world: reads back the GPU's per-frame page request marks
 * (one to two frames latent), coalesces missing pages into HTTP Range runs, uploads arrived
 * pages into free or LRU-evicted pool slots and maintains the page-to-slot residency map.
 *
 * Every resource's root pages (its coarsest clusters, {@link MeshletWorld#rootPages}) are fetched once at load
 * and pinned for the resource's lifetime, as in Nanite: a few pages per unique mesh, whatever the
 * placement count. Any placement's coarse cut is then always drawable, so admission needs no
 * per-view page accounting.
 *
 * @ignore
 */
class MeshletResidency {
    /** @type {GraphicsDevice} */
    device;

    /** @type {MeshletWorld} */
    world;

    /** @type {WebgpuReadbackPool} */
    readbackPool;

    /** @type {Uint32Array} - slot -> global page (PAGE_NOT_RESIDENT when free). */
    slotPage;

    /** @type {Uint32Array} - slot -> frame the page was last wanted. */
    slotLastUsed;

    /** @type {Uint8Array} - slot -> pinned flag (roots). */
    slotPinned;

    /** @type {number[]} - free slot stack. */
    freeSlots = [];

    /** @type {Set<number>} - global pages currently being fetched. */
    inFlight = new Set();

    /** @type {number} - concurrent run counter. */
    _activeRuns = 0;

    /** @type {number[]} - global pages waiting for a free run slot. */
    _queue = [];

    /** @type {Array<{ globalPage: number, words: Uint32Array }>} - fetched, awaiting install. */
    _arrived = [];

    _arrivedHead = 0;

    /** @type {WantedPages|null} - pages the latest request readback wanted. @private */
    _wanted = null;

    /**
     * Pages eviction must not touch: those the latest request readback wanted.
     *
     * @type {{ has: (page: number) => boolean }|undefined}
     * @private
     */
    _protected = undefined;

    /** @type {Float64Array|null} - eviction candidates, oldest first (see _buildEvictQueue). @private */
    _evictQueue = null;

    /** @type {number} - next unread entry of {@link _evictQueue}. @private */
    _evictHead = 0;

    /** @type {number} - valid entries in {@link _evictQueue}. @private */
    _evictCount = 0;

    /** @type {number} - frame {@link _evictQueue} was last built, or -1. @private */
    _evictBuiltFrame = -1;

    /**
     * Upload budget per frame for freshly streamed pages. Arrivals are lumpy - one coalesced
     * range can carry hundreds of pages - so they install over several frames instead of
     * spiking one. Raise it to fill faster, lower it for smoother frames.
     *
     * @type {number}
     */
    maxInstallBytesPerFrame = 4 * 1024 * 1024;

    /**
     * Load as fast as possible: arrived pages install without the per-frame byte budget and more
     * fetch runs may be in flight. Set by the director until the world is playable, while a
     * loading screen hides the frame-time spikes this causes.
     *
     * @type {boolean}
     */
    fastLoad = false;

    /** @type {boolean} - {@link loadFloor} has run. */
    floorRequested = false;

    /** @type {number} - floor pages left unrequested because the pool cannot hold them. */
    floorShortfallPages = 0;

    /**
     * Floor pages requested but not yet installed (or failed).
     *
     * @type {Set<number>}
     * @private
     */
    _floorPending = new Set();

    /** @type {number} - consecutive request readbacks with nothing missing or in flight. @private */
    _settledReadbacks = 0;

    /** @type {boolean} - the pool's load-time headroom grow has run (see _growForHeadroom). */
    _headroomChecked = false;

    frame = 0;

    _readbackBusy = false;

    _requestData = null;

    _residencyDirty = false;

    /** @type {number} - lowest page whose residency entry changed since the last upload. @private */
    _dirtyMin = Infinity;

    /** @type {number} - highest page whose residency entry changed since the last upload. @private */
    _dirtyMax = -1;

    /** @type {boolean} - demand streaming initialized (root pages may still be arriving). */
    rootsResident = false;

    /** @type {boolean} - every pinnable root page is installed. */
    rootsLoaded = false;

    /** @type {number} - root pages that could not be pinned because the pool is too small. */
    rootShortfallPages = 0;

    /** @type {Uint8Array} - global page -> 1 when it is a pinned root page. */
    _isRoot;

    /** @type {Array<{ globalPage: number, words: Uint32Array }>} - root pages awaiting install. */
    _arrivedRoots = [];

    _arrivedRootsHead = 0;

    /** @type {number} - root fetch runs still outstanding. */
    _rootRunsPending = 0;

    /**
     * Every streamed resource's bake marks its sloppy clusters, so the floor is exact. Older
     * bakes cannot tell sloppy levels apart, so readiness falls back to the view's cut having
     * converged.
     *
     * @type {boolean}
     */
    sloppyAware = false;

    /**
     * Per streamed resource: its stream info (see MeshletWorld#streamInfo), page fetcher, fetch
     * failure state and load accounting.
     *
     * @type {Array<object>}
     * @private
     */
    _streams = [];

    /** @type {(a: number, b: number) => number} - orders missing pages roots first. @private */
    _compareRequests;

    /** @type {boolean} - set by destroy; in-flight completions check it. @private */
    _destroyed = false;

    /**
     * Whether a queued run none of whose pages the latest demand wants is dropped instead of
     * fetched. The view moves on while runs wait for the scheduler (its slots, a slow link), and
     * fetching what is no longer in the cut only delays the pages that are.
     *
     * @type {boolean}
     */
    dropUnwanted = true;

    // stats
    residentPages = 0;

    /** @type {number} - demand pages installed that the latest demand no longer wanted. */
    installedUnwanted = 0;

    /** @type {number} - demand pages in runs the scheduler dropped as unwanted before sending. */
    droppedPages = 0;

    fetchedPages = 0;

    evictedPages = 0;

    droppedNoSlot = 0;

    /** @type {number} - missing pages the last processed readback wanted (pressure signal). */
    lastMissingWanted = 0;

    /**
     * Receives the texture-mip feedback marks (one u32 per material row) from each completed
     * request readback - the texture residency's demand input.
     *
     * @type {((marks: Uint32Array) => void)|null}
     */
    onTexelRateMarks = null;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {MeshletWorld} world - The finalized streamed world.
     * @param {object|null} [carry] - A previous residency's slot state ({ slotPage, slotPinned,
     * slotLastUsed }), adopted when the world carried its page pool across a rebuild. Only pages
     * of the carried prefix ({@link MeshletWorld#adoptedPages}) keep their slots: the rest belong to
     * resources that changed or were dropped, and are freed with the slots the pool grew by.
     */
    constructor(device, world, carry = null) {
        this.maxInstallBytesPerFrame = world.maxInstallBytesPerFrame ?? this.maxInstallBytesPerFrame;
        this.device = device;
        this.world = world;
        this.readbackPool = new WebgpuReadbackPool(device);
        if (device.isWebGPU) world.pageWrites = new WebgpuWritePool(/** @type {any} */ (device));

        const slots = world.poolSlots;
        // the pool starts small and grows toward this as demand fills it (see _grow)
        const limit = Math.max(world.poolSlotLimit || slots, slots);
        // Root pages are pinned for good, up to what the pool can hold beside a demand reserve.
        // The world's budget sizes the pool for every root plus the reserve; a pool too small for
        // both (a budget below the fixed costs) still keeps half its slots for demand.
        const rootPages = world.rootPages ?? [];
        const reserve = Math.min(DEMAND_SLOT_RESERVE, Math.max(world.totalPages - rootPages.length, 0), Math.floor(limit / 2));
        const pinnable = Math.min(rootPages.length, Math.max(limit - reserve, 0));
        this._isRoot = new Uint8Array(world.totalPages);
        for (let i = 0; i < pinnable; i++) this._isRoot[rootPages[i]] = 1;
        this.rootShortfallPages = rootPages.length - pinnable;
        if (this.rootShortfallPages) {
            Debug.warnOnce(`MeshletResidency: the page pool (${limit} slots) cannot pin all ${rootPages.length} root pages; ${this.rootShortfallPages} stream on demand instead.`);
        }
        this._compareRequests = (a, b) => this._isRoot[b] - this._isRoot[a];

        if (carry && carry.slotPage.length <= slots) {
            const carriedPages = Math.min(world.adoptedPages, world.totalPages);
            this.slotPage = new Uint32Array(slots).fill(PAGE_NOT_RESIDENT);
            this.slotPage.set(carry.slotPage);
            this.slotPinned = new Uint8Array(slots);
            this.slotPinned.set(carry.slotPinned);
            this.slotLastUsed = new Uint32Array(slots);
            this.slotLastUsed.set(carry.slotLastUsed);
            // the LRU compares against slotLastUsed - restarting the frame counter at 0 would
            // make every carried slot look ancient and the freshly touched ones look oldest
            this.frame = carry.frame;
            for (let s = slots - 1; s >= 0; s--) {
                if (this.slotPage[s] !== PAGE_NOT_RESIDENT && this.slotPage[s] >= carriedPages) {
                    this.slotPage[s] = PAGE_NOT_RESIDENT;
                    this.slotPinned[s] = 0;
                }
                if (this.slotPage[s] === PAGE_NOT_RESIDENT) {
                    this.slotPinned[s] = 0;
                    this.freeSlots.push(s);
                } else {
                    // pins follow the new world's roots: a carried pin on a page that is no
                    // longer a root is released, a carried page that is now a root is pinned
                    this.slotPinned[s] = this._isRoot[this.slotPage[s]];
                    this.residentPages++;
                }
            }
        } else {
            this.slotPage = new Uint32Array(slots).fill(PAGE_NOT_RESIDENT);
            this.slotLastUsed = new Uint32Array(slots);
            this.slotPinned = new Uint8Array(slots);
            for (let s = slots - 1; s >= 0; s--) this.freeSlots.push(s);
        }

        this._requestData = new Uint32Array(world.totalPages + (world.materialRowCount ?? 0));

        this.sloppyAware = world.streamInfo.length > 0 && world.streamInfo.every(info => info.resource.manifest.sloppyFlags === true);

        // per-resource fetchers
        this._streams = world.streamInfo.map((info, index) => ({
            ...info,
            index,
            fetcher: new MeshletPageFetcher(info.resource.manifest, info.baseUrl, info.fetchOptions ?? null, this.world.fetchScheduler),
            // fetch failure state: a stream whose shard is gone for good (404-class) or keeps
            // failing is dead - its pages are never requested again, so a broken package costs
            // one error line instead of a request per readback for the rest of the session
            failures: 0,
            retryAt: 0,
            dead: false,
            // per-resource load accounting (pages): roots and playable floor, required vs still
            // outstanding; pages already resident count as required and done
            rootsTotal: 0,
            rootsPending: 0,
            floorTotal: 0,
            floorPending: 0,
            // consecutive readbacks since the roots landed with none of this stream's pages
            // missing or in flight - the convergence test for bakes without sloppy flags
            settledReadbacks: 0
        }));
    }

    destroy() {
        this._destroyed = true;
        this.readbackPool.destroy();
        this.world.pageWrites?.destroy();
        this.world.pageWrites = null;
    }

    _streamOf(globalPage) {
        // streams are ordered by pageBase: the last one starting at or before the page
        const streams = this._streams;
        let lo = 0;
        let hi = streams.length - 1;
        let found = -1;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (streams[mid].pageBase <= globalPage) {
                found = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return found >= 0 ? streams[found] : null;
    }

    /**
     * Starts streaming: fetches every resource's pinnable root pages (skipping those a carried
     * pool already holds) at root priority, and enables demand request processing at once - the
     * GPU simply cannot admit an instance until its roots land.
     *
     * @returns {Promise<void>} Resolves when every root fetch has settled (failed streams are
     * reported and marked dead; their placements stay unadmitted).
     */
    loadRoots() {
        this.rootsResident = true;
        const world = this.world;
        const byStream = new Map();
        for (let page = 0; page < this._isRoot.length; page++) {
            if (!this._isRoot[page]) continue;
            const stream = this._streamOf(page);
            if (!stream) continue;
            stream.rootsTotal++;
            if (world.residency[page] !== PAGE_NOT_RESIDENT || stream.dead) continue;
            stream.rootsPending++;
            let list = byStream.get(stream);
            if (!list) byStream.set(stream, list = []);
            list.push(page - stream.pageBase);
            this.inFlight.add(page);
        }
        const fetches = [];
        for (const [stream, localPages] of byStream) {
            for (const run of stream.fetcher.buildRuns(localPages)) {
                this._rootRunsPending++;
                fetches.push(stream.fetcher.fetchRange(run.blob, run.offset, run.length, FETCH_PRIORITY_ROOTS).then((bytes) => {
                    if (!bytes) {
                        for (const { localPage } of run.pages) this._settleRoot(stream.pageBase + localPage);
                        return;
                    }
                    const pageWordsSize = stream.resource.manifest.pageSizeBytes / 4;
                    for (const { localPage, byteOffset } of run.pages) {
                        this._arrivedRoots.push({
                            globalPage: stream.pageBase + localPage,
                            words: pageWords(bytes, byteOffset, pageWordsSize)
                        });
                    }
                }).catch((err) => {
                    // roots are required: no retries against a backoff, the stream is dead
                    this._failStream(stream, err, true);
                    for (const { localPage } of run.pages) this._settleRoot(stream.pageBase + localPage);
                }).finally(() => {
                    this._rootRunsPending--;
                }));
            }
        }
        if (!fetches.length) this.rootsLoaded = true;
        return Promise.all(fetches).then(() => undefined);
    }

    /**
     * Starts fetching the playable floor (see {@link MeshletCutData#floorPages}) beside the
     * roots, without waiting for the GPU to request it level by level. Pages already resident or
     * in flight are skipped; pages beyond what the pool can hold beside the roots and a demand
     * reserve are left to demand streaming, coarsest kept first.
     */
    loadFloor() {
        this.floorRequested = true;
        const world = this.world;
        const floor = world.cut?.floorPages ?? [];
        let rootsMissing = 0;
        for (const page of world.rootPages ?? []) {
            if (this._isRoot[page] && world.residency[page] === PAGE_NOT_RESIDENT) rootsMissing++;
        }
        const reserve = Math.min(DEMAND_SLOT_RESERVE, Math.floor(this._slotLimit / 4));
        const capacity = Math.max(this._slotsAvailable - rootsMissing - reserve, 0);
        let requested = 0;
        for (const page of floor) {
            if (this._isRoot[page]) continue;
            const stream = this._streamOf(page);
            if (!stream) continue;
            if (world.residency[page] !== PAGE_NOT_RESIDENT) {
                stream.floorTotal++;
                continue;
            }
            if (stream.dead || this.inFlight.has(page)) continue;
            if (requested >= capacity) {
                this.floorShortfallPages++;
                continue;
            }
            requested++;
            stream.floorTotal++;
            stream.floorPending++;
            this._floorPending.add(page);
            this.inFlight.add(page);
            this._queue.push(page);
        }
        if (this.floorShortfallPages) {
            Debug.warnOnce(`MeshletResidency: the page pool cannot hold the playable floor; ${this.floorShortfallPages} floor page(s) stream on demand instead. Raise the geometry budget (poolBytes).`);
        }
        this._pump();
    }

    /**
     * Every requested floor page has been installed or given up on.
     *
     * @type {boolean}
     */
    get floorLoaded() {
        return this.floorRequested && this._floorPending.size === 0;
    }

    /**
     * The last request readbacks since the roots loaded found nothing missing and nothing in
     * flight: the view's cut is fully resident.
     *
     * @type {boolean}
     */
    get demandSettled() {
        return this._settledReadbacks >= SETTLED_READBACKS;
    }

    /**
     * The roots and the playable floor are resident (on bakes without sloppy flags: the roots,
     * and the current view's cut has converged).
     *
     * @type {boolean}
     */
    get playable() {
        if (!this.rootsLoaded || !this.floorLoaded) return false;
        // bakes with sloppy flags are done once their floor is in; only older bakes wait for
        // their own share of the view's cut, so one old asset cannot hold up the rest
        for (const stream of this._streams) {
            if (!stream.dead && stream.resource.manifest.sloppyFlags !== true && stream.settledReadbacks < SETTLED_READBACKS) {
                return false;
            }
        }
        return true;
    }

    /**
     * Collects the slots that may be evicted (resident, unpinned, not wanted by the latest
     * request readback), oldest first, into {@link _evictQueue}. Each entry packs the slot's
     * last-used frame above its index so a native numeric sort orders by age.
     *
     * @param {{ has: (page: number) => boolean }|undefined} protectedSet - Pages the GPU wanted
     * recently.
     * @private
     */
    _buildEvictQueue(protectedSet) {
        const { slotPage, slotPinned, slotLastUsed } = this;
        const count = slotPage.length;
        let queue = this._evictQueue;
        if (!queue || queue.length < count) queue = this._evictQueue = new Float64Array(count);
        let n = 0;
        for (let s = 0; s < count; s++) {
            const page = slotPage[s];
            if (page === PAGE_NOT_RESIDENT || slotPinned[s] || protectedSet?.has(page)) continue;
            queue[n++] = slotLastUsed[s] * EVICT_SLOT_RANGE + s;
        }
        this._evictCount = n;
        this._evictHead = 0;
        this._evictBuiltFrame = this.frame;
        // the sort needs a view of exactly the filled range
        queue.subarray(0, n).sort();
    }

    /**
     * Slots the pool may grow to (see {@link MeshletWorld#poolSlotLimit}).
     *
     * @type {number}
     * @private
     */
    get _slotLimit() {
        return Math.max(this.world.poolSlotLimit ?? 0, this.slotPage.length);
    }

    /**
     * Slots a page can take without evicting: free ones plus those the pool can still grow by.
     *
     * @type {number}
     * @private
     */
    get _slotsAvailable() {
        return this.freeSlots.length + this._slotLimit - this.slotPage.length;
    }

    /**
     * Grows the world's page pool and the slot tables with it, the new slots free. Growing
     * before evicting keeps the old behaviour of a pool allocated at its limit (pages stay
     * resident until the limit is reached) while memory follows the working set.
     *
     * @param {number} [minSlots] - Slots wanted at least (default one more than now). The pool
     * grows to at least {@link POOL_HEADROOM} times the resident pages as well.
     * @returns {boolean} Whether the pool grew.
     * @private
     */
    _grow(minSlots = this.slotPage.length + 1) {
        const old = this.slotPage.length;
        const slots = this.world.growPagePool(Math.max(minSlots, Math.ceil(this.residentPages * POOL_HEADROOM)));
        if (slots <= old) return false;
        const slotPage = new Uint32Array(slots).fill(PAGE_NOT_RESIDENT);
        slotPage.set(this.slotPage);
        this.slotPage = slotPage;
        const slotLastUsed = new Uint32Array(slots);
        slotLastUsed.set(this.slotLastUsed);
        this.slotLastUsed = slotLastUsed;
        const slotPinned = new Uint8Array(slots);
        slotPinned.set(this.slotPinned);
        this.slotPinned = slotPinned;
        for (let s = slots - 1; s >= old; s--) this.freeSlots.push(s);
        return true;
    }

    /**
     * Once the load first settles (roots in, the view's demand met), grows the pool to its
     * headroom at once: the stall of a large grow lands at the end of the load rather than on
     * the first camera move that streams in more pages.
     *
     * @private
     */
    _growForHeadroom() {
        this._headroomChecked = true;
        const want = Math.min(Math.ceil(this.residentPages * POOL_HEADROOM), this._slotLimit);
        if (want > this.slotPage.length) this._grow(want);
    }

    _allocSlot(protectedSet) {
        if (this.freeSlots.length || (this.slotPage.length < this._slotLimit && this._grow())) {
            return this.freeSlots.pop();
        }
        // Evict the least recently wanted non-pinned, non-protected slot. A queue built once is
        // consumed over many installs (rescanning every slot per install would cost a full pool
        // milliseconds per streamed page); entries made stale since it was built are skipped.
        let best = -1;
        for (let rebuilt = false; ;) {
            while (this._evictHead < this._evictCount) {
                const key = this._evictQueue[this._evictHead++];
                const lastUsed = Math.floor(key / EVICT_SLOT_RANGE);
                const s = key - lastUsed * EVICT_SLOT_RANGE;
                const page = this.slotPage[s];
                if (page === PAGE_NOT_RESIDENT || this.slotPinned[s] || this.slotLastUsed[s] !== lastUsed || protectedSet?.has(page)) continue;
                best = s;
                break;
            }
            // at most one rebuild per frame: a pool that is entirely wanted would otherwise
            // rescan on every failed install
            if (best >= 0 || rebuilt || this._evictBuiltFrame === this.frame) break;
            this._buildEvictQueue(protectedSet);
            rebuilt = true;
        }
        if (best >= 0) {
            const page = this.slotPage[best];
            this.world.residency[page] = PAGE_NOT_RESIDENT;
            this.world.contentVersion++;
            this.slotPage[best] = PAGE_NOT_RESIDENT;
            this.residentPages--;
            this.evictedPages++;
            this._markDirty(page);
        }
        return best;
    }

    _installPage(globalPage, pageWords, pinned) {
        if (this._destroyed) return;
        const world = this.world;
        if (world.residency[globalPage] !== PAGE_NOT_RESIDENT) {
            if (pinned) this.slotPinned[world.residency[globalPage]] = 1;
            return; // already resident (double fetch)
        }
        const slot = this._allocSlot(this._protected);
        if (slot < 0) {
            this.droppedNoSlot++;
            return;
        }
        if (world.pageWrites) {
            world.pageWrites.write(world.pagePool, slot * world.pageSizeBytes, pageWords);
        } else {
            world.pagePool.write(slot * world.pageSizeBytes, pageWords);
        }
        world.writePageRecords?.(globalPage, slot);
        world.residency[globalPage] = slot;
        world.contentVersion++;
        this.slotPage[slot] = globalPage;
        this.slotPinned[slot] = pinned || this._isRoot[globalPage] ? 1 : 0;
        this.slotLastUsed[slot] = this.frame;
        this.residentPages++;
        if (!pinned) this.fetchedPages++;
        this._markDirty(globalPage);
    }

    /**
     * Installs pages that have arrived, up to this frame's byte budget. Pages stay in
     * {@link inFlight} until installed, so the demand pass does not re-request them.
     *
     * @private
     */
    _drainArrived() {
        const pageBytes = this.world.pageSizeBytes;
        let budget = this.fastLoad ? Infinity : Math.max(this.maxInstallBytesPerFrame, pageBytes);
        let spent = 0;
        // roots first, at up to four times the budget while they load: nothing of a placement
        // draws until they are in, and they are a bounded one-off (a few pages per unique mesh)
        if (!this.rootsLoaded) {
            const rootBudget = budget * 4;
            while (this._arrivedRootsHead < this._arrivedRoots.length && spent < rootBudget) {
                const { globalPage, words } = this._arrivedRoots[this._arrivedRootsHead++];
                this._settleRoot(globalPage);
                this._installPage(globalPage, words, true);
                spent += pageBytes;
            }
            if (this._arrivedRootsHead === this._arrivedRoots.length) {
                this._arrivedRoots.length = 0;
                this._arrivedRootsHead = 0;
                if (this._rootRunsPending === 0) this.rootsLoaded = true;
            }
            budget = Math.max(budget - spent, 0);
            spent = 0;
        }
        while (this._arrivedHead < this._arrived.length && spent < budget) {
            const { globalPage, words } = this._arrived[this._arrivedHead++];
            this._settleFloor(globalPage);
            this.inFlight.delete(globalPage);
            if (this._protected && !this._protected.has(globalPage)) this.installedUnwanted++;
            this._installPage(globalPage, words, false);
            spent += pageBytes;
        }
        if (this._arrivedHead > 0 && this._arrivedHead === this._arrived.length) {
            this._arrived.length = 0;
            this._arrivedHead = 0;
        } else if (this._arrivedHead > 1024) {
            this._arrived = this._arrived.slice(this._arrivedHead);
            this._arrivedHead = 0;
        }
    }

    /**
     * @param {number} page - A page whose residency entry changed.
     * @private
     */
    _markDirty(page) {
        this._residencyDirty = true;
        if (page < this._dirtyMin) this._dirtyMin = page;
        if (page > this._dirtyMax) this._dirtyMax = page;
    }

    _flushResidency() {
        if (this._residencyDirty) {
            // only the span that changed: the table is a word per page of the whole world, and
            // most frames install a few dozen pages
            const first = this._dirtyMin;
            this.world.residencyBuffer.write(first * 4, this.world.residency, first, this._dirtyMax - first + 1);
            this._residencyDirty = false;
            this._dirtyMin = Infinity;
            this._dirtyMax = -1;
        }
    }

    _pump() {
        const maxRuns = this.fastLoad ? MAX_IN_FLIGHT_RUNS * 4 : MAX_IN_FLIGHT_RUNS;
        if (this._activeRuns >= maxRuns || !this._queue.length) return;
        // take a batch of queued pages per stream and coalesce into runs
        const byStream = new Map();
        for (const page of this._queue) {
            const stream = this._streamOf(page);
            let list = byStream.get(stream);
            if (!list) {
                list = []; byStream.set(stream, list);
            }
            list.push(page - stream.pageBase);
        }
        this._queue.length = 0;

        for (const [stream, localPages] of byStream) {
            const runs = stream.fetcher.buildRuns(localPages);
            for (const run of runs) {
                this._activeRuns++;
                const stillWanted = this.dropUnwanted ? () => this._runWanted(stream, run) : null;
                stream.fetcher.fetchRange(run.blob, run.offset, run.length, undefined, stillWanted).then((bytes) => {
                    if (!bytes) {
                        // dropped as unwanted, or the scheduler was cleared (director destroyed):
                        // nothing arrives, and demand may ask for these pages again
                        this.droppedPages += run.pages.length;
                        for (const { localPage } of run.pages) this._settleFailed(stream.pageBase + localPage);
                        return;
                    }
                    const pageWordsSize = stream.resource.manifest.pageSizeBytes / 4;
                    // Queue the arrivals; the frame tick installs them against a byte
                    // budget. Runs coalesce contiguous pages, so a single completion can
                    // carry hundreds of pages - installing them all here would push
                    // megabytes of uploads into one frame and show up as a hitch.
                    for (const { localPage, byteOffset } of run.pages) {
                        const globalPage = stream.pageBase + localPage;
                        this._arrived.push({
                            globalPage,
                            words: pageWords(bytes, byteOffset, pageWordsSize)
                        });
                    }
                }).catch((err) => {
                    Debug.error(`MeshletResidency: run fetch failed: ${err.message}`);
                    this._failStream(stream, err);
                    for (const { localPage } of run.pages) {
                        this._settleFailed(stream.pageBase + localPage);
                    }
                }).finally(() => {
                    this._activeRuns--;
                });
            }
        }
    }

    /**
     * Whether any page of a queued run is still in the cut the latest readback asked for.
     *
     * @param {object} stream - The run's stream.
     * @param {{ pages: Array<{ localPage: number }> }} run - The run.
     * @returns {boolean} False when none is.
     * @private
     */
    _runWanted(stream, run) {
        const wanted = this._protected;
        if (!wanted) return true;
        for (const { localPage } of run.pages) {
            if (wanted.has(stream.pageBase + localPage)) return true;
        }
        return false;
    }

    /**
     * Forgets a page whose fetch was dropped or failed: demand may request it again, and a floor
     * page stops holding up {@link floorLoaded}.
     *
     * @param {number} globalPage - The page.
     * @private
     */
    _settleFailed(globalPage) {
        this.inFlight.delete(globalPage);
        this._settleFloor(globalPage);
    }

    /**
     * Stops a floor page holding up its resource and {@link floorLoaded}.
     *
     * @param {number} globalPage - The page.
     * @private
     */
    _settleFloor(globalPage) {
        if (this._floorPending.delete(globalPage)) {
            const stream = this._streamOf(globalPage);
            if (stream) stream.floorPending--;
        }
    }

    /**
     * Stops a root page counting as in flight: it arrived (and installs next), or its fetch
     * failed.
     *
     * @param {number} globalPage - The page.
     * @private
     */
    _settleRoot(globalPage) {
        if (this.inFlight.delete(globalPage)) {
            const stream = this._streamOf(globalPage);
            if (stream) stream.rootsPending--;
        }
    }

    /**
     * Load state of one streamed resource: its root pages and its playable floor.
     *
     * @param {object} resource - The resource (a MeshletResource in this world).
     * @returns {{ playable: boolean, failed: boolean, totalBytes: number, loadedBytes: number }|null}
     * Whether its roots and floor are resident (on bakes without sloppy flags, also that the
     * view's cut has converged), whether its stream was given up on, and its required and
     * resident page bytes; null when the resource is not in this world.
     */
    streamStatus(resource) {
        const stream = this._streams.find(s => s.resource === resource);
        if (!stream) return null;
        const pageBytes = this.world.pageSizeBytes;
        const total = stream.rootsTotal + stream.floorTotal;
        const pending = stream.rootsPending + stream.floorPending;
        const loaded = this.rootsResident && this.floorRequested && pending === 0;
        const converged = stream.resource.manifest.sloppyFlags === true || stream.settledReadbacks >= SETTLED_READBACKS;
        return {
            playable: stream.dead || (loaded && converged),
            failed: stream.dead,
            totalBytes: total * pageBytes,
            loadedBytes: (total - pending) * pageBytes
        };
    }

    /**
     * Per-frame tick: upload freshly arrived residency changes, process the completed request
     * readback, queue fetches and kick the next readback. Call before the culler dispatches.
     */
    frameUpdate() {
        this.frame++;
        const world = this.world;

        this._drainArrived();
        if (!this._headroomChecked && this.rootsLoaded && this.demandSettled) this._growForHeadroom();
        world.pageWrites?.flush();
        this._flushResidency();

        if (!this.rootsResident) {
            return;
        }

        // kick a request-marks readback when the previous one completed. The copy is recorded
        // on the current command encoder ahead of this frame's cull dispatch, so it captures
        // last frame's marks; the buffer is then cleared in-encoder for the coming frame.
        if (!this._readbackBusy) {
            this._readbackBusy = true;
            // marks recorded before the roots landed say nothing about convergence: the GPU
            // admits no instance until its roots are resident
            const afterRoots = this.rootsLoaded;
            const requestsSize = (world.totalPages + (world.materialRowCount ?? 0)) * 4;
            this.readbackPool.read(world.requestsBuffer, 0, requestsSize, this._requestData).then((data) => {
                this._readbackBusy = false;
                this._processRequests(data, afterRoots);
                // texture-mip feedback marks live after the page marks - hand them to the
                // texture residency (same readback, same clear)
                if (!this._destroyed && world.materialRowCount) {
                    this.onTexelRateMarks?.(data.subarray(world.totalPages));
                }
            }).catch(() => {
                this._readbackBusy = false;
            });
            world.requestsBuffer.clear(0, requestsSize);
        }
    }

    /**
     * Records a failed fetch on a stream: a fatal failure or a 404-class status kills it
     * outright, anything else backs it off exponentially and kills it after repeated failures.
     *
     * @param {object} stream - The stream.
     * @param {Error & { status?: number }} err - The failure; `status` is the HTTP status of a
     * response that was not ok.
     * @param {boolean} [fatal] - The stream cannot do without what failed (its roots).
     * @private
     */
    _failStream(stream, err, fatal = false) {
        const status = err?.status;
        stream.failures++;
        if (fatal || status === 404 || status === 403 || status === 410 || stream.failures >= MAX_STREAM_FAILURES) {
            if (!stream.dead) {
                stream.dead = true;
                // a broken asset package must be diagnosable in release builds too
                console.error(`MeshletResidency: giving up on ${stream.resource.manifest.blobs[0]?.uri ?? 'a resource'} after ${stream.failures} failed fetch(es): ${err?.message ?? err}`);
            }
            return;
        }
        stream.retryAt = now() + RETRY_BASE_MS * (1 << stream.failures);
    }

    /** @type {number} - streams given up on after fetch failures. */
    get deadStreams() {
        return this._streams.reduce((n, s) => n + (s.dead ? 1 : 0), 0);
    }

    /**
     * Per-stream form of the convergence test: a stream is settled when none of its pages is
     * missing or in flight (or nothing missing could fit in the pool).
     *
     * @param {number[]} missing - Pages the cut wants that are not resident, ascending by stream.
     * @param {number} budget - Slots available for fetching this readback.
     * @param {boolean} afterRoots - The readback was kicked after the roots landed.
     * @private
     */
    _updateStreamSettled(missing, budget, afterRoots) {
        const streams = this._streams;
        if (!streams.length) return;
        const busy = new Uint8Array(streams.length);
        const markBusy = (page) => {
            const stream = this._streamOf(page);
            if (stream) busy[stream.index] = 1;
        };
        if (budget > 0) for (const page of missing) markBusy(page);
        for (const page of this.inFlight) markBusy(page);
        for (let i = 0; i < streams.length; i++) {
            streams[i].settledReadbacks = (afterRoots && !busy[i]) ? streams[i].settledReadbacks + 1 : 0;
        }
    }

    _processRequests(marks, afterRoots = true) {
        if (this._destroyed) return;
        const world = this.world;
        const wanted = this._wanted ??= new WantedPages(world.totalPages);
        wanted.clear();

        // PAGE_REQUEST.USED = resident page the GPU used this frame (touch + protect),
        // PAGE_REQUEST.MISSING = missing page the cut wanted (fetch candidate)
        const missing = [];
        const time = now();
        const streams = this._streams;
        let si = 0; // streams are ordered by pageBase, pages ascend: one pass tracks the stream
        for (let p = 0; p < world.totalPages; p++) {
            const mark = marks[p];
            if (mark === PAGE_REQUEST.NONE) continue;
            wanted.add(p);
            if (mark === PAGE_REQUEST.USED) {
                const slot = world.residency[p];
                if (slot !== PAGE_NOT_RESIDENT) {
                    this.slotLastUsed[slot] = this.frame;
                }
            } else if (world.residency[p] === PAGE_NOT_RESIDENT && !this.inFlight.has(p)) {
                // in flight = queued, being fetched, or arrived and awaiting install: the GPU may
                // keep marking such a page every frame, and it is never requested twice
                while (si + 1 < streams.length && p >= streams[si + 1].pageBase) si++;
                const stream = streams[si];
                if (stream.dead || stream.retryAt > time) continue;
                missing.push(p);
            }
        }
        this._protected = wanted;
        this.lastMissingWanted = missing.length;
        missing.sort(this._compareRequests);

        // only fetch what can actually be installed: free slots plus cold (unpinned, unused)
        // slots. Fetching beyond that would evict hot pages or be dropped on arrival - the
        // starved-pool steady state is the coarser ancestor fallback, not fetch churn.
        let evictable = 0;
        for (let s = 0; s < this.slotPage.length; s++) {
            const page = this.slotPage[s];
            if (page !== PAGE_NOT_RESIDENT && !this.slotPinned[s] && !wanted.has(page)) evictable++;
        }
        const budget = Math.max(this._slotsAvailable + evictable - this.inFlight.size, 0);
        // converged: nothing in flight, and nothing missing - or nothing that could fit (a pool
        // too small for the cut settles at the coarser fallback and must not wait forever)
        const settled = afterRoots && this.inFlight.size === 0 && (missing.length === 0 || budget === 0);
        this._settledReadbacks = settled ? this._settledReadbacks + 1 : 0;
        this._updateStreamSettled(missing, budget, afterRoots);
        for (let i = 0; i < Math.min(missing.length, budget); i++) {
            this.inFlight.add(missing[i]);
            this._queue.push(missing[i]);
        }
        this._pump();
    }
}

export { MeshletResidency };
