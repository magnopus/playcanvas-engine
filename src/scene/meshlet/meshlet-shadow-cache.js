// One rolling window per clip level. Each 128² physical tile leaves two guard texels per edge.
// Reserve page addresses up front so changing the frustum keeps cached pages valid.
const SHADOW_LEVELS = 16;
const SHADOW_GRID = 32;
const SHADOW_INTERIOR = 124;
const SHADOW_PITCH = 1 / 64;
const SHADOW_PLANE = SHADOW_GRID * SHADOW_GRID;
const SHADOW_PAGES = SHADOW_PLANE * SHADOW_LEVELS;
// A fog hit can coincide with any number of surface pixels in the same histogram bin.
const SHADOW_FOG_BIT = 0x80000000;
const PIXEL_MASK = SHADOW_FOG_BIT - 1;

// The eye can be anywhere inside its tile. Leave one tile for snapping on the positive edge.
const WINDOW_RADIUS = (SHADOW_GRID / 2 - 1) * SHADOW_INTERIOR * SHADOW_PITCH;

/**
 * Include both the desired pitch at the far plane and the outermost frustum corner.
 *
 * @param {number} distance - Maximum view depth.
 * @param {number} pitchScale - Shadow texels per screen pixel at unit depth.
 * @param {number} extent - Largest absolute light-plane ray component at unit depth.
 * @returns {number} Number of active clip levels.
 * @ignore
 */
const shadowLevelCount = (distance, pitchScale, extent) => {
    const scale = distance * Math.max(pitchScale, extent / WINDOW_RADIUS);
    return Math.min(SHADOW_LEVELS, 1 + Math.ceil(Math.log2(Math.max(1, scale))));
};

// The pending value matches a set resident bit so refresh() can copy the mask.
const REFRESH_PENDING = 1;
const REFRESH_SCHEDULED = 2;

/**
 * Reserves physical slots from receiver histograms. The atlas publishes admitted pages separately.
 * Count misses before installing this frame's requests so the results include one frame of latency.
 * The last histogram bin holds receivers outside all clip windows.
 *
 * @ignore
 */
class MeshletShadowCache {
    x = new Int32Array(SHADOW_PAGES);

    y = new Int32Array(SHADOW_PAGES);

    last = new Uint32Array(SHADOW_PAGES);

    resident = new Uint8Array(SHADOW_PAGES);

    // Keep the physical slot until its replacement depth is admitted. A refresh
    // differs from a first fill because rejection must preserve the old mapping.
    dirty = new Uint8Array(SHADOW_PAGES);

    refreshes = new Uint32Array(SHADOW_PAGES);

    slots = new Uint16Array(SHADOW_PAGES);

    tickets = new Uint32Array(SHADOW_PAGES);

    retries = new Uint8Array(SHADOW_PAGES);

    serial = 0;

    candidates = new Uint32Array(SHADOW_PAGES);

    cold = new Uint32Array(SHADOW_PAGES);

    /** @type {Uint32Array} */
    counts = new Uint32Array(0);

    pages = 0;

    newPages = 0;

    missing = 0;

    updates = 0;

    receivers = 0;

    fallback = 0;

    reused = 0;

    reuseGap = 0;

    frame = 0;

    size = 0;

    levels = new Uint32Array(SHADOW_LEVELS);

    pixels = new Uint32Array(SHADOW_LEVELS);

    byAge = (a, b) => this.last[a] - this.last[b];

    byCoverage = (a, b) => (this.counts[b] & PIXEL_MASK) - (this.counts[a] & PIXEL_MASK);

    /**
     * @param {number} capacity - Fine tile slots.
     * @param {number} budget - Maximum tiles refreshed per frame.
     */
    constructor(capacity, budget) {
        this.capacity = capacity;
        this.budget = budget;
        this.free = new Uint16Array(capacity);
        this.reset();
    }

    reset() {
        this.frame = 0;
        this.size = 0;
        this.last.fill(0);
        this.resident.fill(0);
        this.dirty.fill(0);
        this.retries.fill(0);
        for (let i = 0; i < this.capacity; i++) this.free[i] = i;
    }

    // Streaming can improve the caster cut without invalidating existing depths.
    refresh() {
        this.dirty.set(this.resident);
        this.retries.fill(0);
    }

    /**
     * @param {Uint32Array} tickets - Pairs of page IDs and reservation tickets.
     * @param {number} count - Scheduled pages.
     * @param {Uint32Array|null} [data] - Readback containing the admission mask.
     * @param {number} [offset] - First mask word.
     */
    retry(tickets, count, data = null, offset = 0) {
        for (let i = 0; i < count; i++) {
            if (!data || !(data[offset + (i >> 5)] & (1 << (i & 31)))) {
                this.reject(tickets[i * 2], tickets[i * 2 + 1]);
            }
        }
    }

    // A delayed admission failure must never release a replacement in the same bin.
    reject(id, ticket) {
        if (this.resident[id] && this.tickets[id] === ticket) {
            if (this.dirty[id]) {
                this.dirty[id] = REFRESH_PENDING;
            } else {
                this.release(id);
            }
            this.retries[id] = Math.min(this.retries[id] + 1, 8);
        }
    }

    release(id) {
        this.resident[id] = 0;
        this.dirty[id] = 0;
        this.free[--this.size] = this.slots[id];
    }

    /**
     * @param {Uint32Array} counts - Pixel counts in wrapped page order.
     * @param {number} cx - Camera light-space X.
     * @param {number} cy - Camera light-space Y.
     * @param {boolean} [fog] - The histogram includes volume requests.
     */
    update(counts, cx, cy, fog = false) {
        const { x, y, last, resident, candidates, cold, levels, pixels } = this;
        const frame = ++this.frame;
        this.counts = counts;
        this.newPages = 0;
        this.reused = 0;
        this.reuseGap = 0;
        this.receivers = this.fallback = counts[SHADOW_PAGES];
        this.pages = 0;
        // A previously admitted fog-only tile must not pin the last slot when a visible
        // surface needs it. Limit volume requests before classifying cold residents.
        let spare = this.capacity;
        if (fog) {
            for (let i = 0; i < SHADOW_PAGES && spare > 0; i++) {
                if (counts[i] & PIXEL_MASK) spare--;
            }
        }
        let missing = 0;
        let unused = 0;
        let dirtyCount = 0;
        for (let level = 0; level < SHADOW_LEVELS; level++) {
            const width = SHADOW_INTERIOR * SHADOW_PITCH * (1 << level);
            const left = Math.floor(cx / width) - SHADOW_GRID / 2;
            const bottom = Math.floor(cy / width) - SHADOW_GRID / 2;
            levels[level] = pixels[level] = 0;
            for (let index = 0; index < SHADOW_PLANE; index++) {
                const id = level * SHADOW_PLANE + index;
                const request = counts[id];
                if (!request && !resident[id]) continue;
                const count = request & PIXEL_MASK;

                // A window shift can map a completely different signed world tile to this bin.
                const tx = left + ((index - left) & (SHADOW_GRID - 1));
                const ty = bottom + ((Math.floor(index / SHADOW_GRID) - bottom) & (SHADOW_GRID - 1));
                if (x[id] !== tx || y[id] !== ty) {
                    if (resident[id]) this.release(id);
                    this.retries[id] = last[id] = 0;
                    x[id] = tx;
                    y[id] = ty;
                }
                if (!request || (!count && spare === 0)) {
                    if (resident[id]) cold[unused++] = id;
                    continue;
                }
                if (!count) spare--;
                levels[level]++;
                pixels[level] += count;
                this.pages++;
                this.receivers += count;
                if (!last[id] || last[id] !== frame - 1) this.newPages++;
                if (!resident[id]) {
                    candidates[missing++] = id;
                    this.fallback += count;
                } else if (frame - last[id] > 1) {
                    this.reused++;
                    this.reuseGap += frame - last[id] - 1;
                }
                if (this.dirty[id] === REFRESH_PENDING) this.refreshes[dirtyCount++] = id;
                last[id] = frame;
            }
        }

        // Protect all requested residents. Fill the most visible misses first, evicting cold LRU tiles.
        this.missing = missing;
        const fills = Math.min(missing, this.budget, this.capacity - this.size + unused);
        this.updates = Math.min(fills + dirtyCount, this.budget);
        // Cover holes before refining valid depths. A refresh consumes raster
        // budget but needs neither a free slot nor an eviction.
        if (fills && missing > 1) candidates.subarray(0, missing).sort(this.byCoverage);
        if (this.updates > fills) {
            if (dirtyCount > 1) this.refreshes.subarray(0, dirtyCount).sort(this.byCoverage);
            for (let i = fills; i < this.updates; i++) candidates[i] = this.refreshes[i - fills];
        }
        // An incomplete traversal rejects the whole batch. Reduce its footprint on
        // retry so a dense region cannot keep unrelated tiles from publishing.
        for (let i = 0; i < this.updates; i++) {
            const retries = this.retries[candidates[i]];
            if (retries) this.updates = Math.min(this.updates, Math.max(1, this.budget >> retries));
        }
        const evictions = Math.max(0, Math.min(fills, this.updates) + this.size - this.capacity);
        if (evictions) cold.subarray(0, unused).sort(this.byAge);
        for (let i = 0; i < evictions; i++) {
            this.release(cold[i]);
            this.retries[cold[i]] = 0;
        }
        for (let i = 0; i < this.updates; i++) {
            const id = candidates[i];
            if (i < fills) {
                resident[id] = 1;
                this.slots[id] = this.free[this.size++];
            } else {
                this.dirty[id] = REFRESH_SCHEDULED;
            }
            this.tickets[id] = ++this.serial;
        }
    }
}

export { MeshletShadowCache, shadowLevelCount, SHADOW_FOG_BIT, SHADOW_GRID, SHADOW_INTERIOR, SHADOW_LEVELS, SHADOW_PAGES, SHADOW_PITCH, SHADOW_PLANE };
