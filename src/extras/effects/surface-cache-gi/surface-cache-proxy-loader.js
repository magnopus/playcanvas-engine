import { Debug } from '../../../core/debug.js';
import { MeshletLightingTable } from '../../../scene/meshlet/meshlet-lighting.js';
import { FETCH_PRIORITY_IDLE } from '../../../scene/meshlet/streaming/meshlet-fetch-scheduler.js';
import { MeshletPageFetcher } from '../../../scene/meshlet/streaming/meshlet-page-fetcher.js';

/**
 * @import { MeshletLightingProxy } from '../../../scene/meshlet/meshlet-lighting.js'
 * @import { MeshletResource } from '../../../scene/meshlet/meshlet-resource.js'
 * @import { MeshletWorld } from '../../../scene/meshlet/meshlet-world.js'
 */

// The most requests at a time, and the most bytes of each. Requests which are sent are not interrupted, so with
// more, the pages the camera waits for would have to wait for these
const MAX_REQUESTS = 2;
const MAX_REQUEST_BYTES = 2 * 1024 * 1024;

// the most bytes between two proxies of a request
const MAX_GAP_BYTES = 128 * 1024;

// The size of all files up to which they are loaded as a whole, rather than what is needed of them
const MAX_WHOLE_BYTES = 32 * 1024 * 1024;

// the bytes of proxies to keep, of which those not needed for the longest time make room for others
const MAX_LOADED_BYTES = 64 * 1024 * 1024;

// How often a table is requested before its asset goes without proxies, and the milliseconds to wait before
// requesting something again, which double each time up to the most
const MAX_FAILURES = 4;
const RETRY_DELAY = 1000;
const MAX_RETRY_DELAY = 16000;

// How long to wait for the next table, in milliseconds. They come one shortly after the other, unless the requests
// for them are held back
const MAX_TABLE_WAIT = 1000;

/**
 * What is known of the proxies of an asset in the scene.
 *
 * @typedef {object} ProxyAsset
 * @property {MeshletResource} resource - The asset.
 * @property {MeshletPageFetcher|null} fetcher - Requests its file.
 * @property {MeshletLightingTable|null} table - The table of its proxies, once loaded.
 * @property {boolean} busy - Whether the table is requested.
 * @property {number} failures - The failed requests since the last one which did not.
 * @property {number} retryAt - The time from which on to request again.
 * @property {MeshletLightingProxy[]} wanted - The proxies to load, in their order in the file.
 * @property {Set<MeshletLightingProxy>} requested - Those of which the request is on its way.
 * @ignore
 */

/**
 * Loads the lighting proxies of meshlets, in the order they are needed, and behind all the camera needs.
 *
 * @ignore
 */
class SurfaceCacheProxyLoader {
    /** Increases when anything arrives. */
    version = 0;

    /** Increases when a table does. */
    tableVersion = 0;

    /** The assets in the scene. @type {Map<MeshletResource, ProxyAsset>} */
    assets = new Map();

    /**
     * The tables of assets, with what is loaded of their proxies, for as long as the assets are loaded. The
     * hierarchies refer to the proxies, so an asset which comes back to the scene needs the same ones.
     *
     * @type {WeakMap<MeshletResource, MeshletLightingTable>}
     * @private
     */
    _tables = new WeakMap();

    /** The proxies to load, the most urgent first. @type {{ proxy: MeshletLightingProxy, asset: ProxyAsset }[]} @private */
    _queue = [];

    /** The first of them which may not be loaded. @private */
    _first = 0;

    /** When a table last arrived, or was found to be missing. @private */
    _tableTime = 0;

    /** The proxies loaded on their own, those not needed for the longest time first, and the tables they are of. @type {Map<MeshletLightingProxy, MeshletLightingTable>} @private */
    _loaded = new Map();

    /** The bytes they take. @private */
    _loadedBytes = 0;

    /** The number of requests on their way. @private */
    _requests = 0;

    /**
     * The number of assets whose table is not there yet.
     *
     * @type {number}
     */
    get pending() {
        let count = 0;
        for (const { table, failures } of this.assets.values()) {
            if (!table && failures < MAX_FAILURES) count++;
        }
        return count;
    }

    /**
     * Whether the tables of some assets are about to arrive. They can also take long, as anything the camera
     * needs is loaded before them.
     *
     * @type {boolean}
     */
    get starting() {
        if (performance.now() - this._tableTime > MAX_TABLE_WAIT) return false;
        for (const { table, failures } of this.assets.values()) {
            if (!table && failures === 0) return true;
        }
        return false;
    }

    /**
     * Sets the assets in the scene. Requests for others are dropped.
     *
     * @param {Map<MeshletResource, MeshletWorld>} resources - The assets with proxies, each with a world placing it.
     */
    setAssets(resources) {
        const { assets } = this;
        for (const resource of assets.keys()) {
            if (!resources.has(resource)) assets.delete(resource);
        }
        for (const [resource, world] of resources) {
            if (assets.has(resource)) continue;
            const source = world.streamInfo.find(info => info.resource === resource);
            const table = this._tables.get(resource) ?? null;
            if (!table) this._tableTime = performance.now();
            const { uri, byteLength, hash } = resource.lighting;
            const options = { ...source?.fetchOptions, cacheVersion: hash };
            assets.set(resource, {
                resource,
                fetcher: source ? new MeshletPageFetcher({ blobs: [{ uri, byteLength }] }, source.baseUrl, options, world.fetchScheduler) : null,
                table,
                busy: false,
                failures: source ? 0 : MAX_FAILURES,
                retryAt: 0,
                wanted: [],
                requested: new Set()
            });
        }
    }

    /**
     * Sets the proxies to load, in place of those of the last call.
     *
     * @param {{ proxy: MeshletLightingProxy, asset: ProxyAsset }[]} queue - The proxies, the most urgent first.
     */
    request(queue) {
        const { _loaded: loaded } = this;
        this._queue = queue;
        this._first = 0;
        for (const asset of this.assets.values()) asset.wanted = [];
        for (const { proxy, asset } of queue) {
            if (!proxy.loaded) {
                asset.wanted.push(proxy);
            } else if (loaded.delete(proxy)) {
                loaded.set(proxy, asset.table);
            }
        }
        for (const { wanted } of this.assets.values()) wanted.sort((a, b) => a.byteOffset - b.byteOffset);

        // the lamps in the scene are kept, as their triangles are needed whenever others come or go
        const needed = new Set(queue.map(({ proxy }) => proxy));
        const placed = new Set(Array.from(this.assets.values(), ({ table }) => table));
        for (const [proxy, table] of loaded) {
            if (this._loadedBytes <= MAX_LOADED_BYTES || needed.has(proxy)) break;
            if (proxy.emissive && placed.has(table)) continue;
            loaded.delete(proxy);
            this._loadedBytes -= proxy.byteLength;
            proxy.unload();
        }
    }

    /**
     * Sends the next requests.
     */
    update() {
        if (this._requests >= MAX_REQUESTS) return;
        const now = performance.now();
        const { assets, _queue: queue } = this;
        let bytes = 0;
        for (const { resource } of assets.values()) bytes += resource.lighting.byteLength;
        for (const asset of assets.values()) {
            if (this._requests >= MAX_REQUESTS) return;
            if (!asset.table && !asset.busy && asset.failures < MAX_FAILURES && now >= asset.retryAt) {
                this._loadTable(asset, bytes <= MAX_WHOLE_BYTES);
            }
        }

        while (this._first < queue.length && queue[this._first].proxy.loaded) this._first++;
        for (let i = this._first; i < queue.length && this._requests < MAX_REQUESTS; i++) {
            const { proxy, asset } = queue[i];
            if (!proxy.loaded && !asset.requested.has(proxy) && now >= asset.retryAt && assets.get(asset.resource) === asset) {
                this._loadRun(asset, proxy);
            }
        }
    }

    /**
     * @param {ProxyAsset} asset - An asset.
     * @param {boolean} whole - Whether to load all of the proxies with the table.
     * @private
     */
    _loadTable(asset, whole) {
        const { uri, byteLength, tableByteLength } = asset.resource.lighting;
        asset.busy = true;
        this._fetch(asset, 0, whole ? byteLength : tableByteLength, () => true, (bytes) => {
            asset.busy = false;
            if (!bytes) return;
            try {
                const table = new MeshletLightingTable(bytes);
                if (whole) {
                    // it can be a part of a larger response
                    const file = bytes.slice();
                    for (let part = 0; part < table.partCount; part++) {
                        for (const proxy of table.getLevels(part)) proxy.load(file, 0);
                    }
                }
                asset.table = table;
                this._tables.set(asset.resource, table);
                this._tableTime = performance.now();
                this.tableVersion++;
            } catch (error) {
                Debug.error(`SurfaceCacheGiEffect: failed to read the lighting proxies ${uri}: ${error.message}`);
                asset.failures = MAX_FAILURES;
            }
        });
    }

    /**
     * Loads a proxy, and the others which are close to it in the file.
     *
     * @param {ProxyAsset} asset - The asset.
     * @param {MeshletLightingProxy} proxy - The proxy.
     * @private
     */
    _loadRun(asset, proxy) {
        const { wanted, requested } = asset;
        const isMissing = other => !other.loaded && !requested.has(other);
        const run = [proxy];
        let start = proxy.byteOffset;
        let end = start + proxy.byteLength;
        let next = wanted.indexOf(proxy) + 1;
        let previous = next - 2;
        for (let grown = true; grown;) {
            grown = false;
            while (next < wanted.length && !isMissing(wanted[next])) next++;
            while (previous >= 0 && !isMissing(wanted[previous])) previous--;
            const after = wanted[next];
            if (after && after.byteOffset - end <= MAX_GAP_BYTES && after.byteOffset + after.byteLength - start <= MAX_REQUEST_BYTES) {
                end = after.byteOffset + after.byteLength;
                run.push(after);
                next++;
                grown = true;
            }
            const before = wanted[previous];
            if (before && start - before.byteOffset - before.byteLength <= MAX_GAP_BYTES && end - before.byteOffset <= MAX_REQUEST_BYTES) {
                start = before.byteOffset;
                run.push(before);
                previous--;
                grown = true;
            }
        }

        // it can wait for long behind what the camera needs, and others be more urgent by then
        const isWanted = () => asset.wanted.some(({ byteOffset }) => byteOffset >= start && byteOffset < end);

        run.forEach(other => requested.add(other));
        this._fetch(asset, start, end - start, isWanted, (bytes) => {
            for (const other of run) {
                requested.delete(other);
                if (!bytes || other.loaded) continue;
                const { byteOffset, byteLength } = other;
                other.load(bytes.slice(byteOffset - start, byteOffset - start + byteLength), byteOffset);
                this._loaded.set(other, asset.table);
                this._loadedBytes += byteLength;
            }
        });
    }

    /**
     * @param {ProxyAsset} asset - The asset.
     * @param {number} offset - The offset of the bytes in its file.
     * @param {number} length - The number of bytes.
     * @param {() => boolean} isWanted - Whether they are still wanted, when the request is about to be sent.
     * @param {(bytes: Uint8Array|null) => void} done - Receives the bytes, or null when they did not arrive.
     * @private
     */
    _fetch(asset, offset, length, isWanted, done) {
        const { fetcher, resource } = asset;

        // the asset can leave the scene meanwhile, and also be back as another one
        const isPlaced = () => this.assets.get(resource) === asset;
        this._requests++;
        fetcher.fetchRange(0, offset, length, FETCH_PRIORITY_IDLE, () => isPlaced() && isWanted()).then((bytes) => {
            asset.failures = 0;
            return bytes;
        }, (error) => {
            asset.retryAt = performance.now() + Math.min(RETRY_DELAY * 2 ** asset.failures, MAX_RETRY_DELAY);
            if (++asset.failures === MAX_FAILURES) {
                Debug.error(`SurfaceCacheGiEffect: failed to load the lighting proxies ${resource.lighting.uri}: ${error.message}`);
            }
            return null;
        }).then((bytes) => {
            this._requests--;
            this.version++;
            done(isPlaced() ? bytes : null);
        });
    }
}

export { SurfaceCacheProxyLoader };
