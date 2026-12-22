import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { BUFFERUSAGE_COPY_DST } from '../../platform/graphics/constants.js';
import { CUT_CHILD_U32S, CUT_ROW, CUT_ROW_HEADER_U32S, MESHLET_DATA as M, MESHLET_DATA_U32S } from './constants.js';
import { bucketOfMeshletFlags } from './meshlet-material-table.js';
import {
    U32Builder, buildCutTable, buildMeshletGroups, collectFloorPages, relocateCutTable
} from './meshlet-cut-table.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { CutTable } from './meshlet-cut-table.js'
 */

/**
 * Supplies a world's meshlet records one primitive at a time, so the cut tables can be built
 * without the whole world's records in memory at once.
 *
 * @typedef {object} MeshletRecordSource
 * @property {number} count - Meshlets in the world.
 * @property {(first: number, count: number) => Uint32Array} get - The world records of the
 * primitive starting at meshlet `first`; the cut writes its derived words into them.
 * @property {(first: number, records: Uint32Array) => void} done - Called once per primitive with
 * the records as the cut left them, ready to upload.
 * @property {(first: number, source: Uint32Array) => ({ table: CutTable, pageBase: number, bucket?: number }|null)} [cutTable] -
 * The primitive's local cut tables, page base and optional runtime draw bucket,
 * when the source keeps them (built or loaded earlier); null or absent builds them from the
 * records `get` returned.
 * @ignore
 */

/**
 * @param {Uint32Array|MeshletRecordSource} meshlets - Whole-world records (the tables' tests
 * build from one array), or a per-primitive source.
 * @returns {MeshletRecordSource} A per-primitive source.
 */
function recordSource(meshlets) {
    if (!(meshlets instanceof Uint32Array)) return meshlets;
    return {
        count: meshlets.length / MESHLET_DATA_U32S,
        get: (first, count) => meshlets.subarray(first * MESHLET_DATA_U32S, (first + count) * MESHLET_DATA_U32S),
        done: () => {}
    };
}

/**
 * Where and how much each page matters, for ordering downloads ahead of demand (see
 * MeshletPrefetcher). An entry is one page of one primitive.
 *
 * @typedef {object} PageReach
 * @property {Uint32Array} pages - Per entry, its world-global page.
 * @property {Float32Array} bounds - Per entry five floats in primitive space: a sphere around the
 * groups that refine into the page, then the largest error refining them removes.
 * @property {Uint32Array} primStart - Per primitive its first entry, then the entry count.
 * @property {Uint32Array} instanceStart - Per primitive its first slot in `instances`, then the
 * instance count.
 * @property {Uint32Array} instances - Instance indices, grouped by primitive.
 * @ignore
 */

/**
 * Collects a primitive's {@link PageReach} entries from its cut table.
 *
 * @param {CutTable} table - The table.
 * @param {number} pageBase - Added to the table's pages.
 * @param {number[]} pages - Receives the pages.
 * @param {number[]} bounds - Receives the spheres and errors.
 * @ignore
 */
function collectPageReach(table, pageBase, pages, bounds) {
    const words = table.words;
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const entries = new Map();
    for (let o = 0; o < table.rootOffset;) {
        const pagesAt = o + CUT_ROW_HEADER_U32S + words[o + CUT_ROW.PARENT_COUNT] * 3;
        const pageCount = words[o + CUT_ROW.PAGE_COUNT];
        const x = floats[o + CUT_ROW.GROUP_SPHERE];
        const y = floats[o + CUT_ROW.GROUP_SPHERE + 1];
        const z = floats[o + CUT_ROW.GROUP_SPHERE + 2];
        const r = floats[o + CUT_ROW.GROUP_SPHERE + 3];
        const error = floats[o + CUT_ROW.GROUP_ERROR];
        for (let i = 0; i < pageCount; i++) {
            const page = words[pagesAt + i];
            const at = entries.get(page);
            if (at === undefined) {
                entries.set(page, bounds.length);
                pages.push(page + pageBase);
                bounds.push(x, y, z, r, error);
            } else {
                // around the first group's centre: a page's groups are neighbours
                bounds[at + 3] = Math.max(bounds[at + 3], Math.hypot(x - bounds[at], y - bounds[at + 1], z - bounds[at + 2]) + r);
                bounds[at + 4] = Math.max(bounds[at + 4], error);
            }
        }
        const ownedAt = pagesAt + pageCount;
        const childAt = ownedAt + 1 + words[ownedAt];
        o = childAt + 1 + words[childAt] * CUT_CHILD_U32S;
    }
}

/** GPU tables shared by every view's resident, capacity-bounded cut. @ignore */
class MeshletCutData {
    /**
     * Per cut stage, its group LOD level (coarsest first).
     *
     * @type {number[]}
     */
    stageLevels;

    /**
     * Global pages of the playable floor (see {@link collectFloorPages}), roots included,
     * coarsest first - the order to load them in when the pool cannot hold them all.
     *
     * @type {number[]}
     */
    floorPages;

    /** @type {StorageBuffer} - per instance its root header offset, then the group rows. */
    groups;

    /** @type {PageReach} */
    pageReach;

    /**
     * @param {GraphicsDevice} device - Device.
     * @param {Uint32Array|MeshletRecordSource} meshlets - World records, whole or one primitive at
     * a time; reserved words receive primitive-local birth representatives.
     * @param {{ count: number, first: (instance: number) => number, meshletCount: (instance: number) => number }} instances - The
     * world's instances: per instance, its primitive's first world-global meshlet and meshlet count.
     */
    constructor(device, meshlets, instances) {
        const records = recordSource(meshlets);
        const words = new U32Builder();
        const levelSet = new Set();
        // per primitive (by its first meshlet), its root header offset
        const primitives = new Map();
        const floorPages = new Map();
        const instanceCount = instances.count;
        const reachPages = [];
        const reachBounds = [];
        const primStart = [];
        const primIndex = new Map();
        const instancePrim = new Uint32Array(instanceCount);
        // Leading words [0, instanceCount): each instance's root header offset in cutGroups.
        for (let i = 0; i < instanceCount; i++) words.push1(0);
        for (let instance = 0; instance < instanceCount; instance++) {
            const first = instances.first(instance);
            const count = instances.meshletCount(instance);
            let rootOffset = primitives.get(first);
            if (rootOffset === undefined) {
                const source = records.get(first, count);
                const kept = records.cutTable?.(first, source) ?? null;
                // records the world rebased are built from as they are, so no page base remains
                const table = kept?.table ?? buildCutTable(source);
                const pageBase = kept?.pageBase ?? 0;
                for (let m = 0; m < count; m++) source[m * MESHLET_DATA_U32S + M.BIRTH_GROUP] = table.birth[m];
                for (const level of table.levels) levelSet.add(level);
                for (let f = 0; f < table.floor.length; f += 2) {
                    const page = table.floor[f] + pageBase;
                    if (!(floorPages.get(page) >= table.floor[f + 1])) floorPages.set(page, table.floor[f + 1]);
                }
                // Admission must charge the same bucket as refinement and drawing. A material
                // can move a primitive after baking, for example to draw transmission later.
                const bucket = kept?.bucket ?? bucketOfMeshletFlags(source[M.FLAGS]);
                primIndex.set(first, primStart.length);
                primStart.push(reachPages.length);
                collectPageReach(table, pageBase, reachPages, reachBounds);
                rootOffset = relocateCutTable(table, words, first, pageBase, bucket);
                records.done(first, source);
                primitives.set(first, rootOffset);
            }
            words.data[instance] = rootOffset;
            instancePrim[instance] = primIndex.get(first);
        }
        // instances grouped by primitive
        const instanceStart = new Uint32Array(primStart.length + 1);
        for (const prim of instancePrim) instanceStart[prim + 1]++;
        for (let p = 0; p < primStart.length; p++) instanceStart[p + 1] += instanceStart[p];
        const cursor = instanceStart.slice();
        const grouped = new Uint32Array(instanceCount);
        for (let i = 0; i < instanceCount; i++) grouped[cursor[instancePrim[i]]++] = i;
        primStart.push(reachPages.length);
        this.pageReach = {
            pages: Uint32Array.from(reachPages),
            bounds: Float32Array.from(reachBounds),
            primStart: Uint32Array.from(primStart),
            instanceStart,
            instances: grouped
        };
        this.stageLevels = Array.from(levelSet).sort((a, b) => b - a);
        const create = (values) => {
            const buffer = new StorageBuffer(device, Math.max(values.byteLength, 16), BUFFERUSAGE_COPY_DST);
            if (values.length) buffer.write(0, values);
            return buffer;
        };
        this.groups = create(words.view());
        this.floorPages = Array.from(floorPages.keys()).sort((a, b) => (floorPages.get(b) - floorPages.get(a)) || (a - b));
    }

    destroy() {
        this.groups.destroy();
    }
}

export { buildMeshletGroups, collectFloorPages, collectPageReach, MeshletCutData };
