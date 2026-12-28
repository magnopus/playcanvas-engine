import { SC_EMPTY, SC_ENTRY_WORDS, SC_LEAF, SC_NODE_WORDS } from './constants.js';
import { BvhBuilder, readWideBox, refitBvh, refitWideBvh, widenBvh } from './surface-cache-bvh.js';

/**
 * @import { Mat4 } from '../../../core/math/mat4.js'
 * @import { WideBvh } from './surface-cache-bvh.js'
 */

/**
 * An instance as the top level sees it.
 *
 * @typedef {object} TopLevelInstance
 * @property {Mat4} transform - Its transform to world space.
 * @property {number} nodeBase - The offset of the nodes of its mesh.
 * @property {number} triBase - The offset of the triangles of its mesh.
 * @property {Float32Array} box - The box of its mesh, the minimum and the maximum.
 * @property {Uint32Array} nodes - The first nodes of its mesh, those nearest to the root.
 * @ignore
 */

// the instances or leaves to look at in one go
const PIECE = 1024;

const _box = new Float32Array(6);

/**
 * Transforms a box, and returns half the area of the one around it.
 *
 * @param {Float32Array} m - The matrix.
 * @param {Float32Array} box - The boxes.
 * @param {number} b - The offset of the box.
 * @param {Float32Array} out - Receives the box.
 * @param {number} o - The offset to write it at.
 * @returns {number} Half the area.
 */
const transformBox = (m, box, b, out, o) => {
    const cx = (box[b] + box[b + 3]) * 0.5, cy = (box[b + 1] + box[b + 4]) * 0.5, cz = (box[b + 2] + box[b + 5]) * 0.5;
    const hx = box[b + 3] - cx, hy = box[b + 4] - cy, hz = box[b + 5] - cz;
    let previous = 0;
    let first = 0;
    let area = 0;
    for (let axis = 0; axis < 3; axis++) {
        const center = m[axis] * cx + m[4 + axis] * cy + m[8 + axis] * cz + m[12 + axis];
        const half = Math.abs(m[axis]) * hx + Math.abs(m[4 + axis]) * hy + Math.abs(m[8 + axis]) * hz;
        out[o + axis] = center - half;
        out[o + 3 + axis] = center + half;
        area += half * previous;
        if (axis === 0) first = half;
        previous = half;
    }
    return (area + previous * first) * 4;
};

/**
 * The hierarchy over the instances of the scene, as of when it was started. What moved while it was built is
 * to be updated once it is complete.
 *
 * The boxes of instances overlap a lot, those of large or concave meshes most, and a ray has to enter
 * each instance whose box it hits. So the leaves are not whole instances: the instances with the largest
 * boxes are opened, and a leaf refers to a node inside the hierarchy of the mesh, which the traversal
 * continues from. Known as re-braiding (Benthin et al. 2017).
 *
 * @ignore
 */
class SurfaceCacheTopLevel {
    /** The number of leaves. */
    count = 0;

    /** The updates of the boxes since the hierarchy was built. */
    refits = 0;

    /** The hierarchy, once it is complete. @type {WideBvh|null} */
    bvh = null;

    /**
     * For each leaf, the instance, the node of its mesh to start at, and the offsets of the nodes and the
     * triangles of the mesh.
     *
     * @type {Uint32Array}
     */
    entries;

    /** The leaves of each instance. @type {Uint32Array} @private */
    _starts;

    /** The boxes of the leaves, in the space of the mesh. @type {Float32Array} @private */
    _boxes;

    /** The same in world space. @type {Float32Array} @private */
    _bounds;

    /** @type {BvhBuilder} @private */
    _builder;

    /** The binary node above each binary node, the root for itself. @type {Uint32Array} @private */
    _parents;

    /** The binary node above each leaf. @type {Uint32Array} @private */
    _leafParents;

    /** The wide node which holds the boxes of each binary node, if one does. @type {Uint32Array} @private */
    _owners;

    /** Whether a leaf below each binary node moved since the last refit. @type {Uint8Array} @private */
    _dirty;

    /** The same for each wide node. @type {Uint8Array} @private */
    _dirtyWide;

    /** The nodes the last refit updated, in order, as far as there are. @type {Uint32Array} */
    updated;

    /** The number of those. */
    updatedCount = 0;

    /** What is left to do. @type {Generator<void>} @private */
    _work;

    /** The time to stop at. @private */
    _deadline = Infinity;

    /**
     * @param {TopLevelInstance[]} instances - The instances.
     * @param {number} target - The number of leaves to open the instances to.
     */
    constructor(instances, target) {
        this._work = this._build(instances, target);
    }

    /**
     * Builds until the hierarchy is complete, or the deadline passes.
     *
     * @param {number} [deadline] - The time to stop at, as given by performance.now.
     * @returns {boolean} True when the hierarchy is complete.
     */
    step(deadline = Infinity) {
        this._deadline = deadline;
        while (!this.bvh) {
            this._work.next();
            if (deadline !== Infinity && performance.now() >= deadline) break;
        }
        return this.bvh !== null;
    }

    /**
     * Does all of the work, in pieces of up to a millisecond.
     *
     * @param {TopLevelInstance[]} instances - The instances.
     * @param {number} target - The number of leaves to open the instances to.
     * @yields {void}
     * @private
     */
    *_build(instances, target) {
        const capacity = Math.max(target, instances.length) + 3;

        // the leaves in the order they are opened, and a heap of them with the largest on top
        const owner = new Uint32Array(capacity);
        const node = new Uint32Array(capacity);
        const boxes = new Float32Array(capacity * 6);
        const areas = new Float32Array(capacity);
        const heap = new Uint32Array(capacity);
        let heapSize = 0;
        let count = 0;

        const add = (slot, instance, ref) => {
            owner[slot] = instance;
            node[slot] = ref;
            areas[slot] = transformBox(instances[instance].transform.data, boxes, slot * 6, _box, 0);

            // triangles, and nodes which are not at hand, stay closed
            if (ref * SC_NODE_WORDS >= instances[instance].nodes.length) return;
            let i = heapSize++;
            while (i > 0) {
                const parent = (i - 1) >> 1;
                if (areas[heap[parent]] >= areas[slot]) break;
                heap[i] = heap[parent];
                i = parent;
            }
            heap[i] = slot;
        };

        const pop = () => {
            const top = heap[0];
            const last = heap[--heapSize];
            let i = 0;
            while (true) {
                let child = i * 2 + 1;
                if (child >= heapSize) break;
                if (child + 1 < heapSize && areas[heap[child + 1]] > areas[heap[child]]) child++;
                if (areas[heap[child]] <= areas[last]) break;
                heap[i] = heap[child];
                i = child;
            }
            heap[i] = last;
            return top;
        };

        for (let i = 0; i < instances.length; i++) {
            boxes.set(instances[i].box, i * 6);
            add(count++, i, 0);
            if (i % PIECE === PIECE - 1) yield;
        }
        let opened = 0;
        while (count < target) {
            if (heapSize === 0) break;

            // the first child takes the place of its parent
            let slot = pop();
            const instance = owner[slot];
            const parent = node[slot];
            const { nodes } = instances[instance];
            const nodesF32 = new Float32Array(nodes.buffer, nodes.byteOffset, nodes.length);
            for (let k = 0; k < 4; k++) {
                const ref = nodes[parent * SC_NODE_WORDS + 12 + k];
                if (ref === SC_EMPTY) continue;
                readWideBox(nodes, nodesF32, parent, k, boxes, slot * 6);
                add(slot, instance, ref);
                slot = count++;
            }
            // the slot past the last child is not used
            count--;
            if (++opened % PIECE === 0) yield;
        }
        yield;

        // group the leaves by their instance
        const starts = new Uint32Array(instances.length + 1);
        for (let i = 0; i < count; i++) starts[owner[i] + 1]++;
        for (let i = 0; i < instances.length; i++) starts[i + 1] += starts[i];
        const cursor = starts.slice();
        const entries = new Uint32Array(count * SC_ENTRY_WORDS);
        const grouped = new Float32Array(count * 6);
        for (let i = 0; i < count; i++) {
            const { nodeBase, triBase } = instances[owner[i]];
            const o = cursor[owner[i]]++;
            for (let k = 0; k < 6; k++) grouped[o * 6 + k] = boxes[i * 6 + k];
            entries[o * SC_ENTRY_WORDS] = owner[i];
            entries[o * SC_ENTRY_WORDS + 1] = node[i];
            entries[o * SC_ENTRY_WORDS + 2] = nodeBase;
            entries[o * SC_ENTRY_WORDS + 3] = triBase;
        }
        this.count = count;
        this.entries = entries;
        this._starts = starts;
        this._boxes = grouped;
        this._bounds = new Float32Array(count * 6);
        for (let i = 0; i < instances.length; i++) {
            this._transform(i, instances[i].transform);
            if (i % PIECE === PIECE - 1) yield;
        }
        yield;

        const builder = new BvhBuilder(this._bounds, count, 1);
        yield;
        while (!builder.step(this._deadline)) yield;

        // the leaves refer to their entry directly, which lets the hierarchy be refitted
        const { nodesU32, nodesF32, nodeCount, order } = builder;
        const parents = new Uint32Array(nodeCount);
        const leafParents = new Uint32Array(count);
        for (let word = 3; word < nodeCount * SC_NODE_WORDS; word += word & 4 ? 12 : 4) {
            const node = Math.floor(word / SC_NODE_WORDS);
            if (nodesU32[word] < SC_LEAF) {
                parents[nodesU32[word]] = node;
            } else if (order.length) {
                const leaf = order[nodesU32[word] & 0x0fffffff];
                nodesU32[word] = (SC_LEAF | leaf) >>> 0;
                leafParents[leaf] = node;
            }
        }
        yield;
        this._builder = builder;
        this._parents = parents;
        this._leafParents = leafParents;
        this._dirty = new Uint8Array(nodeCount);
        const bvh = yield* widenBvh(nodesF32, nodesU32, nodeCount, nodeCount);
        yield;

        // binary nodes whose children were both opened have none, so keep the root, which changes with all others
        const owners = new Uint32Array(nodeCount);
        for (let i = 0; i < bvh.nodeCount * 4; i++) {
            if (bvh.sources[i] !== SC_EMPTY) owners[Math.floor(bvh.sources[i] / SC_NODE_WORDS)] = i >> 2;
        }
        this._owners = owners;
        this._dirtyWide = new Uint8Array(bvh.nodeCount);
        this.updated = new Uint32Array(bvh.nodeCount);
        this.bvh = bvh;
    }

    /**
     * Transforms the boxes of the leaves of an instance.
     *
     * @param {number} instance - The index of the instance.
     * @param {Mat4} transform - Its transform to world space.
     * @private
     */
    _transform(instance, transform) {
        for (let i = this._starts[instance]; i < this._starts[instance + 1]; i++) {
            transformBox(transform.data, this._boxes, i * 6, this._bounds, i * 6);
        }
    }

    /**
     * Updates the boxes of an instance. The hierarchy, which is to be complete, follows with the next refit.
     *
     * @param {number} instance - The index of the instance.
     * @param {Mat4} transform - Its transform to world space.
     */
    move(instance, transform) {
        this._transform(instance, transform);
        const { _dirty: dirty, _dirtyWide: dirtyWide, _parents: parents, _owners: owners } = this;
        const end = this.getFirstLeaf(instance + 1);
        for (let i = this.getFirstLeaf(instance); i < end; i++) {
            for (let node = this._leafParents[i]; dirty[node] === 0; node = parents[node]) {
                dirty[node] = 1;
                dirtyWide[owners[node]] = 1;
            }
        }
    }

    /**
     * @param {number} instance - The index of an instance, or their number.
     * @returns {number} The first of its leaves, which are followed by those of the next instance.
     */
    getFirstLeaf(instance) {
        return this._starts[instance];
    }

    /**
     * Updates the hierarchy after instances moved, keeping its topology.
     */
    refit() {
        const { nodesF32, nodesU32, nodeCount } = this._builder;
        refitBvh(nodesF32, nodesU32, nodeCount, this._bounds, this._dirty);
        this.updatedCount = refitWideBvh(this.bvh, nodesF32, this._dirtyWide, this.updated);
        this._dirty.fill(0);
        this._dirtyWide.fill(0);
        this.refits++;
    }
}

export { SurfaceCacheTopLevel };
