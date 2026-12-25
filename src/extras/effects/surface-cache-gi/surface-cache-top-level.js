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
 * The hierarchy over the instances of the scene.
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

    /** @type {WideBvh|null} */
    bvh = null;

    /**
     * @param {TopLevelInstance[]} instances - The instances.
     * @param {number} target - The number of leaves to open the instances to.
     */
    constructor(instances, target) {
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
        }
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
        }

        // group the leaves by their instance
        this._starts = new Uint32Array(instances.length + 1);
        for (let i = 0; i < count; i++) this._starts[owner[i] + 1]++;
        for (let i = 0; i < instances.length; i++) this._starts[i + 1] += this._starts[i];
        const cursor = this._starts.slice();
        this.count = count;
        this._boxes = new Float32Array(count * 6);
        this._bounds = new Float32Array(count * 6);
        this.entries = new Uint32Array(count * SC_ENTRY_WORDS);
        for (let i = 0; i < count; i++) {
            const instance = instances[owner[i]];
            const o = cursor[owner[i]]++;
            this._boxes.set(boxes.subarray(i * 6, i * 6 + 6), o * 6);
            this.entries.set([owner[i], node[i], instance.nodeBase, instance.triBase], o * SC_ENTRY_WORDS);
        }
        for (let i = 0; i < instances.length; i++) this.move(i, instances[i].transform);

        this._builder = new BvhBuilder(this._bounds, count, 1);
    }

    /**
     * Updates the boxes of an instance. The hierarchy follows with the next refit.
     *
     * @param {number} instance - The index of the instance.
     * @param {Mat4} transform - Its transform to world space.
     */
    move(instance, transform) {
        for (let i = this._starts[instance]; i < this._starts[instance + 1]; i++) {
            transformBox(transform.data, this._boxes, i * 6, this._bounds, i * 6);
        }
    }

    /**
     * Builds until the hierarchy is complete, or the deadline passes.
     *
     * @param {number} [deadline] - The time to stop at, as given by performance.now.
     * @returns {boolean} True when the hierarchy is complete.
     */
    step(deadline) {
        const builder = this._builder;
        if (!builder.step(deadline)) return false;

        // the leaves refer to their entry directly, which lets the hierarchy be refitted
        const { nodesU32, nodesF32, nodeCount, order } = builder;
        for (let word = 3; word < nodeCount * SC_NODE_WORDS; word += word & 4 ? 12 : 4) {
            if (nodesU32[word] >= SC_LEAF && order.length) {
                nodesU32[word] = (SC_LEAF | order[nodesU32[word] & 0x0fffffff]) >>> 0;
            }
        }

        // instances may have moved in the meantime
        refitBvh(nodesF32, nodesU32, nodeCount, this._bounds);
        this.bvh = widenBvh(nodesF32, nodesU32, nodeCount, nodeCount);
        return true;
    }

    /**
     * Updates the hierarchy after instances moved, keeping its topology.
     */
    refit() {
        const { nodesF32, nodesU32, nodeCount } = this._builder;
        refitBvh(nodesF32, nodesU32, nodeCount, this._bounds);
        refitWideBvh(this.bvh, nodesF32);
        this.refits++;
    }
}

export { SurfaceCacheTopLevel };
