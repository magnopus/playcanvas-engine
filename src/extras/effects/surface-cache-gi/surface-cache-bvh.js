import { SC_EMPTY, SC_LEAF, SC_NODE_WORDS } from './constants.js';

const BINS = 12;

// The depth of the tree, whatever the distribution of the primitives, unless there are more than fit. It bounds
// the traversal stack: nodes are split at their middle primitive when that takes all the levels left.
const MAX_DEPTH = 31;

// the least extent of an axis worth to split along, relative to the longest
const MIN_AXIS = 0.1;

// The primitives of a node to look at in one go. What goes over more of them yields in between, for other work to
// be done.
const PIECE = 16384;

// the same where each takes longer: the triangles to split, and the nodes to widen
const SMALL_PIECE = 1024;

const rightArea = new Float32Array(BINS);
const rightCount = new Uint32Array(BINS);
const _bounds = new Float32Array(6);
const _split = new Float32Array(12);

const resetBounds = (b, o) => {
    b[o] = b[o + 1] = b[o + 2] = Infinity;
    b[o + 3] = b[o + 4] = b[o + 5] = -Infinity;
};

const growBounds = (b, o, src, s) => {
    if (src[s] < b[o]) b[o] = src[s];
    if (src[s + 1] < b[o + 1]) b[o + 1] = src[s + 1];
    if (src[s + 2] < b[o + 2]) b[o + 2] = src[s + 2];
    if (src[s + 3] > b[o + 3]) b[o + 3] = src[s + 3];
    if (src[s + 4] > b[o + 4]) b[o + 4] = src[s + 4];
    if (src[s + 5] > b[o + 5]) b[o + 5] = src[s + 5];
};

const growPoint = (b, o, x, y, z) => {
    if (x < b[o]) b[o] = x;
    if (y < b[o + 1]) b[o + 1] = y;
    if (z < b[o + 2]) b[o + 2] = z;
    if (x > b[o + 3]) b[o + 3] = x;
    if (y > b[o + 4]) b[o + 4] = y;
    if (z > b[o + 5]) b[o + 5] = z;
};

const halfArea = (b, o) => {
    const x = b[o + 3] - b[o];
    const y = b[o + 4] - b[o + 1];
    const z = b[o + 5] - b[o + 2];
    return x < 0 ? 0 : x * y + y * z + z * x;
};

/**
 * Builds a binary bounding volume hierarchy over the boxes of primitives, splitting by the surface
 * area heuristic evaluated over bins. The build is resumable, so that large ones can be spread over
 * a number of frames, see {@link BvhBuilder#step}.
 *
 * Each node holds the boxes of its two children, so visiting it reads all its traversal needs at
 * once: vec4(min, reference) and vec4(max, -) of the first child, with the reference of the second
 * child in the second vector, then vec4(min, -) and vec4(max, -) of the second child. The first node
 * is the root. A child without primitives has an inverted box, which no ray hits. The children
 * always follow their parent.
 *
 * The shaders traverse the wide form of the hierarchy, see {@link widenBvh}.
 *
 * @ignore
 */
class BvhBuilder {
    /**
     * The indices of the primitives in the order the leaves refer to them.
     *
     * @type {Uint32Array}
     */
    order;

    /** @type {Float32Array} */
    nodesF32;

    /** @type {Uint32Array} */
    nodesU32;

    /** The number of nodes. */
    nodeCount = 1;

    /**
     * The nodes to split: the node and the child slot receiving the reference, the range of
     * primitives and the depth.
     *
     * @type {number[]}
     * @private
     */
    _stack = [];

    /** The primitives in each bin. @type {Uint32Array} @private */
    _binCount = new Uint32Array(BINS);

    /** The boxes of those. @type {Float32Array} @private */
    _binBounds = new Float32Array(BINS * 6);

    /** The best split of a node so far: its cost, the first bin of the second part, and the axis. @private */
    _best = Infinity;

    /** @private */
    _bestBin = -1;

    /** @private */
    _bestAxis = 0;

    /** The box of the centers of the primitives of a node. @type {Float32Array} @private */
    _centerBounds = new Float32Array(6);

    /** The box of the primitives of a child. @type {Float32Array} @private */
    _childBounds = new Float32Array(6);

    /** What is left to do. @type {Generator<void>} @private */
    _work;

    /**
     * @param {Float32Array} bounds - The boxes of the primitives, the minimum and the maximum of
     * each.
     * @param {number} count - The number of primitives.
     * @param {number} maxLeaf - The most primitives in a leaf, up to 8.
     */
    constructor(bounds, count, maxLeaf) {
        this._bounds = bounds;
        this._maxLeaf = maxLeaf;

        const buffer = new ArrayBuffer(Math.max(count - 1, 1) * SC_NODE_WORDS * 4);
        this.nodesF32 = new Float32Array(buffer);
        this.nodesU32 = new Uint32Array(buffer);

        this.order = new Uint32Array(count);
        this._centers = new Float32Array(count * 3);
        this._work = this._build(count);
    }

    /**
     * Builds until the hierarchy is complete, or the deadline passes.
     *
     * @param {number} [deadline] - The time to stop at, as given by performance.now.
     * @returns {boolean} True when the hierarchy is complete.
     */
    step(deadline = Infinity) {
        while (!this._work.next().done) {
            if (deadline !== Infinity && performance.now() >= deadline) return false;
        }
        return true;
    }

    /**
     * Does all of the work, in pieces of a fraction of a millisecond.
     *
     * @param {number} total - The number of primitives.
     * @yields {void}
     * @private
     */
    *_build(total) {
        const { nodesU32, order, _bounds: bounds, _centers: centers, _maxLeaf: maxLeaf, _stack: stack } = this;
        const { _childBounds: box, _centerBounds: centerBox, _binCount: binCount, _binBounds: binBounds } = this;
        for (let from = 0; from < total; from += PIECE) {
            for (let i = from, end = Math.min(from + PIECE, total); i < end; i++) {
                order[i] = i;
                centers[i * 3] = (bounds[i * 6] + bounds[i * 6 + 3]) * 0.5;
                centers[i * 3 + 1] = (bounds[i * 6 + 1] + bounds[i * 6 + 4]) * 0.5;
                centers[i * 3 + 2] = (bounds[i * 6 + 2] + bounds[i * 6 + 5]) * 0.5;
            }
            if (total - from > PIECE) yield;
        }

        this._emptyChild(0, 0);
        this._emptyChild(0, 1);
        // the root is split like all others, without being the child of another node
        if (total > maxLeaf) {
            stack.push(-1, 0, 0, total, 0);
        } else if (total > 0) {
            stack.push(0, 0, 0, total, 1);
        }

        let work = 0;
        while (stack.length) {
            const depth = stack.pop();
            const end = stack.pop();
            const start = stack.pop();
            const slot = stack.pop();
            const node = stack.pop();
            const count = end - start;

            let child = 0;
            if (node >= 0) {
                resetBounds(box, 0);
                for (let from = start; from < end; from += PIECE) {
                    this._growChild(from, Math.min(from + PIECE, end));
                    if (end - from > PIECE) yield;
                }
                this._writeBounds(node, slot, box);
                const refWord = node * SC_NODE_WORDS + (slot ? 7 : 3);
                if (count <= maxLeaf) {
                    nodesU32[refWord] = (SC_LEAF | ((count - 1) << 28) | start) >>> 0;
                } else {
                    child = this.nodeCount++;
                    nodesU32[refWord] = child;
                }
            }

            if (count > maxLeaf) {
                let mid = (start + end) >> 1;
                let extent = 0;
                if (depth + 32 - Math.clz32(count - 1) < MAX_DEPTH) {
                    resetBounds(centerBox, 0);
                    for (let from = start; from < end; from += PIECE) {
                        this._growCenters(from, Math.min(from + PIECE, end));
                        if (end - from > PIECE) yield;
                    }
                    extent = Math.max(centerBox[3] - centerBox[0], centerBox[4] - centerBox[1], centerBox[5] - centerBox[2]);
                }
                if (extent > 0 && Number.isFinite(BINS / extent)) {
                    this._best = Infinity;
                    this._bestBin = -1;
                    for (let axis = 0; axis < 3; axis++) {
                        const origin = centerBox[axis];
                        const size = centerBox[3 + axis] - origin;

                        // splits along a much shorter axis are rarely better
                        if (size < extent * MIN_AXIS) continue;
                        for (let b = 0; b < BINS; b++) {
                            binCount[b] = 0;
                            resetBounds(binBounds, b * 6);
                        }
                        for (let from = start; from < end; from += PIECE) {
                            this._fillBins(from, Math.min(from + PIECE, end), axis, origin, BINS / size);
                            if (end - from > PIECE) yield;
                        }
                        this._sweepBins(axis);
                    }
                    if (this._bestBin >= 0) {
                        const origin = centerBox[this._bestAxis];
                        const scale = BINS / (centerBox[3 + this._bestAxis] - origin);
                        mid = start;
                        for (let left = count; left > 0; left -= PIECE) {
                            mid = this._partition(mid, mid + left - 1, origin, scale);
                            if (left > PIECE) yield;
                        }
                    }
                }
                stack.push(child, 1, mid, end, depth + 1, child, 0, start, mid, depth + 1);
            }

            work += count;
            if (work > 4096) {
                work = 0;
                yield;
            }
        }
    }

    /**
     * @param {number} node - The node.
     * @param {number} slot - The child, 0 or 1.
     * @private
     */
    _emptyChild(node, slot) {
        const o = node * SC_NODE_WORDS + slot * 8;
        this.nodesF32.fill(1e30, o, o + 3);
        this.nodesF32.fill(-1e30, o + 4, o + 7);
        this.nodesU32[node * SC_NODE_WORDS + (slot ? 7 : 3)] = SC_LEAF;
    }

    /**
     * @param {number} node - The node.
     * @param {number} slot - The child, 0 or 1.
     * @param {Float32Array} b - The box of the child.
     * @private
     */
    _writeBounds(node, slot, b) {
        const o = node * SC_NODE_WORDS + slot * 8;
        const out = this.nodesF32;
        out[o] = b[0];
        out[o + 1] = b[1];
        out[o + 2] = b[2];
        out[o + 4] = b[3];
        out[o + 5] = b[4];
        out[o + 6] = b[5];
    }

    /**
     * Grows the box of a child by those of a range of primitives.
     *
     * @param {number} start - The first primitive.
     * @param {number} end - The end of the primitives.
     * @private
     */
    _growChild(start, end) {
        const { order, _bounds: bounds, _childBounds: box } = this;
        for (let i = start; i < end; i++) {
            growBounds(box, 0, bounds, order[i] * 6);
        }
    }

    /**
     * Grows the box of the centers by those of a range of primitives.
     *
     * @param {number} start - The first primitive.
     * @param {number} end - The end of the primitives.
     * @private
     */
    _growCenters(start, end) {
        const { order, _centers: centers, _centerBounds: box } = this;
        let x0 = box[0], y0 = box[1], z0 = box[2], x1 = box[3], y1 = box[4], z1 = box[5];
        for (let i = start; i < end; i++) {
            const c = order[i] * 3;
            const x = centers[c], y = centers[c + 1], z = centers[c + 2];
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
            if (z < z0) z0 = z;
            if (z > z1) z1 = z;
        }
        box[0] = x0;
        box[1] = y0;
        box[2] = z0;
        box[3] = x1;
        box[4] = y1;
        box[5] = z1;
    }

    /**
     * Counts a range of primitives in the bins along an axis their centers are in, and grows the boxes of those.
     *
     * @param {number} start - The first primitive.
     * @param {number} end - The end of the primitives.
     * @param {number} axis - The axis.
     * @param {number} origin - The start of the first bin.
     * @param {number} scale - The number of bins for each unit of length.
     * @private
     */
    _fillBins(start, end, axis, origin, scale) {
        const { order, _centers: centers, _bounds: bounds, _binCount: binCount, _binBounds: binBounds } = this;
        for (let i = start; i < end; i++) {
            const p = order[i];
            const b = Math.min(((centers[p * 3 + axis] - origin) * scale) | 0, BINS - 1);
            binCount[b]++;
            growBounds(binBounds, b * 6, bounds, p * 6);
        }
    }

    /**
     * Finds the cheapest split between the bins along an axis, if there is one better than the best so far.
     *
     * @param {number} axis - The axis.
     * @private
     */
    _sweepBins(axis) {
        const { _binCount: binCount, _binBounds: binBounds } = this;

        // from the right, then from the left, evaluating the cost of each split
        const box = _bounds;
        resetBounds(box, 0);
        let count = 0;
        for (let b = BINS - 1; b > 0; b--) {
            count += binCount[b];
            growBounds(box, 0, binBounds, b * 6);
            rightCount[b] = count;
            rightArea[b] = halfArea(box, 0);
        }
        resetBounds(box, 0);
        count = 0;
        for (let b = 1; b < BINS; b++) {
            count += binCount[b - 1];
            growBounds(box, 0, binBounds, (b - 1) * 6);
            if (count === 0 || rightCount[b] === 0) continue;
            const cost = count * halfArea(box, 0) + rightCount[b] * rightArea[b];
            if (cost < this._best) {
                this._best = cost;
                this._bestBin = b;
                this._bestAxis = axis;
            }
        }
    }

    /**
     * Moves the primitives in the bins from the best one on behind the others, for a number of them.
     *
     * @param {number} lo - The first primitive which was not looked at yet.
     * @param {number} hi - The last one.
     * @param {number} origin - The start of the first bin.
     * @param {number} scale - The number of bins for each unit of length.
     * @returns {number} The first primitive which was not looked at yet, of which there are PIECE less now.
     * @private
     */
    _partition(lo, hi, origin, scale) {
        const { order, _centers: centers, _bestAxis: axis, _bestBin: bestBin } = this;
        const stop = hi - lo - PIECE;
        while (lo <= hi && hi - lo > stop) {
            const p = order[lo];
            const b = Math.min(((centers[p * 3 + axis] - origin) * scale) | 0, BINS - 1);
            if (b < bestBin) {
                lo++;
            } else {
                order[lo] = order[hi];
                order[hi] = p;
                hi--;
            }
        }
        return lo;
    }
}

/**
 * The boxes of triangles, where those of long triangles which their box fits badly are split in several.
 * Boxes full of empty space overlap others, so rays test triangles they pass at a distance. After Karras and
 * Aila, Fast Parallel Construction of High-Quality Bounding Volume Hierarchies (2013).
 *
 * @param {ArrayLike<number>} positions - The positions of the vertices.
 * @param {(i: number) => number} index - Gives the vertex of each corner.
 * @param {number} count - The number of triangles.
 * @param {number} extra - The most boxes to add, relative to the number of triangles.
 * @yields {void} After each part of the work, which takes a fraction of a millisecond.
 * @returns {Generator<void, { bounds: Float32Array, sources: Uint32Array, count: number }>} The boxes, the
 * triangle each belongs to, and their number.
 * @ignore
 */
const splitTriangles = function *(positions, index, count, extra) {
    const boxes = new Float32Array(count * 6);
    const total = new Float32Array(6);
    resetBounds(total, 0);
    for (let t = 0; t < count; t++) {
        const a = index(t * 3) * 3;
        const b = index(t * 3 + 1) * 3;
        const c = index(t * 3 + 2) * 3;
        for (let i = 0; i < 3; i++) {
            boxes[t * 6 + i] = Math.min(positions[a + i], positions[b + i], positions[c + i]);
            boxes[t * 6 + 3 + i] = Math.max(positions[a + i], positions[b + i], positions[c + i]);
        }
        growBounds(total, 0, boxes, t * 6);
        if (t % SMALL_PIECE === SMALL_PIECE - 1) yield;
    }
    const size = Math.max(total[3] - total[0], total[4] - total[1], total[5] - total[2]);

    // Finds the coarsest plane of a grid of powers of two through a box, along its longest axis. As triangles
    // next to each other split at the same planes, their parts end up in the same nodes. Returns the axis
    let plane = 0;
    const findPlane = (box, o) => {
        const x = box[o + 3] - box[o], y = box[o + 4] - box[o + 1], z = box[o + 5] - box[o + 2];
        const axis = x >= y && x >= z ? 0 : (y >= z ? 1 : 2);
        const lo = (box[o + axis] - total[axis]) / size;
        const hi = (box[o + 3 + axis] - total[axis]) / size;

        // planes at the very ends would not make the box any smaller
        const margin = (hi - lo) * 0.02;
        for (let level = 0; level < 20; level++) {
            const cells = 2 ** (level + 1);
            const cell = Math.floor((lo + margin) * cells) + 1;
            if (cell < (hi - margin) * cells) {
                plane = total[axis] + cell / cells * size;
                return axis;
            }
        }
        return -1;
    };

    // those with the most empty space matter the most
    const priorities = new Float32Array(count);
    let most = 0;
    let sum = 0;
    for (let t = 0; t < count; t++) {
        const a = index(t * 3) * 3;
        const b = index(t * 3 + 1) * 3;
        const c = index(t * 3 + 2) * 3;
        const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
        const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
        const ideal = Math.abs(uy * vz - uz * vy) + Math.abs(uz * vx - ux * vz) + Math.abs(ux * vy - uy * vx);
        const waste = halfArea(boxes, t * 6) - ideal;
        if (waste > 0 && findPlane(boxes, t * 6) >= 0) {
            priorities[t] = Math.sqrt(waste);
            most = Math.max(most, priorities[t]);
            sum += priorities[t];
        }
        if (t % SMALL_PIECE === SMALL_PIECE - 1) yield;
    }

    // the scale which turns the priorities to as many splits as allowed
    const limit = Math.floor(count * extra);
    let scale = 0;
    if (sum > 0 && limit > 0) {
        let lo = limit / sum;
        let hi = lo * 8;
        for (let i = 0; i < 8; i++) {
            const mid = (lo + hi) / 2;
            let splits = 0;
            for (let t = 0; t < count; t++) splits += Math.floor(priorities[t] * mid);
            if (splits > limit) hi = mid;
            else lo = mid;
            if (count > PIECE) yield;
        }
        scale = lo;
    }

    const bounds = new Float32Array((count + limit) * 6);
    const sources = new Uint32Array(count + limit);
    let used = 0;
    const box = new Float32Array(64 * 6);
    const budgets = new Uint32Array(64);
    for (let t = 0; t < count; t++) {
        for (let i = 0; i < 6; i++) box[i] = boxes[t * 6 + i];
        budgets[0] = Math.min(Math.floor(priorities[t] * scale), limit + count - used - (count - t));
        let top = 1;
        while (top > 0) {
            top--;
            const o = top * 6;
            const budget = budgets[top];
            const axis = budget > 0 && top < 62 ? findPlane(box, o) : -1;
            if (axis < 0) {
                bounds.set(box.subarray(o, o + 6), used * 6);
                sources[used++] = t;
                continue;
            }

            // the boxes of the parts of the triangle on each side of the plane
            const left = _split;
            resetBounds(left, 0);
            resetBounds(left, 6);
            for (let e = 0; e < 3; e++) {
                const p = index(t * 3 + e) * 3;
                const q = index(t * 3 + (e + 1) % 3) * 3;
                const pd = positions[p + axis] - plane;
                const qd = positions[q + axis] - plane;
                if (pd <= 0) growPoint(left, 0, positions[p], positions[p + 1], positions[p + 2]);
                if (pd >= 0) growPoint(left, 6, positions[p], positions[p + 1], positions[p + 2]);
                if (pd * qd < 0) {
                    const f = pd / (pd - qd);
                    const x = positions[p] + (positions[q] - positions[p]) * f;
                    const y = positions[p + 1] + (positions[q + 1] - positions[p + 1]) * f;
                    const z = positions[p + 2] + (positions[q + 2] - positions[p + 2]) * f;
                    growPoint(left, 0, x, y, z);
                    growPoint(left, 6, x, y, z);
                }
            }
            left[3 + axis] = plane;
            left[6 + axis] = plane;
            for (let i = 0; i < 3; i++) {
                // the interpolation rounds, so leave a margin
                const margin = (box[o + 3 + i] - box[o + i]) * 1e-5;
                left[i] = Math.max(left[i] - margin, box[o + i]);
                left[3 + i] = Math.min(left[3 + i] + margin, box[o + 3 + i]);
                left[6 + i] = Math.max(left[6 + i] - margin, box[o + i]);
                left[9 + i] = Math.min(left[9 + i] + margin, box[o + 3 + i]);
            }

            // the longer part gets more of the splits left
            const a = Math.max(left[3] - left[0], left[4] - left[1], left[5] - left[2]);
            const b = Math.max(left[9] - left[6], left[10] - left[7], left[11] - left[8]);
            const share = Math.min(Math.round((budget - 1) * a / (a + b)), budget - 1);
            box.set(left, o);
            budgets[top] = share;
            budgets[top + 1] = budget - 1 - share;
            top += 2;
        }
        if (t % SMALL_PIECE === SMALL_PIECE - 1) yield;
    }
    return { bounds, sources, count: used };
};

/**
 * Updates the boxes of the nodes of a hierarchy after its primitives moved, keeping its topology.
 * The leaves must hold a single primitive each, and refer to it directly.
 *
 * @param {Float32Array} nodesF32 - The nodes.
 * @param {Uint32Array} nodesU32 - The same nodes, as integers.
 * @param {number} nodeCount - The number of nodes.
 * @param {Float32Array} bounds - The boxes of the primitives.
 * @param {Uint8Array} dirty - Whether each node is to be updated, as is each whose children are.
 * @ignore
 */
const refitBvh = (nodesF32, nodesU32, nodeCount, bounds, dirty) => {
    const b = _bounds;

    // the children follow their parent, so are updated before it
    for (let node = nodeCount - 1; node >= 0; node--) {
        if (dirty[node] === 0) continue;
        const base = node * SC_NODE_WORDS;
        for (let slot = 0; slot < 2; slot++) {
            const o = base + slot * 8;

            // a child without primitives
            if (nodesF32[o] > nodesF32[o + 4]) continue;

            const ref = nodesU32[base + (slot ? 7 : 3)];
            resetBounds(b, 0);
            if (ref >= SC_LEAF) {
                growBounds(b, 0, bounds, (ref & 0x0fffffff) * 6);
            } else {
                const c = ref * SC_NODE_WORDS;
                for (let i = 0; i < 3; i++) {
                    b[i] = Math.min(nodesF32[c + i], nodesF32[c + 8 + i]);
                    b[i + 3] = Math.max(nodesF32[c + 4 + i], nodesF32[c + 12 + i]);
                }
            }
            for (let i = 0; i < 3; i++) {
                nodesF32[o + i] = b[i];
                nodesF32[o + 4 + i] = b[i + 3];
            }
        }
    }
};

/**
 * A bounding volume hierarchy of nodes with four children, which takes half the steps to traverse of one
 * with two. A node has the size of a binary one, as the boxes are quantized to 8 bits, rounded outward:
 *
 * - words 0-2: the origin of the boxes
 * - word 3: the exponents of the steps of the boxes along each axis, a byte each
 * - words 4-6: the minimum of the four boxes along each axis, a byte each
 * - words 7-9: the maximum
 * - words 12-15: the references of the children, {@link SC_EMPTY} when missing
 *
 * @typedef {object} WideBvh
 * @property {Uint32Array} nodesU32 - The nodes.
 * @property {Float32Array} nodesF32 - The same nodes, as floats.
 * @property {number} nodeCount - The number of nodes.
 * @property {Uint32Array} sources - The offset of the box of each child in the binary nodes.
 * @ignore
 */

/**
 * Writes the boxes of a wide node.
 *
 * @param {WideBvh} bvh - The hierarchy.
 * @param {number} node - The node.
 * @param {Float32Array} boxes - The binary nodes.
 */
const quantizeNode = ({ nodesU32, nodesF32, sources }, node, boxes) => {
    const o = node * SC_NODE_WORDS;
    const s = node * 4;
    let exponents = 0;
    for (let axis = 0; axis < 3; axis++) {
        let lower = Infinity;
        let upper = -Infinity;
        for (let k = 0; k < 4; k++) {
            const source = sources[s + k];
            if (source === SC_EMPTY) continue;
            lower = Math.min(lower, boxes[source + axis]);
            upper = Math.max(upper, boxes[source + 4 + axis]);
        }

        let minimums = 0;
        let maximums = 0;
        let exponent = 0;
        if (lower <= upper) {
            // one step less than the range of a byte, for the rounding
            exponent = Math.max(Math.ceil(Math.log2(Math.max(upper - lower, 1e-30) / 254)), -100);
            const scale = 2 ** -exponent;
            for (let k = 0; k < 4; k++) {
                const source = sources[s + k];
                if (source === SC_EMPTY) continue;
                minimums |= Math.max(Math.floor((boxes[source + axis] - lower) * scale), 0) << (k * 8);
                maximums |= Math.min(Math.ceil((boxes[source + 4 + axis] - lower) * scale), 255) << (k * 8);
            }
        } else {
            lower = 0;
        }
        nodesF32[o + axis] = lower;
        nodesU32[o + 4 + axis] = minimums;
        nodesU32[o + 7 + axis] = maximums;
        exponents |= (exponent + 127) << (axis * 8);
    }
    nodesU32[o + 3] = exponents;
};

/**
 * Converts a binary hierarchy to a wide one. Its first nodes are those nearest to the root, and the
 * children follow their parent.
 *
 * @param {Float32Array} nodesF32 - The binary nodes.
 * @param {Uint32Array} nodesU32 - The same nodes, as integers.
 * @param {number} nodeCount - The number of nodes.
 * @param {number} breadth - The number of nodes to order by their distance from the root. The others are
 * in depth first order, which keeps the ones a ray visits closer together.
 * @yields {void} After each part of the work, which takes a fraction of a millisecond.
 * @returns {Generator<void, WideBvh>} The wide hierarchy.
 * @ignore
 */
const widenBvh = function *(nodesF32, nodesU32, nodeCount, breadth) {
    const words = new Uint32Array(nodeCount * SC_NODE_WORDS);
    const bvh = {
        nodesU32: words,
        nodesF32: new Float32Array(words.buffer),
        nodeCount: 1,
        sources: new Uint32Array(nodeCount * 4)
    };
    const { sources } = bvh;
    const reference = box => nodesU32[box & 8 ? box - 1 : box + 3];

    // the binary node each wide node starts from
    const roots = new Uint32Array(nodeCount);
    const stack = [];
    let next = 0;
    let done = 0;
    const children = [0, 0, 0, 0];
    while (true) {
        let node;
        if (stack.length) {
            node = stack.pop();
        } else if (next < bvh.nodeCount && next < breadth) {
            node = next++;
        } else {
            break;
        }

        // open the child with the largest box until there are four
        let count = 0;
        const open = (binary) => {
            for (let box = binary * SC_NODE_WORDS, end = box + 16; box < end; box += 8) {
                if (nodesF32[box] <= nodesF32[box + 4]) {
                    children[count++] = box;
                }
            }
        };
        open(roots[node]);
        while (count > 0 && count < 4) {
            let largest = -1;
            let largestArea = -1;
            for (let k = 0; k < count; k++) {
                if (reference(children[k]) >= SC_LEAF) continue;
                const box = children[k];
                const x = nodesF32[box + 4] - nodesF32[box];
                const y = nodesF32[box + 5] - nodesF32[box + 1];
                const z = nodesF32[box + 6] - nodesF32[box + 2];
                const area = x * y + y * z + z * x;
                if (area > largestArea) {
                    largestArea = area;
                    largest = k;
                }
            }
            if (largest < 0) break;
            const binary = reference(children[largest]);
            children[largest] = children[--count];
            open(binary);
        }

        for (let k = 0; k < 4; k++) {
            const box = k < count ? children[k] : SC_EMPTY;
            sources[node * 4 + k] = box;
            let ref = box === SC_EMPTY ? SC_EMPTY : reference(box);
            if (ref < SC_LEAF) {
                const child = bvh.nodeCount++;
                roots[child] = ref;
                ref = child;
                if (child >= breadth) stack.push(child);
            }
            words[node * SC_NODE_WORDS + 12 + k] = ref;
        }
        quantizeNode(bvh, node, nodesF32);
        if (++done % SMALL_PIECE === 0) yield;
    }
    return bvh;
};

/**
 * Updates the boxes of a wide hierarchy to those of the binary one it was converted from.
 *
 * @param {WideBvh} bvh - The wide hierarchy.
 * @param {Float32Array} nodesF32 - The binary nodes.
 * @param {Uint8Array} dirty - Whether each wide node is to be updated.
 * @param {Uint32Array} updated - Receives those which were, in order.
 * @returns {number} The number of those.
 * @ignore
 */
const refitWideBvh = (bvh, nodesF32, dirty, updated) => {
    let count = 0;
    for (let node = 0; node < bvh.nodeCount; node++) {
        if (dirty[node] === 0) continue;
        quantizeNode(bvh, node, nodesF32);
        updated[count++] = node;
    }
    return count;
};

/**
 * Reads the box of a child of a wide node.
 *
 * @param {Uint32Array} nodesU32 - The nodes.
 * @param {Float32Array} nodesF32 - The same nodes, as floats.
 * @param {number} node - The node.
 * @param {number} child - The child, 0-3.
 * @param {Float32Array} out - Receives the minimum and the maximum.
 * @param {number} offset - The offset to write them at.
 * @ignore
 */
const readWideBox = (nodesU32, nodesF32, node, child, out, offset) => {
    const o = node * SC_NODE_WORDS;
    for (let axis = 0; axis < 3; axis++) {
        const scale = 2 ** (((nodesU32[o + 3] >>> (axis * 8)) & 255) - 127);
        out[offset + axis] = nodesF32[o + axis] + ((nodesU32[o + 4 + axis] >>> (child * 8)) & 255) * scale;
        out[offset + 3 + axis] = nodesF32[o + axis] + ((nodesU32[o + 7 + axis] >>> (child * 8)) & 255) * scale;
    }
};

export { BvhBuilder, readWideBox, refitBvh, refitWideBvh, splitTriangles, widenBvh };
