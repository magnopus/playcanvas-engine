import { FloatPacking } from '../../../core/math/float-packing.js';
import { SC_EMISSIVE_WORDS, SC_LEAF, SC_LIGHT_NODE_WORDS, SC_NODE_WORDS } from './constants.js';
import { BvhBuilder } from './surface-cache-bvh.js';

/**
 * @import { MeshTriangles } from './surface-cache-world.js'
 */

/**
 * The shape of a hierarchy, without its contents.
 *
 * @typedef {object} LightTopology
 * @property {Uint32Array} order - The indices of the primitives, in the order of the leaves.
 * @property {Uint32Array} children - The two children of each node: the index of another node, which
 * is larger, or {@link SC_LEAF} with the position of a primitive in the order, or NO_CHILD.
 * @ignore
 */

/**
 * An instance which emits light.
 *
 * @typedef {object} Emitter
 * @property {MeshTriangles} triangles - The triangles of its mesh.
 * @property {LightTopology} topology - The hierarchy over them.
 * @property {Float32Array} transform - Its transform to world space.
 * @property {number} material - The index of its material.
 * @property {number} luminance - The luminance of the light it emits.
 * @property {boolean} twoSided - Whether it emits it to both sides.
 * @property {Float32Array|null} openness - The part of the light of each triangle, in the order of the
 * hierarchy, which leaves its surroundings. Null while not known.
 * @ignore
 */

const NO_CHILD = 0xffffffff;

// The summary of the light of a primitive or a node: its box, power, the axis and the angle of the cone
// around the normals, the area, the number of lamps, and the power which leaves the surroundings
const POWER = 6;
const AXIS = 7;
const ANGLE = 10;
const AREA = 11;
const LAMPS = 12;
const OPEN = 13;
const STRIDE = 14;

const packHalf2 = (x, y) => (FloatPacking.float2Half(x) | (FloatPacking.float2Half(y) << 16)) >>> 0;

/**
 * Packs the texture coordinates of the three vertices of a triangle, to a word each. The maps repeat,
 * so whole tiles are dropped for the precision of the halves.
 *
 * @param {number[]} uv - The texture coordinates.
 * @param {Uint32Array} u32 - Receives the words.
 * @param {number} a - The offset of the word of the first vertex.
 * @param {number} b - The offset of the word of the second vertex.
 * @param {number} c - The offset of the word of the third vertex.
 * @ignore
 */
const packUvs = (uv, u32, a, b, c) => {
    const du = Math.floor(Math.min(uv[0], uv[2], uv[4]));
    const dv = Math.floor(Math.min(uv[1], uv[3], uv[5]));
    u32[a] = packHalf2(uv[0] - du, uv[1] - dv);
    u32[b] = packHalf2(uv[2] - du, uv[3] - dv);
    u32[c] = packHalf2(uv[4] - du, uv[5] - dv);
};

// Packs the cone around the normals: 11 bits for each coordinate of the octahedral map of its axis, and 10
// for the cosine of its angle, rounded toward a wider cone.
const packCone = (x, y, z, angle) => {
    const s = 1 / Math.max(Math.abs(x) + Math.abs(y) + Math.abs(z), 1e-20);
    let u = x * s;
    let v = y * s;
    if (z < 0) {
        const t = u;
        u = (1 - Math.abs(v)) * (t >= 0 ? 1 : -1);
        v = (1 - Math.abs(t)) * (v >= 0 ? 1 : -1);
    }
    const cosine = Math.cos(Math.min(angle + 3e-3, Math.PI));
    const unorm = value => Math.round((value * 0.5 + 0.5) * 2047);
    return (unorm(u) | (unorm(v) << 11) | (Math.floor((cosine * 0.5 + 0.5) * 1023) << 22)) >>> 0;
};

const createTopology = (bounds, count) => {
    const builder = new BvhBuilder(bounds, count, 1);
    builder.step();
    const children = new Uint32Array(builder.nodeCount * 2);
    for (let i = 0; i < builder.nodeCount; i++) {
        children[i * 2] = builder.nodesU32[i * SC_NODE_WORDS + 3];
        children[i * 2 + 1] = builder.nodesU32[i * SC_NODE_WORDS + 7];
    }
    // a lone primitive has no sibling
    if (count === 1) children[1] = NO_CHILD;
    return { order: builder.order, children };
};

/**
 * Creates the hierarchy over the triangles of an emissive mesh.
 *
 * @param {MeshTriangles} triangles - The triangles.
 * @returns {LightTopology} The hierarchy.
 * @ignore
 */
const createLightTopology = ({ count, positions, index }) => {
    const bounds = new Float32Array(count * 6);
    for (let t = 0; t < count; t++) {
        const a = index(t * 3) * 3, b = index(t * 3 + 1) * 3, c = index(t * 3 + 2) * 3;
        for (let i = 0; i < 3; i++) {
            bounds[t * 6 + i] = Math.min(positions[a + i], positions[b + i], positions[c + i]);
            bounds[t * 6 + 3 + i] = Math.max(positions[a + i], positions[b + i], positions[c + i]);
        }
    }
    return createTopology(bounds, count);
};

/**
 * Combines two summaries, of which the result may be the first.
 *
 * @param {Float32Array} a - The buffer of the first.
 * @param {number} i - Its offset.
 * @param {Float32Array} b - The buffer of the second.
 * @param {number} j - Its offset.
 */
const combine = (a, i, b, j) => {
    if (b[j + POWER] === 0) return;
    if (a[i + POWER] === 0) {
        for (let k = 0; k < STRIDE; k++) a[i + k] = b[j + k];
        return;
    }

    let diagonal = 0;
    for (let k = 0; k < 3; k++) {
        a[i + k] = Math.min(a[i + k], b[j + k]);
        a[i + 3 + k] = Math.max(a[i + 3 + k], b[j + 3 + k]);
        diagonal += (a[i + 3 + k] - a[i + k]) ** 2;
    }
    a[i + POWER] += b[j + POWER];
    a[i + AREA] += b[j + AREA];
    a[i + OPEN] += b[j + OPEN];

    // surfaces filling a good part of their bounds are one lamp
    const compact = Math.PI * 0.25 * diagonal <= 4 * a[i + AREA];
    a[i + LAMPS] = compact ? 1 : a[i + LAMPS] + b[j + LAMPS];

    // the smallest cone around both
    const ax = a[i + AXIS], ay = a[i + AXIS + 1], az = a[i + AXIS + 2];
    const bx = b[j + AXIS], by = b[j + AXIS + 1], bz = b[j + AXIS + 2];
    const between = Math.acos(Math.min(Math.max(ax * bx + ay * by + az * bz, -1), 1));
    const angleA = a[i + ANGLE], angleB = b[j + ANGLE];
    if (Math.min(between + angleB, Math.PI) <= angleA) return;
    if (Math.min(between + angleA, Math.PI) <= angleB) {
        a[i + AXIS] = bx;
        a[i + AXIS + 1] = by;
        a[i + AXIS + 2] = bz;
        a[i + ANGLE] = angleB;
        return;
    }
    const angle = (angleA + between + angleB) * 0.5;
    const s = Math.sin(between);
    if (angle >= Math.PI || s < 1e-4) {
        a[i + ANGLE] = angle >= Math.PI || between > 1 ? Math.PI : angle + 1e-3;
        return;
    }
    const wa = Math.sin(between - (angle - angleA)) / s;
    const wb = Math.sin(angle - angleA) / s;
    a[i + AXIS] = ax * wa + bx * wb;
    a[i + AXIS + 1] = ay * wa + by * wb;
    a[i + AXIS + 2] = az * wa + bz * wb;
    a[i + ANGLE] = angle;
};

/**
 * A hierarchy over the emissive triangles of the scene, which finds the ones that matter at a point: the
 * shaders walk down from the root, and pick one of the two children of each node in proportion to a bound
 * of the light it brings, given its power, distance and orientation (Conty Estevez and Kulla 2018). See
 * scPickEmissive in the shaders.
 *
 * It has two levels, stored alike. The shape of the hierarchy of a mesh is kept, so an emitter which moves
 * or changes its light has its own nodes updated, and the few above rebuilt.
 *
 * A node holds the light of its two children, 8 words each: the center and the radius of the sphere around
 * it, its power, the part of it which leaves the surroundings of the lamps, the cone around its normals,
 * see packCone, and the reference, which is a node, or {@link SC_LEAF} with the index of a triangle.
 *
 * Many lamps are bulbs inside of a housing, whose light mostly ends there. So that the rest of the scene
 * does not sample them in vain, the light leaving their surroundings is measured, see
 * SurfaceCacheLampProbe, and decides at a distance.
 *
 * @ignore
 */
class SurfaceCacheLightTree {
    /** The number of triangles. */
    triangleCount = 0;

    /** The number of nodes. */
    nodeCount = 0;

    /** The first triangle of each emitter, and their number. @private */
    _triangleStarts = [0];

    /** The first node of each emitter, and their number. @private */
    _nodeStarts = [0];

    /** The summaries of the emitters. @private */
    _emitters = new Float32Array(0);

    /** @private */
    _leaves = new Float32Array(0);

    /** @private */
    _nodes = new Float32Array(0);

    /**
     * Lays the buffers out for a new list of emitters.
     *
     * @param {Emitter[]} emitters - The emitters.
     */
    setEmitters(emitters) {
        const { length } = emitters;
        this._emitters = new Float32Array(length * STRIDE);
        this._triangleStarts.length = this._nodeStarts.length = 0;
        let triangle = 0;
        let node = Math.max(length - 1, 1);
        let largest = length;
        for (const { triangles, topology } of emitters) {
            this._triangleStarts.push(triangle);
            this._nodeStarts.push(node);
            triangle += triangles.count;
            node += topology.children.length / 2;
            largest = Math.max(largest, triangles.count);
        }
        this._triangleStarts.push(triangle);
        this._nodeStarts.push(node);
        this.triangleCount = triangle;
        this.nodeCount = node;
        if (this._leaves.length < largest * STRIDE) {
            this._leaves = new Float32Array(largest * STRIDE);
            this._nodes = new Float32Array(largest * STRIDE);
        }
    }

    /**
     * Writes the triangles and the nodes of an emitter.
     *
     * @param {number} index - Its index in the list.
     * @param {Emitter} emitter - The emitter.
     * @param {Float32Array} f32 - The buffer to write to.
     * @param {Uint32Array} u32 - The same buffer, as integers.
     * @param {number} triangleBase - The offset of the first triangle of the tree, in words.
     * @param {number} nodeBase - The offset of its first node.
     * @returns {number} The area of the lamps of the emitter, on average.
     */
    writeEmitter(index, { triangles, topology, transform: m, material, luminance, twoSided, openness }, f32, u32, triangleBase, nodeBase) {
        const { positions, uvs, index: corner, emission, brightness } = triangles;
        const { order } = topology;
        const leaves = this._leaves;
        const firstTriangle = this._triangleStarts[index];
        const first = triangleBase + firstTriangle * SC_EMISSIVE_WORDS;
        const uv = [0, 0, 0, 0, 0, 0];

        // the light leaves the side the vertices are counterclockwise from, which mirroring turns around
        const mirrored = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]) < 0;

        for (let i = 0; i < order.length; i++) {
            const o = first + i * SC_EMISSIVE_WORDS;
            const l = i * STRIDE;
            for (let k = 0; k < 3; k++) {
                const v = corner(order[i] * 3 + (mirrored && k ? 3 - k : k));
                const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
                for (let c = 0; c < 3; c++) {
                    const p = m[c] * x + m[4 + c] * y + m[8 + c] * z + m[12 + c];
                    leaves[l + c] = k ? Math.min(leaves[l + c], p) : p;
                    leaves[l + 3 + c] = k ? Math.max(leaves[l + 3 + c], p) : p;
                    f32[o + k * 4 + c] = p - (k ? f32[o + c] : 0);
                }
                if (uvs) {
                    uv[k * 2] = uvs[v * 2];
                    uv[k * 2 + 1] = uvs[v * 2 + 1];
                }
            }
            if (emission) {
                u32[o + 12] = emission[order[i]];
            } else {
                packUvs(uv, u32, o + 12, o + 7, o + 11);
            }
            u32[o + 13] = material;

            const x = f32[o + 5] * f32[o + 10] - f32[o + 6] * f32[o + 9];
            const y = f32[o + 6] * f32[o + 8] - f32[o + 4] * f32[o + 10];
            const z = f32[o + 4] * f32[o + 9] - f32[o + 5] * f32[o + 8];
            const length = Math.sqrt(x * x + y * y + z * z);
            const scale = length > 0 ? 1 / length : 0;
            leaves[l + POWER] = length * 0.5 * luminance * (brightness ? brightness[order[i]] : 1);
            leaves[l + AXIS] = x * scale;
            leaves[l + AXIS + 1] = y * scale;
            leaves[l + AXIS + 2] = z * scale;
            leaves[l + ANGLE] = twoSided ? Math.PI : 0;
            leaves[l + AREA] = length * 0.5;
            leaves[l + LAMPS] = 1;
            leaves[l + OPEN] = leaves[l + POWER] * (openness ? openness[i] : 1);
        }

        const node = this._nodeStarts[index];
        this._writeNodes(topology.children, i => (SC_LEAF | (firstTriangle + i)) >>> 0, leaves, node, f32, u32, nodeBase);
        const summary = this._emitters.subarray(index * STRIDE, (index + 1) * STRIDE);
        summary.set(this._nodes.subarray(0, STRIDE));

        const area = summary[AREA] / Math.max(summary[LAMPS], 1);
        for (let i = 0; i < order.length; i++) {
            f32[first + i * SC_EMISSIVE_WORDS + 3] = area;
        }
        return area;
    }

    /**
     * Writes the nodes over the emitters.
     *
     * @param {Float32Array} f32 - The buffer to write to.
     * @param {Uint32Array} u32 - The same buffer, as integers.
     * @param {number} nodeBase - The offset of the first node of the tree, in words.
     */
    writeTop(f32, u32, nodeBase) {
        const count = this._emitters.length / STRIDE;
        const bounds = new Float32Array(count * 6);
        for (let i = 0; i < count; i++) {
            bounds.set(this._emitters.subarray(i * STRIDE, i * STRIDE + 6), i * 6);
        }
        const { order, children } = createTopology(bounds, count);
        for (let i = 0; i < count; i++) {
            this._leaves.set(this._emitters.subarray(order[i] * STRIDE, (order[i] + 1) * STRIDE), i * STRIDE);
        }
        this._writeNodes(children, i => this._nodeStarts[order[i]], this._leaves, 0, f32, u32, nodeBase);
    }

    /**
     * @param {number} index - The index of an emitter.
     * @returns {number} Its power: the luminance it emits, over its area.
     */
    getPower(index) {
        return this._emitters[index * STRIDE + POWER];
    }

    /**
     * The range of the buffers an emitter takes.
     *
     * @param {number} index - The index of the emitter.
     * @returns {{ triangle: number, triangles: number, node: number, nodes: number }} The first of its
     * triangles, their number, and the same for its nodes.
     */
    getRange(index) {
        const triangle = this._triangleStarts[index];
        const node = this._nodeStarts[index];
        return {
            triangle,
            triangles: this._triangleStarts[index + 1] - triangle,
            node,
            nodes: this._nodeStarts[index + 1] - node
        };
    }

    /**
     * @param {Uint32Array} children - The children of the nodes.
     * @param {(i: number) => number} leafReference - Returns the reference of a leaf.
     * @param {Float32Array} leaves - The summaries of the leaves.
     * @param {number} first - The index of the first node.
     * @param {Float32Array} f32 - The buffer to write to.
     * @param {Uint32Array} u32 - The same buffer, as integers.
     * @param {number} nodeBase - The offset of the first node of the tree, in words.
     * @private
     */
    _writeNodes(children, leafReference, leaves, first, f32, u32, nodeBase) {
        const nodes = this._nodes;

        // the children follow their parent, so are summed up before it
        for (let i = children.length / 2 - 1; i >= 0; i--) {
            nodes[i * STRIDE + POWER] = 0;
            for (let slot = 0; slot < 2; slot++) {
                const o = nodeBase + (first + i) * SC_LIGHT_NODE_WORDS + slot * 8;
                const child = children[i * 2 + slot];
                if (child === NO_CHILD) {
                    u32.fill(0, o, o + 8);
                    continue;
                }
                const leaf = child >= SC_LEAF;
                const source = leaf ? leaves : nodes;
                const s = (leaf ? child & 0x0fffffff : child) * STRIDE;
                let diagonal = 0;
                for (let k = 0; k < 3; k++) {
                    f32[o + k] = (source[s + k] + source[s + 3 + k]) * 0.5;
                    diagonal += (source[s + 3 + k] - source[s + k]) ** 2;
                }
                f32[o + 3] = Math.sqrt(diagonal) * 0.5;
                f32[o + 4] = source[s + POWER];
                f32[o + 5] = source[s + OPEN];
                u32[o + 6] = packCone(source[s + AXIS], source[s + AXIS + 1], source[s + AXIS + 2], source[s + ANGLE]);
                u32[o + 7] = leaf ? leafReference(child & 0x0fffffff) : first + child;
                combine(nodes, i * STRIDE, source, s);
            }
        }
    }
}

export { SurfaceCacheLightTree, createLightTopology, packUvs };
