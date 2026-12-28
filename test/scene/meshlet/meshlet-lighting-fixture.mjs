import {
    MESHLET_LIGHTING_FLAG_WIDE_INDICES, MESHLET_LIGHTING_HEADER_U32S, MESHLET_LIGHTING_MAGIC, MESHLET_LIGHTING_RECORD,
    MESHLET_LIGHTING_RECORD_U32S, MESHLET_LIGHTING_VERSION
} from '../../../src/scene/meshlet/constants.js';

const R = MESHLET_LIGHTING_RECORD;

/**
 * @typedef {object} LightingSource
 * @property {number[]} positions - The positions of the vertices.
 * @property {number[]} indices - The vertices of the triangles.
 * @property {number[]} colors - The word of each triangle.
 * @property {number[]} [emission] - The word of each triangle.
 * @property {number} [flags] - The flags.
 * @property {number} [error] - The error.
 * @property {number} [part] - The part of the primitive.
 */

/**
 * Writes a file of lighting proxies.
 *
 * @param {(LightingSource|LightingSource[]|null)[]} primitives - For each primitive its proxy, or the levels of
 * its parts, or null when it has none.
 * @returns {{ file: Uint8Array, tableByteLength: number }} The file, and the size of its table.
 */
export const encodeMeshletLighting = (primitives) => {
    const records = primitives.flatMap((primitive, i) => (primitive ? [primitive].flat() : []).map(level => ({ primitive: i, part: 0, ...level })));
    const words = [MESHLET_LIGHTING_MAGIC, MESHLET_LIGHTING_VERSION, primitives.length, records.length];
    words.length = MESHLET_LIGHTING_HEADER_U32S + records.length * MESHLET_LIGHTING_RECORD_U32S;
    words.fill(0, MESHLET_LIGHTING_HEADER_U32S);
    const tableByteLength = words.length * 4;
    const f32 = value => new Uint32Array(new Float32Array([value]).buffer)[0];
    const push = (typed) => {
        const offset = words.length * 4;
        const bytes = new Uint8Array(Math.ceil(typed.byteLength / 4) * 4);
        bytes.set(new Uint8Array(typed.buffer));
        words.push(...new Uint32Array(bytes.buffer));
        return offset;
    };

    // the coarse levels come first in the file
    const order = records.map((_, i) => i).sort((a, b) => (records[b].error ?? 0) - (records[a].error ?? 0));
    for (const i of order) {
        const { positions, indices, colors, emission, flags = 0, error = 0, primitive, part } = records[i];
        const o = MESHLET_LIGHTING_HEADER_U32S + i * MESHLET_LIGHTING_RECORD_U32S;
        words[o + R.VERTEX_COUNT] = positions.length / 3;
        words[o + R.TRIANGLE_COUNT] = indices.length / 3;
        words[o + R.FLAGS] = flags;
        words[o + R.ERROR] = f32(error);
        words[o + R.PRIMITIVE] = primitive;
        words[o + R.PART] = part;
        const origin = [0, 1, 2].map(k => Math.min(...positions.filter((_, j) => j % 3 === k)));
        const step = [0, 1, 2].map(k => (Math.max(...positions.filter((_, j) => j % 3 === k)) - origin[k]) / 65535);
        for (let k = 0; k < 3; k++) {
            words[o + R.ORIGIN + k] = f32(origin[k]);
            words[o + R.STEP + k] = f32(step[k]);
        }
        words[o + R.VERTICES] = push(new Uint16Array(positions.map((x, j) => (step[j % 3] > 0 ? Math.round((x - origin[j % 3]) / step[j % 3]) : 0))));
        words[o + R.INDICES] = push(flags & MESHLET_LIGHTING_FLAG_WIDE_INDICES ? new Uint32Array(indices) : new Uint16Array(indices));
        words[o + R.COLORS] = push(new Uint32Array(colors));
        if (emission) words[o + R.EMISSION] = push(new Uint32Array(emission));
    }
    return { file: new Uint8Array(new Uint32Array(words).buffer), tableByteLength };
};
