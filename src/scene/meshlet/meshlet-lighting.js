import {
    MESHLET_LIGHTING_FLAG_EMISSIVE, MESHLET_LIGHTING_FLAG_OPACITY, MESHLET_LIGHTING_FLAG_TWO_SIDED,
    MESHLET_LIGHTING_FLAG_WIDE_INDICES, MESHLET_LIGHTING_HEADER, MESHLET_LIGHTING_HEADER_U32S, MESHLET_LIGHTING_MAGIC,
    MESHLET_LIGHTING_RECORD, MESHLET_LIGHTING_RECORD_U32S, MESHLET_LIGHTING_VERSION
} from './constants.js';

const pad = size => (size + 3) & ~3;

/**
 * A coarse version of a part of a meshlet primitive with its colors in its triangles, for tracing the light
 * of a scene. It is baked next to the meshlets (MAG_meshlets_lighting), so that their pages, which stream for
 * the camera, are not needed for it.
 *
 * What the table of the file tells is there from the start, the triangles once loaded.
 *
 * @ignore
 */
class MeshletLightingProxy {
    /** The number of triangles. */
    triangleCount = 0;

    /** Whether the triangles have no back. */
    twoSided = false;

    /** Whether some triangles let a part of the light through. */
    translucent = false;

    /** Whether some triangles emit light. */
    emissive = false;

    /** How far the triangles are off the surface, in the space of the primitive. */
    error = 0;

    /** The box around it, the minimum and the maximum. */
    box = new Float32Array(6);

    /** Where its triangles are in the file, in bytes. */
    byteOffset = 0;

    /** The number of bytes they take. */
    byteLength = 0;

    /** The vertices of the triangles, null while not loaded. @type {Uint16Array|Uint32Array|null} */
    indices = null;

    /**
     * For each triangle, the square roots of its red, green and blue albedo, and its opacity, 8 bits each,
     * with red the lowest.
     *
     * @type {Uint32Array|null}
     */
    colors = null;

    /** For each triangle, the light it emits as RGB9E5, or null when none does. @type {Uint32Array|null} */
    emission = null;

    /** @type {Uint16Array|null} @private */
    _vertices = null;

    /** The words of its record. @type {Uint32Array} @private */
    _record;

    /** @type {Float32Array} @private */
    _step;

    /** @param {Uint32Array} record - The words of its record in the table of the file. */
    constructor(record) {
        const R = MESHLET_LIGHTING_RECORD;
        const f32 = new Float32Array(record.buffer, record.byteOffset, record.length);
        const flags = record[R.FLAGS];
        this._record = record;
        this._step = f32.subarray(R.STEP, R.STEP + 3);
        this.triangleCount = record[R.TRIANGLE_COUNT];
        this.twoSided = (flags & MESHLET_LIGHTING_FLAG_TWO_SIDED) !== 0;
        this.translucent = (flags & MESHLET_LIGHTING_FLAG_OPACITY) !== 0;
        this.emissive = (flags & MESHLET_LIGHTING_FLAG_EMISSIVE) !== 0;
        this.error = f32[R.ERROR];
        for (let k = 0; k < 3; k++) {
            this.box[k] = f32[R.ORIGIN + k];
            this.box[3 + k] = this.box[k] + 65535 * this._step[k];
        }

        const wide = (flags & MESHLET_LIGHTING_FLAG_WIDE_INDICES) !== 0;
        this.byteOffset = record[R.VERTICES];
        this.byteLength = pad(record[R.VERTEX_COUNT] * 6) + pad(this.triangleCount * (wide ? 12 : 6)) +
            this.triangleCount * (record[R.EMISSION] > 0 ? 8 : 4);
    }

    /**
     * Whether its triangles are there.
     *
     * @type {boolean}
     */
    get loaded() {
        return this.indices !== null;
    }

    /**
     * Takes its triangles from a part of the file, whose memory it then shares.
     *
     * @param {Uint8Array} bytes - The part, at a multiple of four bytes in its buffer.
     * @param {number} offset - Where in the file that starts.
     */
    load(bytes, offset) {
        const { _record: record, triangleCount } = this;
        const R = MESHLET_LIGHTING_RECORD;
        const view = (Type, field, length) => new Type(bytes.buffer, bytes.byteOffset + record[field] - offset, length);
        const wide = (record[R.FLAGS] & MESHLET_LIGHTING_FLAG_WIDE_INDICES) !== 0;
        this._vertices = view(Uint16Array, R.VERTICES, record[R.VERTEX_COUNT] * 3);
        this.indices = view(wide ? Uint32Array : Uint16Array, R.INDICES, triangleCount * 3);
        this.colors = view(Uint32Array, R.COLORS, triangleCount);
        this.emission = record[R.EMISSION] > 0 ? view(Uint32Array, R.EMISSION, triangleCount) : null;
    }

    /**
     * Lets go of its triangles.
     */
    unload() {
        this._vertices = this.indices = this.colors = this.emission = null;
    }

    /**
     * @returns {Float32Array} The positions of the vertices, once loaded.
     */
    getPositions() {
        const { _vertices: vertices, _step: step, box } = this;
        const positions = new Float32Array(vertices.length);
        for (let i = 0; i < vertices.length; i++) {
            positions[i] = box[i % 3] + vertices[i] * step[i % 3];
        }
        return positions;
    }
}

/**
 * The lighting proxies of an asset, as the table at the start of the file lists them: for each primitive its
 * parts, and for each part its levels of detail. Only very large primitives have more than one part.
 *
 * @ignore
 */
class MeshletLightingTable {
    /** The number of parts of all primitives. */
    partCount = 0;

    /** The number of triangles of the finest levels of all parts. */
    triangleCount = 0;

    /** The first part of each primitive, with the number of parts at the end. @type {Uint32Array} @private */
    _parts;

    /** The first record of each part, with the number of records at the end. @type {Uint32Array} @private */
    _levels;

    /** The words of the records. @type {Uint32Array} @private */
    _records;

    /** Those which were asked for. @type {MeshletLightingProxy[][]} @private */
    _proxies = [];

    /** @param {Uint8Array} bytes - The start of the file, at least the table. */
    constructor(bytes) {
        const H = MESHLET_LIGHTING_HEADER;
        const header = new Uint32Array(bytes.slice(0, MESHLET_LIGHTING_HEADER_U32S * 4).buffer);
        if (header[H.MAGIC] !== MESHLET_LIGHTING_MAGIC || header[H.VERSION] !== MESHLET_LIGHTING_VERSION) {
            throw new Error('not a meshlet lighting file of a known version');
        }
        const start = MESHLET_LIGHTING_HEADER_U32S * 4;
        const count = header[H.RECORD_COUNT];
        const end = start + count * MESHLET_LIGHTING_RECORD_U32S * 4;
        if (bytes.length < end) {
            throw new Error(`the table of the meshlet lighting file has ${bytes.length} bytes instead of ${end}`);
        }

        // its own copy, as the bytes can be a part of all of the file
        const records = new Uint32Array(bytes.slice(start, end).buffer);
        const primitives = header[H.PRIMITIVE_COUNT];
        const parts = new Uint32Array(primitives + 1);
        const levels = [];
        let last = -1;
        let lastPart = -1;
        for (let i = 0; i < count; i++) {
            const o = i * MESHLET_LIGHTING_RECORD_U32S;
            const primitive = records[o + MESHLET_LIGHTING_RECORD.PRIMITIVE];
            const part = records[o + MESHLET_LIGHTING_RECORD.PART];
            if (primitive >= primitives || primitive < last) {
                throw new Error('the table of the meshlet lighting file is not in the order of the primitives');
            }
            if (primitive !== last || part !== lastPart) {
                parts.fill(levels.length, last + 1, primitive + 1);
                levels.push(i);
                this.triangleCount += records[o + MESHLET_LIGHTING_RECORD.TRIANGLE_COUNT];
                last = primitive;
                lastPart = part;
            }
        }
        parts.fill(levels.length, last + 1);
        this.partCount = levels.length;
        this._parts = parts;
        this._levels = new Uint32Array([...levels, count]);
        this._records = records;
    }

    /**
     * @param {number} primitive - A primitive.
     * @returns {number} Its first part.
     */
    getFirstPart(primitive) {
        return this._parts[primitive];
    }

    /**
     * @param {number} primitive - A primitive.
     * @returns {number} The number of its parts, 0 when it has no proxy.
     */
    getPartCount(primitive) {
        return this._parts[primitive + 1] - this._parts[primitive];
    }

    /**
     * @param {number} part - A part.
     * @returns {MeshletLightingProxy[]} Its levels of detail, the finest first. Always the same ones.
     */
    getLevels(part) {
        let levels = this._proxies[part];
        if (!levels) {
            levels = [];
            for (let i = this._levels[part]; i < this._levels[part + 1]; i++) {
                const o = i * MESHLET_LIGHTING_RECORD_U32S;
                levels.push(new MeshletLightingProxy(this._records.subarray(o, o + MESHLET_LIGHTING_RECORD_U32S)));
            }
            this._proxies[part] = levels;
        }
        return levels;
    }
}

export { MeshletLightingProxy, MeshletLightingTable };
