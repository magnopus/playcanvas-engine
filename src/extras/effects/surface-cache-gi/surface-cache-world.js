import { Debug } from '../../../core/debug.js';
import { Color } from '../../../core/math/color.js';
import { Mat4 } from '../../../core/math/mat4.js';
import { math } from '../../../core/math/math.js';
import { Vec3 } from '../../../core/math/vec3.js';
import { BoundingBox } from '../../../core/shape/bounding-box.js';
import {
    BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, CULLFACE_NONE, PRIMITIVE_TRIANGLES, SEMANTIC_POSITION,
    SEMANTIC_TEXCOORD, TYPE_INT16, TYPE_INT8, TYPE_UINT16, TYPE_UINT8
} from '../../../platform/graphics/constants.js';
import { StorageBuffer } from '../../../platform/graphics/storage-buffer.js';
import { BLEND_NONE, RENDERSTYLE_SOLID } from '../../../scene/constants.js';
import { MeshletLightingProxy } from '../../../scene/meshlet/meshlet-lighting.js';
import {
    SC_EMISSIVE_WORDS, SC_EMPTY, SC_ENTRY_WORDS, SC_INSTANCE_PARTS, SC_INSTANCE_WORDS, SC_LEAF_TRIANGLES, SC_LEAF_WORDS,
    SC_LIGHT_NODE_WORDS, SC_MATERIAL_ALBEDO_MAP, SC_MATERIAL_BAKED, SC_MATERIAL_EMISSIVE_MAP, SC_MATERIAL_TWO_SIDED,
    SC_MATERIAL_WORDS, SC_MAX_EMISSIVE, SC_MAX_INSTANT, SC_MAX_PARTS, SC_MESH_WORDS, SC_MIN_INSTANCE_PARTS,
    SC_MOVED_PART, SC_NODE_WORDS, SC_PROBE_RAYS, SC_TRIANGLE_WORDS
} from './constants.js';
import { BvhBuilder, splitTriangles, widenBvh } from './surface-cache-bvh.js';
import { SurfaceCacheChanges } from './surface-cache-changes.js';
import { SurfaceCacheLightTree, createLightTopology, packUvs } from './surface-cache-light-tree.js';
import { SurfaceCacheMaterialPool } from './surface-cache-material-pool.js';
import { SurfaceCacheMemory } from './surface-cache-memory.js';
import { SurfaceCacheTopLevel } from './surface-cache-top-level.js';

/**
 * @import { Compute } from '../../../platform/graphics/compute.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { Material } from '../../../scene/materials/material.js'
 * @import { Mesh } from '../../../scene/mesh.js'
 * @import { MeshInstance } from '../../../scene/mesh-instance.js'
 * @import { StandardMaterial } from '../../../scene/materials/standard-material.js'
 * @import { Emitter, LightTopology } from './surface-cache-light-tree.js'
 * @import { SurfaceCacheMeshlet } from './surface-cache-meshlets.js'
 * @import { WideBvh } from './surface-cache-bvh.js'
 */

/**
 * The triangles of a mesh, read from its buffers.
 *
 * @typedef {object} MeshTriangles
 * @property {number} count - The number of triangles.
 * @property {Float32Array} positions - The positions of the vertices.
 * @property {Float32Array|null} uvs - The texture coordinates of the vertices.
 * @property {(i: number) => number} index - Returns the vertex of a corner.
 * @property {Uint32Array|null} [colors] - For proxies, the color of each triangle, see MeshletLightingProxy.
 * @property {Uint32Array|null} [emission] - For proxies, the light each triangle emits, when any does.
 * @property {Float32Array|null} [brightness] - The luminance of that, relative to the mean of the triangles.
 * @ignore
 */

/**
 * The bottom level hierarchy of a mesh.
 *
 * @typedef {object} MeshRecord
 * @property {Mesh|MeshletLightingProxy} mesh - The mesh.
 * @property {number} uvSet - The texture coordinates its triangles hold.
 * @property {boolean} ready - Whether the hierarchy is on the GPU.
 * @property {boolean} failed - Whether the mesh cannot be read.
 * @property {number} count - The number of its triangles.
 * @property {number} wanted - The number of instances which want to be traced with it.
 * @property {number} used - The last frame it was asked for, or an instance with it came or went.
 * @property {MaterialRecord|null} material - For proxies, their material, as their triangles hold the colors.
 * @property {number} nodeBase - The offset of its nodes from the first mesh in the buffer, in vec4s.
 * @property {number} triBase - The offset of its triangles.
 * @property {number} words - The number of words of both, once known. There was no room for them when it is not ready.
 * @property {Float32Array} box - The box of its triangles, the minimum and the maximum.
 * @property {Uint32Array} nodes - Its first nodes, those nearest to the root.
 * @property {MeshTriangles|null} triangles - Its triangles, kept while its instances emit light.
 * @property {LightTopology|null} topology - The hierarchy over those, for the light tree.
 * @ignore
 */

/**
 * @typedef {object} MaterialRecord
 * @property {number} index - The index of the material.
 * @property {number} luminance - The luminance of its emissive light, before its emissive map.
 * @property {boolean} twoSided - Whether it emits light to both sides.
 * @property {boolean} cutout - Whether its opacity map cuts holes into the triangles.
 * @property {number} albedoLayer - The layer of the pool with its albedo and opacity maps, or -1 for none.
 * @property {number} emissiveLayer - The layer with its emissive map, or -1 for none.
 * @ignore
 */

/**
 * @typedef {object} InstanceRecord
 * @property {MeshInstance|SurfaceCacheMeshlet} source - The mesh instance, or the instance of a meshlet primitive.
 * The rays see it a bit longer than it exists, so only its transform may be read, which it keeps.
 * @property {MeshRecord} wanted - The mesh it is to be traced with.
 * @property {MeshRecord|null} mesh - The mesh the rays see, or null when they do not see the instance yet.
 * @property {MaterialRecord|null} material - Its material. For proxies that of the mesh.
 * @property {number} index - Its index in the world buffer.
 * @property {number} version - The version of the world transform it was last written with.
 * @property {Float32Array} rows - The rows of the inverse of that.
 * @property {number} frame - The last frame it was in the scene.
 * @property {number} lampArea - The area of the lamps it consists of, when it emits light.
 * @property {Float32Array|null} openness - The part of the light of each emissive triangle which leaves its
 * surroundings.
 * @property {Vec3|null} center - The center of the box around it in world space, when it emits light.
 * @property {number} radius - The radius of that box.
 * @property {number} power - The power of the light it emits.
 * @property {number|null} lastPower - The same, when it was last compared to that. Null when it emits light since,
 * without that being a change of the light.
 * @ignore
 */

/**
 * The instances of meshlets to trace.
 *
 * @typedef {object} MeshletSource
 * @property {SurfaceCacheMeshlet[]} instances - The instances.
 * @property {number} version - Changes with the instances, and with the proxies they have.
 * @property {boolean} selected - Whether they are a selection around the camera, with proxies of several levels of
 * detail.
 * @ignore
 */

/**
 * A mesh whose hierarchy is being built.
 *
 * @typedef {object} MeshJob
 * @property {MeshRecord} record - The mesh.
 * @property {Generator<boolean|void>} work - What is left to do. Yields true when it has to wait for the next frame.
 * @ignore
 */

/**
 * A hierarchy over the instances which is being built.
 *
 * @typedef {object} NextTopLevel
 * @property {{ instance: InstanceRecord, mesh: MeshRecord }[]|null} instances - The instances to trace once it is
 * complete, or null when it is a better one over the same.
 * @property {boolean} meshlets - Whether meshlets are among those which come, go or change their mesh with it.
 * @property {SurfaceCacheTopLevel} topLevel - The hierarchy.
 * @property {number[]} versions - The versions of the transforms of the instances when it was started.
 * @ignore
 */

const normalizeScale = {
    [TYPE_INT8]: 127,
    [TYPE_UINT8]: 255,
    [TYPE_INT16]: 32767,
    [TYPE_UINT16]: 65535
};

// a hierarchy whose instances keep moving is rebuilt after this many refits
const MAX_REFITS = 60;

// the frames without instances coming or going after which the hierarchy over them is refined
const SETTLE_FRAMES = 30;

// the words left to the scene, whatever the size of the meshes
const MAX_SCENE_WORDS = 2 ** 23;

// the most words the buffer grows by to hold more meshes
const MAX_GROWTH = 2 ** 23;

// the materials of the proxies, which come first: with a back, and without
const BAKED_MATERIALS = 2;

// How far rays leaving the surfaces the camera sees pass through the backs of a proxy, in its errors. The proxy
// can be in front of those surfaces by that much.
const PASS_ERRORS = 4;

// the most boxes added by splitting those of long triangles, relative to the number of triangles
const SPLITS = 0.5;

// the nodes of each mesh kept for the hierarchy over the instances to refer to
const TOP_NODES = 512;

// the triangles of a mesh to write in one go
const PIECE = 4096;

// The words between two changes of the hierarchy over the instances from which on each has an upload of its own.
// Copying fewer costs less than another upload.
const UPLOAD_GAP = 2 ** 13;

/**
 * @param {MeshInstance|SurfaceCacheMeshlet} source - An instance.
 * @returns {Mat4} Its transform to world space.
 */
const getTransform = source => ('proxy' in source ? source.transform : source.node.getWorldTransform());

/**
 * @param {MeshInstance|SurfaceCacheMeshlet} source - An instance, of which the transform is up to date.
 * @returns {number} The version of the transform.
 */
const getTransformVersion = source => ('proxy' in source ? source.version : source.node._aabbVer);

const _inverse = new Mat4();
const _before = [0, 0, 0, 0, 0, 0];
const _after = [0, 0, 0, 0, 0, 0];
const _color = new Color();
const _transform = new Float32Array(6);
const _min = new Vec3();
const _max = new Vec3();
const _localBox = new BoundingBox();
const _worldBox = new BoundingBox();

/**
 * @param {InstanceRecord} instance - An instance the rays see.
 * @returns {BoundingBox} The box around it in world space, valid until the next call.
 */
const getWorldBox = ({ source, mesh: { box } }) => {
    _localBox.setMinMax(_min.set(box[0], box[1], box[2]), _max.set(box[3], box[4], box[5]));
    _worldBox.setFromTransformedAabb(_localBox, getTransform(source));
    return _worldBox;
};

/**
 * How much an instance matters to the light at a point: about the part of the directions from there it covers.
 *
 * @param {MeshInstance|SurfaceCacheMeshlet} source - The instance.
 * @param {MeshRecord} mesh - Its mesh.
 * @param {Vec3|null} point - The point, or null when all matter the same.
 * @returns {number} The weight, 0-1.
 */
const getWeight = (source, { box }, point) => {
    if (!point) return 1;
    const { data } = getTransform(source);
    const x = (box[0] + box[3]) * 0.5;
    const y = (box[1] + box[4]) * 0.5;
    const z = (box[2] + box[5]) * 0.5;
    const dx = data[0] * x + data[4] * y + data[8] * z + data[12] - point.x;
    const dy = data[1] * x + data[5] * y + data[9] * z + data[13] - point.y;
    const dz = data[2] * x + data[6] * y + data[10] * z + data[14] - point.z;
    const scale = data[0] * data[0] + data[1] * data[1] + data[2] * data[2];
    const radius = ((box[3] - box[0]) ** 2 + (box[4] - box[1]) ** 2 + (box[5] - box[2]) ** 2) * 0.25 * scale;
    return Math.min(radius / Math.max(dx * dx + dy * dy + dz * dz, 1e-6), 1);
};

/**
 * Transforms two points of a box.
 *
 * @param {Float32Array} rows - The rows of the transform.
 * @param {Vec3} center - The one point.
 * @param {number} extent - How far the other one is from that, along each axis.
 * @param {number[]} result - Receives the coordinates of both.
 * @returns {number[]} The result.
 */
const transformRows = (rows, { x, y, z }, extent, result) => {
    for (let i = 0; i < 3; i++) {
        const o = i * 4;
        result[i] = rows[o] * x + rows[o + 1] * y + rows[o + 2] * z + rows[o + 3];
        result[i + 3] = result[i] + (rows[o] + rows[o + 1] + rows[o + 2]) * extent;
    }
    return result;
};

/**
 * How much the shape of an instance changes when it gets another proxy, by how far off the surface the two are.
 *
 * @param {MeshRecord} a - The one mesh.
 * @param {MeshRecord} b - The other one.
 * @returns {number} The part of its size, 0-1.
 */
const getDifference = ({ mesh: a }, { mesh: b, box }) => {
    if (!('error' in a) || !('error' in b)) return 1;
    const size = Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2]) * 0.5;
    return Math.min(Math.max(a.error, b.error) / Math.max(size, 1e-6), 1);
};

const nextPowerOfTwo = (value, min) => {
    let result = min;
    while (result < value) result *= 2;
    return result;
};

/**
 * The share of the light the specular layer of a material reflects, averaged over all directions. It is
 * small, but on a dark surface it is a good part of all the light reflected. The reflectance of a metal is
 * its color, which the rays take for the albedo, so this leaves out metals. It also leaves out specular
 * layers colored by a map, as the rays do not read those.
 *
 * @param {StandardMaterial} material - The material.
 * @returns {number} The reflectance, less than 1.
 */
const getSpecularReflectance = (material) => {
    let f0 = 1;
    if (material.useMetalness) {
        const ior = material.refractionIndex;
        f0 = ((1 - ior) / (1 + ior)) ** 2 * material.specularityFactor * (1 - material.metalness);
    }
    if (!material.useMetalness || material.useMetalnessSpecularColor) {
        _color.linear(material._specular);
        f0 *= 0.2126 * _color.r + 0.7152 * _color.g + 0.0722 * _color.b;
    }
    const mapped = material.specularMap || material.specularityFactorMap;
    if (mapped || !(f0 > 0)) return 0;

    // the split sum of GGX, integrated over the directions of a hemisphere and fitted to the roughness
    const roughness = math.clamp(material.glossInvert ? material.gloss : 1 - material.gloss, 0, 1);
    const scale = 0.9325 + roughness * (0.3873 + roughness * (0.3327 * roughness - 1.2572));
    const bias = 0.0497 + roughness * (roughness * (0.1012 * roughness - 0.1248) - 0.0217);
    return math.clamp(f0 * scale + Math.min(50 * f0, 1) * bias, 0, 0.95);
};

/**
 * Reads a vertex stream, converting normalized integers to floats.
 *
 * @param {Mesh} mesh - The mesh.
 * @param {string} semantic - The semantic of the stream.
 * @param {number} components - The number of components to return.
 * @returns {Float32Array|null} The stream, or null when the mesh does not have it.
 */
const readStream = (mesh, semantic, components) => {
    const element = mesh.vertexBuffer?.format.elements.find(e => e.name === semantic);
    if (!element) return null;
    const stride = element.numComponents;
    const count = mesh.vertexBuffer.numVertices;
    const raw = new Float32Array(count * stride);
    if (mesh.getVertexStream(semantic, raw) === 0) return null;

    const scale = element.normalize ? normalizeScale[element.dataType] ?? 1 : 1;
    if (stride === components && scale === 1) return raw;
    const data = new Float32Array(count * components);
    for (let i = 0; i < count; i++) {
        for (let c = 0; c < Math.min(components, stride); c++) {
            data[i * components + c] = Math.max(raw[i * stride + c] / scale, -1);
        }
    }
    return data;
};

/**
 * Reads the triangles of a mesh.
 *
 * @param {Mesh} mesh - The mesh.
 * @param {number} uvSet - The set of texture coordinates to read.
 * @returns {MeshTriangles|null} The triangles, or null when the mesh has none.
 * @ignore
 */
const readTriangles = (mesh, uvSet) => {
    const { type, base, count, baseVertex = 0 } = mesh.primitive[0];
    const triangleCount = Math.floor(count / 3);
    if (type !== PRIMITIVE_TRIANGLES || triangleCount === 0) return null;
    const positions = readStream(mesh, SEMANTIC_POSITION, 3);
    if (!positions) return null;

    let indices = null;
    const indexBuffer = mesh.indexBuffer[0];
    if (indexBuffer) {
        indices = new Uint32Array(indexBuffer.numIndices);
        if (mesh.getIndices(indices) === 0) return null;
    }
    return {
        count: triangleCount,
        positions,
        uvs: readStream(mesh, SEMANTIC_TEXCOORD + uvSet, 2),
        index: indices ? i => indices[base + i] + baseVertex : i => base + i
    };
};

/**
 * @param {number} word - A color as RGB9E5.
 * @returns {number} Its luminance.
 */
const getLuminance = (word) => {
    const scale = 2 ** ((word >>> 27) - 24);
    return (0.2126 * (word & 511) + 0.7152 * ((word >>> 9) & 511) + 0.0722 * ((word >>> 18) & 511)) * scale;
};

/**
 * @param {MeshletLightingProxy} proxy - The proxy of a meshlet primitive.
 * @returns {number} The mean of the luminances its triangles emit.
 */
const getMeanLuminance = ({ emission, triangleCount }) => {
    return emission ? emission.reduce((sum, word) => sum + getLuminance(word), 0) / triangleCount : 0;
};

/**
 * @param {number} length - A length.
 * @returns {number} The length in the 8 bits the leaves of the hierarchy hold of it, rounded up, or 0 for none.
 */
const encodeLength = length => (length > 0 ? math.clamp(Math.ceil((Math.log2(length) + 10) * 8) + 1, 1, 255) : 0);

/**
 * Reads the triangles of what a mesh record is of.
 *
 * @param {MeshRecord} record - The record.
 * @returns {MeshTriangles|null} The triangles, or null when there are none.
 */
const readRecord = ({ mesh, uvSet }) => {
    if (!(mesh instanceof MeshletLightingProxy)) {
        return mesh.vertexBuffer ? readTriangles(mesh, uvSet) : null;
    }
    if (!mesh.loaded) return null;
    const { triangleCount, indices, colors, emission } = mesh;
    const mean = getMeanLuminance(mesh);
    return {
        count: triangleCount,
        positions: mesh.getPositions(),
        uvs: null,
        index: i => indices[i],
        colors,
        emission,
        brightness: mean > 0 ? Float32Array.from(emission, word => getLuminance(word) / mean) : null
    };
};

/**
 * The scene as the rays of the surface cache see it: a two level bounding volume hierarchy traced
 * by compute shaders, as WebGPU does not expose ray tracing hardware, over the opaque triangle
 * meshes of the scene, with their materials.
 *
 * The hierarchies of the meshes and their triangles are built on the CPU when a mesh is first seen,
 * within a time budget each frame. All is in a single buffer, for the steps of the traversal to be alike:
 * first the hierarchy over the instances, the leaves of it, the instances, the materials, and the emissive
 * triangles with the tree over them, which are updated as they change. They are followed by the hierarchies
 * and the triangles of the meshes. Once those take a lot of memory, the ones not in use make room for others.
 *
 * When instances come or go, the hierarchy over them is rebuilt right away in a simple form,
 * and refined within the time budget once the scene has settled, see SurfaceCacheTopLevel. That of a large
 * scene is built within the budget from the start, and the rays see the instances as they were until then.
 *
 * Meshlets are traced as their lighting proxies, whose triangles hold their colors, so need no textures.
 *
 * Skinned, morphed, hardware instanced and transparent meshes are not traced.
 *
 * @ignore
 */
class SurfaceCacheWorld {
    /** @type {GraphicsDevice} */
    device;

    /** The number of mesh instances traced. */
    instanceCount = 0;

    /** The number of triangles of the meshes traced. */
    triangleCount = 0;

    /** The number of emissive triangles sampled explicitly. */
    emissiveCount = 0;

    /**
     * The offsets of the leaves of the hierarchy over the instances, the instances, the materials and
     * the emissive triangles in the world buffer, in vec4s.
     */
    layout = new Float32Array(4);

    /**
     * x = the number of emissive triangles, y = the offset of the tree over them, in vec4s, z = how far the
     * triangles can be off the surfaces the camera sees.
     */
    emissive = new Float32Array(4);

    /**
     * The hierarchies of the meshes, for each set of texture coordinates.
     *
     * @type {Map<Mesh|MeshletLightingProxy, MeshRecord[]>}
     * @private
     */
    _meshes = new Map();

    /** @type {Map<Material, MaterialRecord>} @private */
    _materials = new Map();

    /** The indices of materials nothing uses any more. @type {number[]} @private */
    _freeMaterials = [];

    /** The mesh instances to trace. @type {Map<MeshInstance, InstanceRecord>} @private */
    _instances = new Map();

    /** The instances of meshlets to trace. @type {Map<SurfaceCacheMeshlet, InstanceRecord>} @private */
    _meshlets = new Map();

    /** The version of the list those are from. @private */
    _meshletsVersion = -1;

    /** Whether the meshlets are a selection around the camera, out of too many to trace all. @private */
    _selected = false;

    /** The instances the rays see, in the order they are on the GPU. @type {InstanceRecord[]} @private */
    _active = [];

    /** Whether others are to be traced, or with other meshes. @private */
    _dirty = true;

    /** Whether meshlets are among them. @private */
    _meshletsDirty = true;

    /** The part of the scene which came, went or changed its shape since last asked for. @private */
    _changes = 0;

    /**
     * Where the camera is, for {@link SurfaceCacheWorld#takeChanges} to go by how large the instances appear.
     *
     * @type {Vec3|null}
     */
    viewpoint = null;

    /**
     * Whether a large part of what is around the camera moved, came or went since last set to false. Not for meshlets which
     * come and go as the camera moves, or get another proxy, see takeChanges.
     */
    touched = true;

    /**
     * Everything which did, and the lamps which changed. Not for those meshlets either.
     */
    changes = new SurfaceCacheChanges();

    /** The sum of the weights of the instances the rays see, see getWeight. @private */
    _weight = 0;

    /** The same for those which moved in this frame, by how far they did. @private */
    _movedWeight = 0;

    /** The meshes the instances wait for. @type {MeshRecord[]} @private */
    _queue = [];

    /** The proxies to prepare next, see prepare. @type {MeshletLightingProxy[]} @private */
    _requests = [];

    /** Whether there is no room for more of those. @private */
    _full = false;

    /** The least number of words there was no room for, since other meshes may make way last changed. @private */
    _lacking = Infinity;

    /** @type {MeshJob|null} @private */
    _job = null;

    /** @private */
    _frame = 0;

    /** Whether the set of emissive triangles changed. @private */
    _emissiveDirty = false;

    /** The instances whose emissive triangles changed. @type {Set<InstanceRecord>} @private */
    _emissiveMoved = new Set();

    /** The instances the light tree holds. @type {InstanceRecord[]} @private */
    _emitters = [];

    /** @private */
    _lightTree = new SurfaceCacheLightTree();

    /** Increases when the list of emissive triangles changes. */
    emissiveVersion = 0;

    /** The frame it last did. @private */
    _emissiveFrame = 0;

    /** The lamps which are gone since the changes of the lamps were last added. @type {InstanceRecord[]} @private */
    _goneEmitters = [];

    /** The materials which changed in this frame. @type {Set<MaterialRecord>} @private */
    _repainted = new Set();

    /** Whether the leaves of the hierarchy over the instances changed. @private */
    _entriesDirty = false;

    /** The indices of the instances which moved in this frame. @type {number[]} @private */
    _moved = [];

    /** The words changed last which are not uploaded yet, see _uploadChange. @private */
    _changeStart = 0;

    /** The end of those. @private */
    _changeEnd = 0;

    /** The buffer. @type {StorageBuffer|null} @private */
    _worldBuffer = null;

    /** The number of words the scene takes, before those of the meshes. @private */
    _sceneWords = 0;

    /** What of the words behind the scene the meshes take. @private */
    _memory = new SurfaceCacheMemory();

    /** The number of words there is room for. @private */
    _meshCapacity = 2 ** 17;

    /** The number of words from which on those not in use make room for others. */
    meshLimit = SC_MESH_WORDS;

    /** The frame the buffer was last replaced. @private */
    _grownFrame = -1;

    /** The hierarchy over the instances. @type {SurfaceCacheTopLevel|null} @private */
    _topLevel = null;

    /** The one being built to replace it. @type {NextTopLevel|null} @private */
    _next = null;

    /** The frames since instances came or went. @private */
    _settled = 0;

    /** Whether the hierarchy was refined since. @private */
    _refined = false;

    /** @param {GraphicsDevice} device - The graphics device. */
    constructor(device) {
        this.device = device;
        this.pool = new SurfaceCacheMaterialPool(device);
        const limits = /** @type {any} */ (device).limits;
        this._maxWords = Math.floor(Math.min(limits?.maxStorageBufferBindingSize ?? 2 ** 27, limits?.maxBufferSize ?? 2 ** 28) / 4);
        this._maxMeshWords = this._maxWords - MAX_SCENE_WORDS;

        // the meshes not in use have to make room before there is none left
        this.meshLimit = Math.min(this.meshLimit, this._maxMeshWords);
        this._allocateWorld(64, 64, 1);
    }

    /**
     * Forgets the scene, and gives back the memory.
     */
    destroy() {
        this.pool.destroy();
        this._worldBuffer.destroy();
    }

    /**
     * The number of meshes instances wait for, and of hierarchies over them.
     *
     * @type {number}
     */
    get pending() {
        return this._queue.length + (this._job ? 1 : 0) + (this._next?.instances ? 1 : 0);
    }

    /**
     * Whether the rays do not see the meshlets of the last update yet. Other instances may come and go all the
     * time, so do not count.
     *
     * @type {boolean}
     */
    get replacing() {
        return this._meshletsDirty || !!this._next?.meshlets;
    }

    /**
     * Forgets the whole scene, which is read again from the next update.
     */
    reset() {
        this._meshes.clear();
        this._materials.clear();
        this._freeMaterials.length = 0;
        this._instances.clear();
        this._meshlets.clear();
        this._meshletsVersion = -1;
        this._active.length = 0;
        this._next = null;
        this._queue.length = 0;
        this._requests = [];
        this._full = false;
        this._lacking = Infinity;
        this._job = null;
        this._memory.clear();
        this.triangleCount = 0;
        this.instanceCount = 0;
        this.emissiveCount = 0;
        this.emissive[0] = 0;
        this._dirty = true;
        this._meshletsDirty = true;
        this._emissiveDirty = false;
        this._emissiveMoved.clear();
        this._emitters.length = 0;
        this._goneEmitters.length = 0;
        this.changes.clear();
        this._repainted.clear();
        this.pool.reset();

        // the meshes the old hierarchy refers to are overwritten from now on
        this._topLevel = null;
        this._clearTopLevel();
        this._upload(0, SC_NODE_WORDS);
    }

    /**
     * Writes an empty hierarchy, until there are instances, without uploading it.
     *
     * @private
     */
    _clearTopLevel() {
        this._worldU32.fill(SC_EMPTY, 12, 16);
    }

    /**
     * Starts over after the device was lost, and the content of the buffers with it.
     */
    restore() {
        this.reset();
        this._upload(0, this._sceneWords);
    }

    /**
     * Binds the world to a compute tracing it.
     *
     * @param {Compute} compute - The compute.
     */
    bind(compute) {
        compute.setParameter('scWorldLayout', this.layout);
        compute.setParameter('scWorldEmissive', this.emissive);
        compute.setParameter('scWorld', this._worldBuffer);
        compute.setParameter('scMaterialMaps', this.pool.texture);
    }

    /**
     * Binds the world to the shaders reading it from the scope of the device.
     */
    bindGlobal() {
        const { scope } = this.device;
        scope.resolve('scWorldLayout').setValue(this.layout);
        scope.resolve('scWorldEmissive').setValue(this.emissive);
        scope.resolve('scWorld').setValue(this._worldBuffer);
        scope.resolve('scMaterialMaps').setValue(this.pool.texture);
    }

    /**
     * Makes room for more in the part of the scene, and keeps what is there.
     *
     * @param {number} instances - The number of instances to make room for.
     * @param {number} materials - The number of materials.
     * @param {number} emissive - The number of emissive triangles.
     * @private
     */
    _allocateWorld(instances, materials, emissive) {
        const { layout, _worldU32: previous } = this;
        const [, instanceBase, materialBase, emissiveBase] = Array.from(layout, base => base * 4);
        this._maxInstances = instances;
        this._maxMaterials = materials;
        this._maxEmissive = emissive;

        // opening an instance may add a few more leaves than asked for
        const leaves = this._getParts(instances) + 4;
        layout[0] = leaves * SC_NODE_WORDS / 4;
        layout[1] = layout[0] + leaves * SC_LEAF_WORDS / 4;
        layout[2] = layout[1] + instances * SC_INSTANCE_WORDS / 4;
        layout[3] = layout[2] + materials * SC_MATERIAL_WORDS / 4;

        // at most a node for each triangle, and one for each emitter
        this.emissive[1] = layout[3] + emissive * SC_EMISSIVE_WORDS / 4;
        const words = layout[3] * 4 + emissive * (SC_EMISSIVE_WORDS + SC_LIGHT_NODE_WORDS * 2);

        this._resize(words, this._meshCapacity);
        const data = new ArrayBuffer(words * 4);
        this._worldF32 = new Float32Array(data);
        this._worldU32 = new Uint32Array(data);
        if (previous) {
            this._worldU32.set(previous.subarray(instanceBase, materialBase), layout[1] * 4);
            this._worldU32.set(previous.subarray(materialBase, emissiveBase), layout[2] * 4);
        }
        const baked = layout[2] * 4 + 7;
        this._worldF32[baked] = SC_MATERIAL_BAKED;
        this._worldF32[baked + SC_MATERIAL_WORDS] = SC_MATERIAL_BAKED | SC_MATERIAL_TWO_SIDED;

        if (this._topLevel) {
            this._writeTopLevel(true);
        } else {
            this._clearTopLevel();
        }
        this._upload(0, layout[3] * 4);
        this._emitters.forEach(instance => this._emissiveMoved.add(instance));
    }

    /**
     * @param {number} instances - A number of instances.
     * @returns {number} The number of leaves of the hierarchy over them.
     * @private
     */
    _getParts(instances) {
        return Math.min(instances * SC_INSTANCE_PARTS, Math.max(SC_MAX_PARTS, instances * SC_MIN_INSTANCE_PARTS));
    }

    /**
     * Replaces the buffer by a larger one, keeping the meshes.
     *
     * @param {number} sceneWords - The number of words for the scene.
     * @param {number} meshCapacity - The number of words for the meshes.
     * @private
     */
    _resize(sceneWords, meshCapacity) {
        const previous = this._worldBuffer;
        const capacity = Math.min(meshCapacity, this._maxWords - sceneWords);
        const buffer = new StorageBuffer(this.device, (sceneWords + capacity) * 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
        if (this._memory.end > 0) {
            buffer.copy(previous, this._sceneWords * 4, sceneWords * 4, this._memory.end * 4);
            this._grownFrame = this._frame;
        }
        previous?.destroy();
        this._worldBuffer = buffer;
        this._sceneWords = sceneWords;
        this._meshCapacity = capacity;
    }

    /**
     * Finds room for a mesh.
     *
     * @param {number} words - The number of words it takes.
     * @returns {number} Its offset from the first mesh, or -1 when there is no room.
     * @private
     */
    _allocateMesh(words) {
        // The meshes are copied to a larger buffer when the GPU gets to the commands of the frame, which is
        // after all that is written during the frame. So in that frame, only what is behind them can be written.
        const { _memory: memory } = this;
        const grown = this._grownFrame === this._frame;
        const offset = grown ? -1 : memory.reuse(words);
        if (offset >= 0) return offset;

        if (memory.end + words > this._meshCapacity) {
            if (!grown && memory.end + words > this.meshLimit && this._evict(words)) {
                return this._allocateMesh(words);
            }
            if (memory.end + words > this._maxMeshWords) return -1;
            let capacity = this._meshCapacity;
            while (capacity < memory.end + words) capacity += Math.min(capacity, MAX_GROWTH);
            this._resize(this._sceneWords, Math.min(capacity, this._maxMeshWords));
            this._upload(0, this._sceneWords);
        }
        return memory.append(words);
    }

    /**
     * Whether a mesh is worth building, which takes far longer than finding out that there is no room for it.
     *
     * @param {MeshRecord} record - The mesh.
     * @returns {boolean} False when there was no room for it before, and still is none.
     * @private
     */
    _hasRoom({ words }) {
        // meshes cannot make way in the frame the buffer grew, see _allocateMesh
        const { _memory: memory } = this;
        if (words === 0 || this._grownFrame === this._frame) return true;
        if (memory.fits(words) || memory.end + words <= this._maxMeshWords || this._evict(words)) return true;
        this._lacking = Math.min(this._lacking, words);
        return false;
    }

    /**
     * Has the meshes there was no room for tried again, as others may not be in use any more.
     *
     * @private
     */
    _retryMeshes() {
        this._full = false;
        if (this._lacking === Infinity) return;
        this._lacking = Infinity;
        const records = Array.from(this._meshes.values()).flat().filter(({ ready, wanted, words }) => !ready && wanted > 0 && words > 0);

        // the smallest first, as there is no room for the others when there is none for that
        records.sort((a, b) => a.words - b.words).forEach(record => this._queue.push(record));
    }

    /**
     * Frees meshes which are not in use, those which are not for the longest time first.
     *
     * @param {number} words - The number of words to make room for.
     * @returns {boolean} Whether there is now.
     * @private
     */
    _evict(words) {
        if (words >= this._lacking) return false;
        const { _memory: memory, _meshes: meshes } = this;
        const kept = new Set(this._active.map(instance => instance.mesh));
        this._next?.instances?.forEach(({ mesh }) => kept.add(mesh));
        for (const proxy of this._requests) {
            meshes.get(proxy)?.forEach(record => kept.add(record));
        }
        const unused = [];
        for (const records of meshes.values()) {
            for (const record of records) {
                if (record.ready && record.wanted === 0 && !kept.has(record)) unused.push(record);
            }
        }

        // they stay when all of them are not enough
        if (unused.reduce((sum, record) => sum - record.words, memory.used) + words > this._maxMeshWords) return false;
        unused.sort((a, b) => b.used - a.used);

        // more than that, as finding out what is not in use takes a while
        const goal = memory.used - this.meshLimit / 16;
        const isRoom = () => memory.fits(words) || memory.end + words <= this._meshCapacity;
        while (unused.length > 0 && (memory.used > goal || !isRoom())) {
            const record = unused.pop();
            record.ready = false;
            memory.free(record.nodeBase * 4, record.words);
            this.triangleCount -= record.count;
            const records = meshes.get(record.mesh);
            records.splice(records.indexOf(record), 1);
            if (records.length === 0) meshes.delete(record.mesh);
        }
        return isRoom();
    }

    /**
     * Uploads a part of the world buffer.
     *
     * @param {number} start - The first word.
     * @param {number} count - The number of words.
     * @private
     */
    _upload(start, count) {
        if (count > 0) {
            this._worldBuffer.write(start * 4, this._worldU32, start, count);
        }
    }

    /**
     * Uploads a part of the world buffer, together with those next to it. The parts are to be given in order,
     * and the last ones to be uploaded by _flushChanges.
     *
     * @param {number} start - The first word.
     * @param {number} count - The number of words.
     * @private
     */
    _uploadChange(start, count) {
        if (start > this._changeEnd + UPLOAD_GAP) this._flushChanges();
        if (this._changeEnd === 0) this._changeStart = start;
        this._changeEnd = start + count;
    }

    /**
     * Uploads what is left of the changes.
     *
     * @private
     */
    _flushChanges() {
        this._upload(this._changeStart, this._changeEnd - this._changeStart);
        this._changeStart = this._changeEnd = 0;
    }

    /**
     * Prepares proxies for instances to come, in the given order, once they are loaded.
     *
     * @param {MeshletLightingProxy[]} proxies - The proxies, which replace those of the last call. All of them
     * are kept, also those which are ready.
     */
    prepare(proxies) {
        this._requests = proxies;
        this._retryMeshes();
        for (const proxy of proxies) {
            this._meshes.get(proxy)?.forEach((record) => {
                record.used = this._frame;
            });
        }
    }

    /**
     * @param {MeshletLightingProxy} proxy - A proxy.
     * @returns {boolean} Whether instances can be traced with it.
     */
    isReady(proxy) {
        return this._meshes.get(proxy)?.[0]?.ready ?? false;
    }

    /**
     * Brings the world up to date with the scene.
     *
     * @param {Iterable<MeshInstance>} meshInstances - The mesh instances of the scene.
     * @param {MeshletSource} meshlets - The instances of meshlets.
     * @param {number} deadline - The time to stop building hierarchies at, as given by performance.now.
     */
    update(meshInstances, meshlets, deadline) {
        this._frame++;
        this._collect(meshInstances, meshlets);

        // a scene which is gone leaves nothing behind
        if (this._instances.size + this._meshlets.size + this._requests.length === 0 && this._meshes.size > 0) {
            this.reset();
        }

        // What the rays see next, before the meshes, which there can be a lot of. Replacing it takes most of the time
        // there is in a large scene, so that has a frame of its own
        if (this._next && !this._next.instances && this._dirty) this._next = null;
        let next = null;
        if (this._next?.topLevel.bvh) {
            next = this._next;
            this._next = null;
        } else {
            this._next?.topLevel.step(deadline);
            this._build(deadline);
            if (!this._next) next = this._start(deadline);
        }

        const count = next?.instances?.length ?? 0;
        const materials = this._materials.size + BAKED_MATERIALS;
        if (count > this._maxInstances || materials > this._maxMaterials) {
            this._allocateWorld(nextPowerOfTwo(count, this._maxInstances), nextPowerOfTwo(materials, this._maxMaterials), this._maxEmissive);
        }

        // the materials first, as they decide which instances emit light
        this._writeMaterials();
        this.pool.update();
        this._settled++;
        if (this._repainted.size > 0) {
            for (const { source, mesh, material } of this._active) {
                if (this._repainted.has(material)) this._addChange(source, mesh, 1);
            }
            this._repainted.clear();
        }
        if (next) this._replace(next);
        this._writeMoved();
        if (this._entriesDirty && this._topLevel) this._writeEntries();
        if (this._emissiveDirty) {
            this._listEmissive();
        } else if (this._emissiveMoved.size > 0) {
            this._updateEmissive();
        }
    }

    /**
     * @param {Iterable<MeshInstance>} meshInstances - The mesh instances of the scene.
     * @param {MeshletSource} meshlets - The instances of meshlets.
     * @private
     */
    _collect(meshInstances, meshlets) {
        const { _instances: instances, _frame: frame } = this;
        for (const meshInstance of meshInstances) {
            const { mesh } = meshInstance;
            const material = /** @type {StandardMaterial} */ (meshInstance.material);
            if (!meshInstance.visible || !mesh || !material?._diffuse || material.blendType !== BLEND_NONE ||
                meshInstance.skinInstance || meshInstance.morphInstance || meshInstance.instancingCount > 0 ||
                meshInstance.renderStyle !== RENDERSTYLE_SOLID) {
                continue;
            }

            const instance = instances.get(meshInstance);
            if (instance && instance.wanted.mesh === mesh && instance.material === this._materials.get(material)) {
                instance.frame = frame;
                continue;
            }
            if (instance) instance.wanted.wanted--;
            const uvSet = (material.diffuseMap ? material.diffuseMapUv : material.emissiveMap ? material.emissiveMapUv : 0) ?? 0;
            instances.set(meshInstance, this._createInstance(meshInstance, mesh, uvSet, this._getMaterial(material)));
        }
        this._removeStale(instances);

        const { _meshlets: known } = this;
        if (this._selected !== meshlets.selected) {
            this._selected = meshlets.selected;
            this._dirty = this._meshletsDirty = true;
        }
        if (this._meshletsVersion === meshlets.version) return;
        this._meshletsVersion = meshlets.version;
        for (const meshlet of meshlets.instances) {
            const instance = known.get(meshlet);
            if (!instance) {
                known.set(meshlet, this._createInstance(meshlet, meshlet.proxy, 0, null));
                continue;
            }
            instance.frame = frame;
            if (instance.wanted.mesh !== meshlet.proxy) {
                instance.wanted.wanted--;
                instance.wanted = this._getMesh(meshlet.proxy, 0);
                this._want(instance.wanted);
            }
        }
        this._removeStale(known);
    }

    /**
     * Removes the instances which are not in the scene any more.
     *
     * @param {Map<MeshInstance|SurfaceCacheMeshlet, InstanceRecord>} instances - The instances.
     * @private
     */
    _removeStale(instances) {
        for (const [source, instance] of instances) {
            if (instance.frame !== this._frame) {
                instances.delete(source);
                instance.wanted.wanted--;
                this._setDirty(instance.wanted.mesh);
            }
        }
    }

    /**
     * Has the instances to trace listed again.
     *
     * @param {Mesh|MeshletLightingProxy} mesh - The mesh of the instance which came, went or changed.
     * @private
     */
    _setDirty(mesh) {
        this._dirty = true;
        if (mesh instanceof MeshletLightingProxy) this._meshletsDirty = true;
    }

    /**
     * @param {MeshInstance|SurfaceCacheMeshlet} source - The instance.
     * @param {Mesh|MeshletLightingProxy} mesh - Its mesh.
     * @param {number} uvSet - The set of texture coordinates its material uses.
     * @param {MaterialRecord|null} material - Its material, or null when that comes with the mesh.
     * @returns {InstanceRecord} Its record.
     * @private
     */
    _createInstance(source, mesh, uvSet, material) {
        const wanted = this._getMesh(mesh, uvSet);
        this._want(wanted);
        return {
            source,
            wanted,
            mesh: null,
            material,
            index: -1,
            version: -1,
            rows: new Float32Array(12),
            frame: this._frame,
            lampArea: 0,
            openness: null,
            center: null,
            radius: 0,
            power: 0,
            lastPower: 0
        };
    }

    /**
     * Has an instance traced with a mesh, once that is ready.
     *
     * @param {MeshRecord} record - The mesh.
     * @private
     */
    _want(record) {
        this._setDirty(record.mesh);
        if (record.wanted++ === 0 && !record.ready && !record.failed && this._job?.record !== record) {
            this._queue.push(record);
        }
    }

    /**
     * @param {Mesh|MeshletLightingProxy} mesh - The mesh.
     * @param {number} uvSet - The set of texture coordinates.
     * @returns {MeshRecord} Its record.
     * @private
     */
    _getMesh(mesh, uvSet) {
        let records = this._meshes.get(mesh);
        if (!records) {
            records = [];
            this._meshes.set(mesh, records);
        }
        let record = records.find(r => r.uvSet === uvSet);
        if (!record) {
            record = {
                mesh,
                uvSet,
                ready: false,
                failed: false,
                wanted: 0,
                used: this._frame,
                count: 0,
                material: null,
                nodeBase: 0,
                triBase: 0,
                words: 0,
                box: new Float32Array(6),
                nodes: new Uint32Array(0),
                triangles: null,
                topology: null
            };
            records.push(record);
        }
        return record;
    }

    /**
     * @param {Material} material - The material.
     * @returns {MaterialRecord} Its record, which _writeMaterials keeps up to date.
     * @private
     */
    _getMaterial(material) {
        let record = this._materials.get(material);
        if (!record) {
            const index = this._freeMaterials.pop() ?? BAKED_MATERIALS + this._materials.size;
            record = { index, luminance: 0, twoSided: false, cutout: false, albedoLayer: -1, emissiveLayer: -1 };
            this._materials.set(material, record);
        }
        return record;
    }

    /**
     * Lets go of the materials nothing uses any more. Their maps stay in the pool while there is room, so are still
     * there when they come back.
     *
     * @private
     */
    _releaseMaterials() {
        const used = new Set();
        for (const { material } of this._instances.values()) used.add(material);
        for (const { material } of this._active) used.add(material);
        for (const [material, record] of this._materials) {
            if (used.has(record)) continue;
            this._materials.delete(material);
            this._freeMaterials.push(record.index);
            this.pool.release(record.albedoLayer);
            this.pool.release(record.emissiveLayer);
        }
    }

    /**
     * Builds the hierarchies of new meshes.
     *
     * @param {number} deadline - The time to stop at.
     * @private
     */
    _build(deadline) {
        const { _queue: queue, _requests: requests } = this;
        let request = 0;
        const next = () => {
            while (queue.length > 0) {
                const record = queue.shift();
                if (record.wanted > 0 && !record.ready && this._hasRoom(record)) return record;
            }
            while (!this._full && request < requests.length) {
                const proxy = requests[request++];
                if (proxy.loaded && !this.isReady(proxy)) {
                    const record = this._getMesh(proxy, 0);
                    if (record.failed) continue;
                    if (this._hasRoom(record)) return record;
                    this._full = true;
                }
            }
            return null;
        };

        do {
            if (!this._job) {
                const record = next();
                if (!record) return;
                this._job = { record, work: this._buildMesh(record) };
            }
            const { done, value: isWaiting } = this._job.work.next();
            if (done) this._job = null;
            else if (isWaiting) return;
        } while (performance.now() < deadline);
    }

    /**
     * Builds the hierarchy of a mesh, in pieces of up to a millisecond.
     *
     * @param {MeshRecord} record - The mesh.
     * @yields {boolean|void} True when it has to wait for the next frame.
     * @private
     */
    *_buildMesh(record) {
        const triangles = readRecord(record);
        if (!triangles) {
            record.failed = true;
            return;
        }

        // no duplicates once the space gets scarce
        const splits = this._memory.used < this._maxWords / 2 ? SPLITS : 0;
        const { bounds, sources, count } = yield* splitTriangles(triangles.positions, triangles.index, triangles.count, splits);
        yield;
        const builder = new BvhBuilder(bounds, count, SC_LEAF_TRIANGLES);
        while (!builder.step(0)) yield;
        yield;
        const bvh = yield* widenBvh(builder.nodesF32, builder.nodesU32, builder.nodeCount, TOP_NODES);
        yield;
        yield* this._finishMesh(record, triangles, sources, builder, bvh);
    }

    /**
     * Appends a finished hierarchy to the buffers, with its triangles in the order of its leaves.
     *
     * @param {MeshRecord} record - The mesh.
     * @param {MeshTriangles} triangles - Its triangles.
     * @param {Uint32Array} sources - The triangle each leaf of the hierarchy is a part of.
     * @param {BvhBuilder} builder - The binary hierarchy.
     * @param {WideBvh} bvh - The hierarchy.
     * @yields {boolean|void} True when it has to wait for the next frame.
     * @private
     */
    *_finishMesh(record, triangles, sources, builder, bvh) {
        const { positions, uvs, index, colors, emission } = triangles;
        const count = builder.order.length;

        // a vertex and the two edges from it, with the texture coordinates of the three vertices, or the color
        // of the triangle and the light it emits
        const f32 = new Float32Array(count * SC_TRIANGLE_WORDS);
        const u32 = new Uint32Array(f32.buffer);
        const uv = [0, 0, 0, 0, 0, 0];
        for (let i = 0; i < count; i++) {
            const t = sources[builder.order[i]] * 3;
            const o = i * SC_TRIANGLE_WORDS;
            const v = [index(t), index(t + 1), index(t + 2)];
            for (let k = 0; k < 3; k++) {
                const p = positions[v[0] * 3 + k];
                f32[o + k] = p;
                f32[o + 4 + k] = positions[v[1] * 3 + k] - p;
                f32[o + 8 + k] = positions[v[2] * 3 + k] - p;
            }
            if (uvs) {
                for (let k = 0; k < 3; k++) {
                    uv[k * 2] = uvs[v[k] * 2];
                    uv[k * 2 + 1] = uvs[v[k] * 2 + 1];
                }
                packUvs(uv, u32, o + 3, o + 7, o + 11);
            } else if (colors) {
                u32[o + 3] = colors[t / 3];
                u32[o + 7] = emission ? emission[t / 3] : 0;
            }
            if (i % PIECE === PIECE - 1) yield;
        }

        // from here on all at once, as the buffer can be replaced between two frames
        const nodes = bvh.nodesU32.subarray(0, bvh.nodeCount * SC_NODE_WORDS);
        const words = nodes.length + count * SC_TRIANGLE_WORDS;
        let offset = this._allocateMesh(words);
        while (offset < 0 && this._grownFrame === this._frame) {
            // no other mesh could make way for it, see _allocateMesh
            yield true;
            offset = this._allocateMesh(words);
        }
        if (offset < 0) {
            Debug.warnOnce('SurfaceCacheGiEffect: the scene has more triangles than a storage buffer of the device can hold, some meshes are not traced.');
            record.words = words;
            this._lacking = Math.min(this._lacking, words);
            if (record.wanted === 0) this._full = true;
            return;
        }

        // the box around both children of the root, of which the second may be missing
        const { nodesF32 } = builder;
        for (let i = 0; i < 3; i++) {
            record.box[i] = Math.min(nodesF32[i], nodesF32[8 + i]);
            record.box[3 + i] = Math.max(nodesF32[4 + i], nodesF32[12 + i]);
        }
        record.nodes = nodes.slice(0, TOP_NODES * SC_NODE_WORDS);
        if (record.mesh instanceof MeshletLightingProxy) {
            const { twoSided, translucent } = record.mesh;
            const luminance = getMeanLuminance(record.mesh);
            record.material = { index: twoSided ? 1 : 0, luminance, twoSided, cutout: translucent, albedoLayer: -1, emissiveLayer: -1 };
        }

        const start = (this._sceneWords + offset) * 4;
        this._worldBuffer.write(start, nodes, 0, nodes.length);
        this._worldBuffer.write(start + nodes.length * 4, u32, 0, u32.length);
        record.nodeBase = offset / 4;
        record.triBase = (offset + nodes.length) / 4;
        record.words = words;
        record.count = triangles.count;
        record.ready = true;
        this.triangleCount += triangles.count;
        if (record.wanted > 0) this._setDirty(record.mesh);
    }

    /**
     * Writes the materials which changed. Their properties are plain fields, so all are evaluated.
     *
     * @private
     */
    _writeMaterials() {
        const { pool, _worldF32: f32, _worldU32: u32 } = this;
        const base = this.layout[2] * 4;
        let dirtyMin = Infinity;
        let dirtyMax = -1;

        for (const [key, record] of this._materials) {
            const o = base + record.index * SC_MATERIAL_WORDS;
            const material = /** @type {StandardMaterial} */ (key);
            let changed = false;
            let repainted = false;
            const set = (word, value) => {
                value = Math.fround(value);
                if (f32[o + word] !== value) {
                    f32[o + word] = value;
                    changed = true;

                    // the color, whether it is cut out, the flags and the map. The lamps tell of the light they emit
                    repainted ||= word < 4 || word === 7 || word === 8;
                }
            };

            const { diffuseMap, emissiveMap, opacityMap, alphaTest } = material;
            const cutoff = alphaTest > 0 && opacityMap ? alphaTest : 0;
            const albedoLayer = diffuseMap || cutoff > 0 ?
                pool.acquire(diffuseMap ?? opacityMap, cutoff > 0 ? opacityMap : null, material.opacityMapChannel) : -1;
            const emissiveLayer = emissiveMap ? pool.acquire(emissiveMap) : -1;

            // the ones it had after that, so that others cannot take them when they stay
            pool.release(record.albedoLayer);
            pool.release(record.emissiveLayer);
            record.albedoLayer = albedoLayer;
            record.emissiveLayer = emissiveLayer;

            // the fields behind the accessors, as reading those marks the material modified
            _color.linear(material._diffuse);
            set(0, _color.r);
            set(1, _color.g);
            set(2, _color.b);
            set(3, cutoff > 0 ? cutoff / Math.max(material.opacity, 1e-3) : 0);
            if (record.cutout !== cutoff > 0) {
                record.cutout = cutoff > 0;
                this._entriesDirty = true;
            }

            _color.linear(material._emissive).mulScalar(material.emissiveIntensity);
            set(4, _color.r);
            set(5, _color.g);
            set(6, _color.b);
            const luminance = 0.2126 * _color.r + 0.7152 * _color.g + 0.0722 * _color.b;
            const twoSided = material.cull === CULLFACE_NONE;
            if (record.luminance !== luminance || (luminance > 0 && record.twoSided !== twoSided)) {
                // lamps may flicker, which leaves the list of them alone
                if (record.luminance > 0 && luminance > 0) {
                    for (const instance of this._emitters) {
                        if (instance.material === record) this._emissiveMoved.add(instance);
                    }
                } else {
                    this._emissiveDirty = true;
                }
                record.luminance = luminance;
                record.twoSided = twoSided;
            }

            const flags = (twoSided ? SC_MATERIAL_TWO_SIDED : 0) |
                (albedoLayer >= 0 && diffuseMap ? SC_MATERIAL_ALBEDO_MAP : 0) |
                (emissiveLayer >= 0 ? SC_MATERIAL_EMISSIVE_MAP : 0);
            set(7, flags + getSpecularReflectance(material));
            set(8, Math.max(albedoLayer, 0));
            set(9, Math.max(emissiveLayer, 0));

            // the transform of the texture coordinates, the same for both maps
            const map = diffuseMap ? 'diffuse' : (emissiveMap ? 'emissive' : null);
            const transforms = material._mapTransforms;
            if (map && transforms.getUniformProperty(`texture_${map}MapTransform0`)) {
                transforms.write(map, 0, _transform, 0);
                transforms.write(map, 1, _transform, 3);
            } else {
                _transform.set([1, 0, 0, 0, 1, 0]);
            }
            set(10, _transform[2]);
            set(11, _transform[5]);
            set(12, _transform[0]);
            set(13, _transform[1]);
            set(14, _transform[3]);
            set(15, _transform[4]);

            if (changed) {
                if (repainted) this._repainted.add(record);
                dirtyMin = Math.min(dirtyMin, record.index);
                dirtyMax = Math.max(dirtyMax, record.index);
            }
        }
        Debug.assert(u32.length === f32.length);
        this._upload(base + dirtyMin * SC_MATERIAL_WORDS, (dirtyMax - dirtyMin + 1) * SC_MATERIAL_WORDS);
    }

    /**
     * Starts to build a hierarchy over the instances when it is time to.
     *
     * @param {number} deadline - The time to stop at.
     * @returns {NextTopLevel|null} The hierarchy, when it is complete already.
     * @private
     */
    _start(deadline) {
        let instances = null;
        let meshlets = false;
        let parts = 0;
        if (this._dirty) {
            instances = this._listReady();
            const instant = instances.length <= SC_MAX_INSTANT;
            if (!instant && this.pending > 0 && instances.length < this._active.length * 1.25) {
                // Each hierarchy over a large scene takes some time. While it loads, wait for more to change
                return null;
            }
            meshlets = this._meshletsDirty;
            this._dirty = this._meshletsDirty = false;
            parts = instant ? instances.length : this._getParts(instances.length);
            if (instant) deadline = Infinity;
        } else {
            // a better one, once the scene has settled or many instances moved
            const { settled, _active: active } = this;
            const large = active.length > SC_MAX_INSTANT;
            const refine = settled && !this._refined && !large;
            if (active.length === 0 || (!refine && this._topLevel.refits < MAX_REFITS)) return null;
            this._refined = settled;
            parts = settled || large ? this._getParts(active.length) : active.length;
        }

        const traced = instances ?? this._active;
        const versions = [];
        const topLevel = new SurfaceCacheTopLevel(traced.map((item) => {
            const { source } = item.instance ?? item;
            const { mesh } = item;
            const transform = getTransform(source);
            versions.push(getTransformVersion(source));
            return { transform, nodeBase: mesh.nodeBase, triBase: mesh.triBase, box: mesh.box, nodes: mesh.nodes };
        }), parts);
        const next = { instances, meshlets, topLevel, versions };
        if (instances && topLevel.step(deadline)) return next;
        this._next = next;
        return null;
    }

    /**
     * @returns {{ instance: InstanceRecord, mesh: MeshRecord }[]} The instances which can be traced. Those whose
     * mesh is not ready keep the one they have.
     * @private
     */
    _listReady() {
        const instances = [];
        const add = (instance) => {
            const { wanted, mesh } = instance;
            if (wanted.ready) {
                instances.push({ instance, mesh: wanted });
            } else if (mesh?.ready) {
                instances.push({ instance, mesh });
            }
        };
        this._instances.forEach(add);
        this._meshlets.forEach(add);
        return instances;
    }

    /**
     * Replaces the hierarchy over the instances, and the instances with it, all in one frame.
     *
     * @param {NextTopLevel} next - What to replace them by.
     * @private
     */
    _replace({ instances, topLevel, versions }) {
        if (instances) {
            const before = new Map(this._active.map(instance => [instance, instance.mesh]));
            let changes = 0;
            let total = 0;
            let moved = 0;
            this._active = instances.map(({ instance, mesh }, i) => {
                const weight = getWeight(instance.source, mesh, this.viewpoint);
                const last = before.get(instance);
                total += weight;
                if (last !== mesh) {
                    changes += weight * (last ? getDifference(last, mesh) : 1);
                    if (!('proxy' in instance.source)) {
                        moved += this._addChange(instance.source, mesh, 1);
                    }
                }
                before.delete(instance);
                instance.mesh = mesh;
                instance.material = mesh.material ?? instance.material;
                instance.index = i;
                return instance;
            });
            for (const [instance, mesh] of before) {
                const weight = getWeight(instance.source, mesh, this.viewpoint);
                changes += weight;
                if (!('proxy' in instance.source)) {
                    moved += this._addChange(instance.source, mesh, 1);
                }
                instance.mesh = null;
                mesh.used = this._frame;
            }
            this._weight = total;
            this.touched ||= moved > total * SC_MOVED_PART;
            this._changes = Math.max(this._changes, Math.min(changes / Math.max(total, 1e-6), 1));
            this.instanceCount = instances.length;
            this._settled = 0;
            this._refined = false;
            this._releaseMaterials();
            this._retryMeshes();

            // the instances change places, and hold whether they are listed
            this._emissiveDirty = true;
        }

        // those which moved in the meantime
        const active = this._active;
        let moved = false;
        for (let i = 0; i < active.length; i++) {
            const instance = active[i];
            const transform = getTransform(instance.source);
            const version = getTransformVersion(instance.source);
            if (versions[i] !== version) {
                topLevel.move(i, transform);
                moved = true;
            }
            if (instances) {
                if (instance.version !== version && instance.material.luminance > 0) this._emissiveMoved.add(instance);
                this._writeInstance(i, transform, version);
            }
        }
        if (moved) topLevel.refit();
        this._topLevel = topLevel;
        if (instances) this._upload(this.layout[1] * 4, active.length * SC_INSTANCE_WORDS);
        this._writeTopLevel(true);
    }

    /**
     * Writes an instance, without uploading it.
     *
     * @param {number} index - Its index.
     * @param {Mat4} transform - Its transform to world space.
     * @param {number} version - The version of that.
     * @private
     */
    _writeInstance(index, transform, version) {
        const { _worldF32: f32 } = this;
        const o = this.layout[1] * 4 + index * SC_INSTANCE_WORDS;
        const instance = this._active[index];
        const { rows } = instance;
        if (instance.version !== version) {
            const { mesh, source } = instance;
            const moves = instance.version !== -1;
            const { center, halfExtents } = getWorldBox(instance);
            const extent = halfExtents.length() / Math.sqrt(3);
            const before = moves ? transformRows(rows, center, extent, _before) : null;
            instance.version = version;

            // the rows of the transform from world to object space
            const m = _inverse.copy(transform).invert().data;
            for (let i = 0; i < 12; i++) {
                rows[i] = m[(i & 3) * 4 + (i >> 2)];
            }

            if (before) {
                // how far it moved or turned, by its size
                const { box } = mesh;
                const after = transformRows(rows, center, extent, _after);
                const size = Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2]) * 0.5;
                const moved = Math.max(
                    Math.hypot(after[0] - before[0], after[1] - before[1], after[2] - before[2]),
                    Math.hypot(after[3] - before[3], after[4] - before[4], after[5] - before[5])
                ) / Math.max(size, 1e-6);
                this._movedWeight += this._addChange(source, mesh, Math.min(moved, 1));
            }
        }
        for (let i = 0; i < 12; i++) {
            f32[o + i] = rows[i];
        }
        this._worldU32[o + 14] = instance.material.index;
    }

    /**
     * Tells the patches about an instance which came, went, moved or looks different.
     *
     * @param {MeshInstance|SurfaceCacheMeshlet} source - The instance.
     * @param {MeshRecord} mesh - Its mesh.
     * @param {number} strength - How different the scene is there, 0-1.
     * @returns {number} How much it matters to what is around the camera, see getWeight.
     * @private
     */
    _addChange(source, mesh, strength) {
        const { center, halfExtents } = getWorldBox({ source, mesh });
        this.changes.addSurface(center, halfExtents.length(), strength);
        return strength * getWeight(source, mesh, this.viewpoint);
    }

    /**
     * Writes the instances which moved, and updates the hierarchy over them.
     *
     * @private
     */
    _writeMoved() {
        const { _active: active, _topLevel: topLevel, _moved: moved, _worldU32: u32 } = this;
        moved.length = 0;
        this._movedWeight = 0;
        for (let i = 0; i < active.length; i++) {
            const instance = active[i];
            const transform = getTransform(instance.source);
            const version = getTransformVersion(instance.source);
            if (instance.version === version) continue;
            this._writeInstance(i, transform, version);
            topLevel.move(i, transform);
            if (instance.material.luminance > 0) this._emissiveMoved.add(instance);
            moved.push(i);
        }
        if (moved.length === 0) return;
        this.touched ||= this._movedWeight > this._weight * SC_MOVED_PART;

        // the nodes above them, their leaves and they themselves, in the order they have in the buffer
        topLevel.refit();
        const { updated, updatedCount, bvh } = topLevel;
        for (let i = 0; i < updatedCount; i++) {
            const start = updated[i] * SC_NODE_WORDS;
            for (let k = start; k < start + SC_NODE_WORDS; k++) u32[k] = bvh.nodesU32[k];
            this._uploadChange(start, SC_NODE_WORDS);
        }
        const leafBase = this.layout[0] * 4;
        for (let i = 0; i < moved.length; i++) {
            const first = topLevel.getFirstLeaf(moved[i]);
            const end = topLevel.getFirstLeaf(moved[i] + 1);
            this._writeLeaves(first, end);
            this._uploadChange(leafBase + first * SC_LEAF_WORDS, (end - first) * SC_LEAF_WORDS);
        }
        const instanceBase = this.layout[1] * 4;
        for (let i = 0; i < moved.length; i++) {
            this._uploadChange(instanceBase + moved[i] * SC_INSTANCE_WORDS, SC_INSTANCE_WORDS);
        }
        this._flushChanges();
    }

    /**
     * The part of the scene which came, went or changed its shape since the last call, at the time most did.
     *
     * @returns {number} The part, 0-1.
     */
    takeChanges() {
        const changes = this._changes;
        this._changes = 0;
        return changes;
    }

    /**
     * Uploads the hierarchy over the instances.
     *
     * @param {boolean} entries - Whether its leaves changed as well.
     * @private
     */
    _writeTopLevel(entries) {
        const { bvh } = this._topLevel;
        const words = bvh.nodeCount * SC_NODE_WORDS;
        this._worldU32.set(bvh.nodesU32.subarray(0, words), 0);
        this._upload(0, words);
        if (entries) this._writeEntries();
    }

    /**
     * Writes and uploads all leaves of the hierarchy over the instances.
     *
     * @private
     */
    _writeEntries() {
        this._entriesDirty = false;
        const { count } = this._topLevel;
        this._writeLeaves(0, count);
        this._upload(this.layout[0] * 4, count * SC_LEAF_WORDS);
    }

    /**
     * Writes leaves of the hierarchy over the instances. They hold all that takes a ray into their
     * instance: the rows of its transform, its index, with the highest bit set when its material has holes and
     * the 8 bits below it telling how far rays pass through its backs, the node to start at, and the offsets of
     * the nodes and the triangles of its mesh.
     *
     * @param {number} first - The first leaf to write, without uploading it.
     * @param {number} end - The end of those.
     * @private
     */
    _writeLeaves(first, end) {
        const { _worldU32: u32, _active: active } = this;
        const { entries } = this._topLevel;
        const base = this.layout[0] * 4;
        const instanceBase = this.layout[1] * 4;
        const meshBase = this._sceneWords / 4;
        let last = -1;
        let word = 0;
        for (let i = first; i < end; i++) {
            const e = i * SC_ENTRY_WORDS;
            const o = base + i * SC_LEAF_WORDS;
            const instance = entries[e];
            if (instance !== last) {
                last = instance;
                word = instance | (this._getPassLength(active[instance]) << 23) | (active[instance].material.cutout ? 0x80000000 : 0);
            }
            const source = instanceBase + instance * SC_INSTANCE_WORDS;
            for (let k = 0; k < 12; k++) {
                u32[o + k] = u32[source + k];
            }
            u32[o + 12] = word;
            u32[o + 13] = entries[e + 1];
            u32[o + 14] = meshBase + entries[e + 2];
            u32[o + 15] = meshBase + entries[e + 3];
        }
    }

    /**
     * The coarse levels of proxies can be in front of the surfaces the camera sees, whose rays would then start
     * inside of them. All others are close enough for the rays to start in front of them.
     *
     * @param {InstanceRecord} instance - An instance.
     * @returns {number} How far such rays pass through its backs, see encodeLength.
     * @private
     */
    _getPassLength({ source, mesh }) {
        if (!this._selected || !mesh.material || mesh.material.twoSided) return 0;
        return encodeLength(mesh.mesh.error * source.scale * PASS_ERRORS);
    }

    /**
     * Lists the instances which emit light, and writes their triangles and the tree over them.
     *
     * @private
     */
    _listEmissive() {
        this._emissiveDirty = false;

        // the brightest instances first, as far as they fit. Whether the triangles of an instance are
        // listed is all or nothing, so that a ray hitting one knows
        const emitters = this._active
        .filter(instance => instance.material.luminance > 0)
        .map((instance) => {
            const { x, y, z } = getWorldBox(instance).halfExtents;
            return { instance, power: instance.material.luminance * (x * y + y * z + z * x) };
        })
        .sort((a, b) => b.power - a.power);

        const listed = [];
        const others = [];
        let count = 0;
        for (const { instance } of emitters) {
            const { mesh } = instance;
            mesh.triangles ??= readRecord(mesh);
            if (mesh.triangles && count + mesh.triangles.count <= SC_MAX_EMISSIVE) {
                mesh.topology ??= createLightTopology(mesh.triangles);
                listed.push(instance);
                count += mesh.triangles.count;
            } else {
                others.push(instance);
            }
        }

        if (count > this._maxEmissive) {
            this._allocateWorld(this._maxInstances, this._maxMaterials, nextPowerOfTwo(count, 64));
        }

        this.emissiveCount = count;
        this.emissive[0] = count;
        const same = listed.length === this._emitters.length && listed.every((instance, i) => instance === this._emitters[i]);
        if (!same) {
            // lamps which come and go with the camera do not change the light
            const isSilent = ({ source }) => this._selected && 'proxy' in source;
            const gone = new Set(this._emitters);
            for (const instance of listed) {
                if (!gone.delete(instance) && isSilent(instance)) instance.lastPower = null;
            }
            for (const instance of gone) {
                instance.power = 0;
                if (!isSilent(instance)) this._goneEmitters.push(instance);
            }
            this._emitters = listed;
            this.emissiveVersion++;
            this._emissiveFrame = this._frame;
            this._lightTree.setEmitters(listed.map(instance => this._createEmitter(instance)));
            listed.forEach(instance => this._emissiveMoved.add(instance));
        }
        this._updateEmissive();
        const instanceBase = this.layout[1] * 4;
        for (const { index } of others) {
            this._worldF32[instanceBase + index * SC_INSTANCE_WORDS + 15] = 0;
        }
        for (const { index, lampArea } of listed) {
            this._worldF32[instanceBase + index * SC_INSTANCE_WORDS + 15] = lampArea;
        }
        this._upload(instanceBase, this.instanceCount * SC_INSTANCE_WORDS);
    }

    /**
     * @param {InstanceRecord} instance - An instance which emits light.
     * @returns {Emitter} The instance as the light tree sees it.
     * @private
     */
    _createEmitter({ source, mesh, material, openness }) {
        return {
            triangles: mesh.triangles,
            topology: mesh.topology,
            transform: getTransform(source).data,
            material: material.index,
            luminance: material.luminance,
            twoSided: material.twoSided,
            openness
        };
    }

    /**
     * Whether nothing came or went for a while.
     *
     * @type {boolean}
     */
    get settled() {
        return this._settled >= SETTLE_FRAMES && this.pending === 0;
    }

    /**
     * Whether no lamps came or went for a while, nor what surrounds them. With a selection around a moving
     * camera something always does, if most of it far from the lamps.
     *
     * @type {boolean}
     */
    get lampsSettled() {
        return this._selected ? this._frame - this._emissiveFrame >= SETTLE_FRAMES && this.pending === 0 : this.settled;
    }

    /**
     * Sets how much of the light of the lamps leaves their surroundings.
     *
     * @param {Uint32Array} rays - For each emissive triangle, how many of its rays did.
     */
    setOpenness(rays) {
        this._emitters.forEach((instance, i) => {
            const { triangle, triangles } = this._lightTree.getRange(i);

            // few, but not none, may still leave when none of the rays did
            instance.openness = Float32Array.from(rays.subarray(triangle, triangle + triangles), n => (n + 0.5) / (SC_PROBE_RAYS + 0.5));

            // now this is known, but the light is the same
            instance.lastPower = null;
            this._emissiveMoved.add(instance);
        });
    }

    /**
     * Tells the patches about the lamps which came, went, moved or shine brighter or darker than before.
     *
     * @private
     */
    _addLampChanges() {
        const { _goneEmitters: gone, changes } = this;
        const add = (instance) => {
            const { power, center, radius } = instance;
            const last = instance.lastPower ?? power;
            const change = Math.abs(power - last);
            if (change > 0) {
                changes.addLight(center, radius, change / Math.PI, change > 0.5 * Math.max(power, last));
            }
            instance.lastPower = power;
        };
        this._emitters.forEach(add);
        gone.forEach(add);
        gone.length = 0;
    }

    /**
     * Writes the emissive triangles of the instances which moved or changed, and the tree over them.
     *
     * @private
     */
    _updateEmissive() {
        const { _emissiveMoved: moved, _emitters: emitters, _lightTree: tree, _worldF32: f32, _worldU32: u32 } = this;
        const instanceBase = this.layout[1] * 4;
        const triangleBase = this.layout[3] * 4;
        const nodeBase = this.emissive[1] * 4;
        const all = moved.size >= emitters.length;
        let changed = false;
        emitters.forEach((instance, i) => {
            if (!moved.has(instance)) return;
            changed = true;
            const word = instanceBase + instance.index * SC_INSTANCE_WORDS + 15;
            f32[word] = instance.lampArea = tree.writeEmitter(i, this._createEmitter(instance), f32, u32, triangleBase, nodeBase);
            instance.power = tree.getPower(i);
            const { center, halfExtents } = getWorldBox(instance);
            instance.radius = halfExtents.length();
            if (!instance.center) {
                instance.center = center.clone();
            } else if (!instance.center.equals(center)) {
                // away from where it was, and toward where it is
                const distance = instance.center.distance(center);
                const moved = Math.min(distance / Math.max(instance.radius, 1), 1) * instance.power / Math.PI;
                this.changes.addLight(center, instance.radius + distance, moved, false);
                instance.center.copy(center);
            }
            if (!all) {
                const { triangle, triangles, node, nodes } = tree.getRange(i);
                this._upload(triangleBase + triangle * SC_EMISSIVE_WORDS, triangles * SC_EMISSIVE_WORDS);
                this._upload(nodeBase + node * SC_LIGHT_NODE_WORDS, nodes * SC_LIGHT_NODE_WORDS);
            }
            this._upload(word, 1);
        });
        moved.clear();
        this._addLampChanges();
        if (!changed) return;

        tree.writeTop(f32, u32, nodeBase);
        if (all) {
            this._upload(triangleBase, tree.triangleCount * SC_EMISSIVE_WORDS);
            this._upload(nodeBase, tree.nodeCount * SC_LIGHT_NODE_WORDS);
        } else {
            this._upload(nodeBase, emitters.length * SC_LIGHT_NODE_WORDS);
        }
    }
}

export { SurfaceCacheWorld, readTriangles };
