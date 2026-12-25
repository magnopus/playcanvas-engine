import { Debug } from '../../../core/debug.js';
import { Color } from '../../../core/math/color.js';
import { Mat4 } from '../../../core/math/mat4.js';
import { math } from '../../../core/math/math.js';
import {
    BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, CULLFACE_NONE, PRIMITIVE_TRIANGLES, SEMANTIC_POSITION,
    SEMANTIC_TEXCOORD, TYPE_INT16, TYPE_INT8, TYPE_UINT16, TYPE_UINT8
} from '../../../platform/graphics/constants.js';
import { StorageBuffer } from '../../../platform/graphics/storage-buffer.js';
import { BLEND_NONE, RENDERSTYLE_SOLID } from '../../../scene/constants.js';
import {
    SC_EMISSIVE_WORDS, SC_EMPTY, SC_ENTRY_WORDS, SC_INSTANCE_PARTS, SC_INSTANCE_WORDS, SC_LEAF_TRIANGLES, SC_LEAF_WORDS,
    SC_LIGHT_NODE_WORDS, SC_MATERIAL_ALBEDO_MAP, SC_MATERIAL_EMISSIVE_MAP, SC_MATERIAL_TWO_SIDED, SC_MATERIAL_WORDS, SC_MAX_EMISSIVE,
    SC_MAX_PARTS, SC_NODE_WORDS, SC_PROBE_RAYS, SC_TRIANGLE_WORDS
} from './constants.js';
import { BvhBuilder, splitTriangles, widenBvh } from './surface-cache-bvh.js';
import { SurfaceCacheLightTree, createLightTopology, packUvs } from './surface-cache-light-tree.js';
import { SurfaceCacheMaterialPool } from './surface-cache-material-pool.js';
import { SurfaceCacheTopLevel } from './surface-cache-top-level.js';

/**
 * @import { Compute } from '../../../platform/graphics/compute.js'
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { Material } from '../../../scene/materials/material.js'
 * @import { Mesh } from '../../../scene/mesh.js'
 * @import { Vec3 } from '../../../core/math/vec3.js'
 * @import { MeshInstance } from '../../../scene/mesh-instance.js'
 * @import { StandardMaterial } from '../../../scene/materials/standard-material.js'
 * @import { Emitter, LightTopology } from './surface-cache-light-tree.js'
 */

/**
 * The triangles of a mesh, read from its buffers.
 *
 * @typedef {object} MeshTriangles
 * @property {number} count - The number of triangles.
 * @property {Float32Array} positions - The positions of the vertices.
 * @property {Float32Array|null} uvs - The texture coordinates of the vertices.
 * @property {(i: number) => number} index - Returns the vertex of a corner.
 * @ignore
 */

/**
 * The bottom level hierarchy of a mesh.
 *
 * @typedef {object} MeshRecord
 * @property {Mesh} mesh - The mesh.
 * @property {number} uvSet - The texture coordinates its triangles hold.
 * @property {boolean} ready - Whether the hierarchy is on the GPU.
 * @property {boolean} failed - Whether the mesh cannot be traced.
 * @property {number} nodeBase - The offset of its nodes from the first mesh in the buffer, in vec4s.
 * @property {number} triBase - The offset of its triangles.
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
 * @ignore
 */

/**
 * @typedef {object} InstanceRecord
 * @property {MeshInstance} meshInstance - The mesh instance.
 * @property {MeshRecord} mesh - Its mesh.
 * @property {MaterialRecord} material - Its material.
 * @property {number} index - Its index in the world buffer.
 * @property {number} version - The version of the world transform it was last written with.
 * @property {number} frame - The last frame it was in the scene.
 * @property {number} lampArea - The area of the lamps it consists of, when it emits light.
 * @property {Float32Array|null} openness - The part of the light of each emissive triangle which leaves its
 * surroundings.
 * @property {number} power - The power of the light it emits.
 * @property {number} lastPower - The same, when the change of the lamps was last asked for.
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

// the most boxes added by splitting those of long triangles, relative to the number of triangles
const SPLITS = 0.5;

// the nodes of each mesh kept for the hierarchy over the instances to refer to
const TOP_NODES = 512;

const _inverse = new Mat4();
const _color = new Color();
const _transform = new Float32Array(6);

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
 * The scene as the rays of the surface cache see it: a two level bounding volume hierarchy traced
 * by compute shaders, as WebGPU does not expose ray tracing hardware, over the opaque triangle
 * meshes of the scene, with their materials.
 *
 * The hierarchies of the meshes and their triangles are built on the CPU when a mesh is first seen,
 * within a time budget each frame. All is in a single buffer, for the steps of the traversal to be alike:
 * first the hierarchy over the instances, the leaves of it, the instances, the materials, and the emissive
 * triangles with the tree over them, which are updated as they change. They are followed by the hierarchies
 * and the triangles of the meshes, which are appended, and copied when the buffer grows.
 *
 * When instances come or go, the hierarchy over them is rebuilt right away in a simple form,
 * and refined within the time budget once the scene has settled, see SurfaceCacheTopLevel.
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

    /** x = the number of emissive triangles, y = the offset of the tree over them, in vec4s. */
    emissive = new Float32Array(4);

    /**
     * The hierarchies of the meshes, for each set of texture coordinates.
     *
     * @type {Map<Mesh, MeshRecord[]>}
     * @private
     */
    _meshes = new Map();

    /** @type {Map<Material, MaterialRecord>} @private */
    _materials = new Map();

    /** @type {Map<MeshInstance, InstanceRecord>} @private */
    _instances = new Map();

    /** The instances on the GPU, in order. @type {InstanceRecord[]} @private */
    _active = [];

    /** @type {MeshRecord[]} @private */
    _queue = [];

    /** @type {{ record: MeshRecord, triangles: MeshTriangles, builder: BvhBuilder }|null} @private */
    _job = null;

    /** @private */
    _frame = 0;

    /** Whether the set of instances changed. @private */
    _instancesDirty = true;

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

    /** The lamps which are gone since their change was last asked for. @type {InstanceRecord[]} @private */
    _goneEmitters = [];

    /** Whether the leaves of the hierarchy over the instances changed. @private */
    _entriesDirty = false;

    /** The buffer. @type {StorageBuffer|null} @private */
    _worldBuffer = null;

    /** The number of words the scene takes, before those of the meshes. @private */
    _sceneWords = 0;

    /** The number of words the meshes take. @private */
    _meshWords = 0;

    /** The number of words there is room for. @private */
    _meshCapacity = 2 ** 17;

    /** The hierarchy over the instances. @type {SurfaceCacheTopLevel|null} @private */
    _topLevel = null;

    /** The one being built to replace it. @type {SurfaceCacheTopLevel|null} @private */
    _nextTopLevel = null;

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
        this._allocateWorld(64, 64, 1);
    }

    destroy() {
        this.pool.destroy();
        this._worldBuffer.destroy();
    }

    /**
     * The number of meshes waiting for their hierarchy.
     *
     * @type {number}
     */
    get pending() {
        return this._queue.length + (this._job ? 1 : 0);
    }

    /**
     * Forgets the whole scene, which is read again from the next update.
     */
    reset() {
        this._meshes.clear();
        this._materials.clear();
        this._instances.clear();
        this._active.length = 0;
        this._queue.length = 0;
        this._job = null;
        this._meshWords = 0;
        this.triangleCount = 0;
        this.instanceCount = 0;
        this.emissiveCount = 0;
        this.emissive[0] = 0;
        this._instancesDirty = true;
        this._emissiveDirty = false;
        this._emissiveMoved.clear();
        this._emitters.length = 0;
        this._goneEmitters.length = 0;
        this.pool.reset();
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
     * @param {number} instances - The number of instances to make room for.
     * @param {number} materials - The number of materials.
     * @param {number} emissive - The number of emissive triangles.
     * @private
     */
    _allocateWorld(instances, materials, emissive) {
        this._maxInstances = instances;
        this._maxMaterials = materials;
        this._maxEmissive = emissive;

        // opening an instance may add a few more leaves than asked for
        this._maxParts = Math.max(Math.min(instances * SC_INSTANCE_PARTS, SC_MAX_PARTS), instances);
        const leaves = this._maxParts + 4;
        const { layout } = this;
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

        // an empty hierarchy, until there are instances
        this._worldU32.fill(SC_EMPTY, 12, 16);
        this._upload(0, SC_NODE_WORDS);

        this._instancesDirty = true;
        this._emissiveDirty = true;
        this._emitters.length = 0;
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
        if (this._meshWords > 0) {
            buffer.copy(previous, this._sceneWords * 4, sceneWords * 4, this._meshWords * 4);
        }
        previous?.destroy();
        this._worldBuffer = buffer;
        this._sceneWords = sceneWords;
        this._meshCapacity = capacity;
    }

    /**
     * Appends a part of a mesh to the buffer.
     *
     * @param {Uint32Array} data - The data, a multiple of four words.
     * @returns {number} Its offset from the first mesh, in vec4s.
     * @private
     */
    _append(data) {
        const offset = this._meshWords;
        if (offset + data.length > this._meshCapacity) {
            this._resize(this._sceneWords, nextPowerOfTwo(offset + data.length, this._meshCapacity));
            this._upload(0, this._sceneWords);
        }
        this._meshWords += data.length;
        this._worldBuffer.write((this._sceneWords + offset) * 4, data, 0, data.length);
        return offset / 4;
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
     * Brings the world up to date with the scene.
     *
     * @param {Iterable<MeshInstance>} meshInstances - The mesh instances of the scene.
     * @param {number} budget - The time to spend on building hierarchies, in milliseconds.
     */
    update(meshInstances, budget) {
        this._frame++;
        this._collect(meshInstances);

        // a scene which is gone leaves nothing behind
        if (this._instances.size === 0 && this._meshes.size > 0) {
            this.reset();
        }

        this._build(budget);

        if (this._instancesDirty) {
            this._active.length = 0;
            for (const instance of this._instances.values()) {
                if (instance.mesh.ready) this._active.push(instance);
            }
        }
        const active = this._active;
        if (active.length > this._maxInstances || this._materials.size > this._maxMaterials) {
            this._allocateWorld(
                nextPowerOfTwo(active.length, this._maxInstances),
                nextPowerOfTwo(this._materials.size, this._maxMaterials),
                this._maxEmissive
            );
        }

        // the materials first, as they decide which instances emit light
        this._writeMaterials();
        this.pool.update();
        this._writeInstances(budget);
        if (this._emissiveDirty) {
            this._listEmissive();
        } else if (this._emissiveMoved.size > 0) {
            this._updateEmissive();
        }
    }

    /**
     * @param {Iterable<MeshInstance>} meshInstances - The mesh instances of the scene.
     * @private
     */
    _collect(meshInstances) {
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
            if (instance && instance.mesh.mesh === mesh && instance.material === this._materials.get(material)) {
                instance.frame = frame;
                continue;
            }
            if (instance?.material.luminance > 0) this._emissiveDirty = true;
            const uvSet = (material.diffuseMap ? material.diffuseMapUv : material.emissiveMap ? material.emissiveMapUv : 0) ?? 0;
            instances.set(meshInstance, {
                meshInstance,
                mesh: this._getMesh(mesh, uvSet),
                material: this._getMaterial(material),
                index: -1,
                version: -1,
                frame,
                lampArea: 0,
                openness: null,
                power: 0,
                lastPower: 0
            });
            this._instancesDirty = true;
        }

        for (const [meshInstance, instance] of instances) {
            if (instance.frame !== frame) {
                instances.delete(meshInstance);
                this._instancesDirty = true;
                if (instance.material.luminance > 0) this._emissiveDirty = true;
            }
        }
    }

    /**
     * @param {Mesh} mesh - The mesh.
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
            record = { mesh, uvSet, ready: false, failed: false, nodeBase: 0, triBase: 0, box: new Float32Array(6), nodes: new Uint32Array(0), triangles: null, topology: null };
            records.push(record);
            this._queue.push(record);
        }
        return record;
    }

    /**
     * @param {Material} material - The material.
     * @returns {MaterialRecord} Its record.
     * @private
     */
    _getMaterial(material) {
        let record = this._materials.get(material);
        if (!record) {
            record = { index: this._materials.size, luminance: 0, twoSided: false, cutout: false };
            this._materials.set(material, record);
        }
        return record;
    }

    /**
     * Builds the hierarchies of new meshes.
     *
     * @param {number} budget - The time to spend, in milliseconds.
     * @private
     */
    _build(budget) {
        const deadline = performance.now() + budget;
        do {
            if (!this._job) {
                const record = this._queue.shift();
                if (!record) return;
                const triangles = record.mesh.vertexBuffer ? readTriangles(record.mesh, record.uvSet) : null;
                if (!triangles) {
                    record.failed = true;
                    continue;
                }

                // no duplicates once the space gets scarce
                const splits = this._meshWords < this._maxWords / 2 ? SPLITS : 0;
                const { bounds, sources, count } = splitTriangles(triangles.positions, triangles.index, triangles.count, splits);
                this._job = { record, triangles, sources, builder: new BvhBuilder(bounds, count, SC_LEAF_TRIANGLES) };
            }
            if (!this._job.builder.step(deadline)) return;
            this._finishMesh(this._job);
            this._job = null;
        } while (performance.now() < deadline);
    }

    /**
     * Appends a finished hierarchy to the buffers, with its triangles in the order of its leaves.
     *
     * @param {{ record: MeshRecord, triangles: MeshTriangles, sources: Uint32Array, builder: BvhBuilder }} job - The job.
     * @private
     */
    _finishMesh({ record, triangles, sources, builder }) {
        const { positions, uvs, index } = triangles;
        const count = builder.order.length;
        const bvh = widenBvh(builder.nodesF32, builder.nodesU32, builder.nodeCount, TOP_NODES);
        const nodes = bvh.nodesU32.subarray(0, bvh.nodeCount * SC_NODE_WORDS);
        if (this._meshWords + nodes.length + count * SC_TRIANGLE_WORDS > this._maxWords - MAX_SCENE_WORDS) {
            Debug.warnOnce('SurfaceCacheGiEffect: the scene has more triangles than a storage buffer of the device can hold, some meshes are not traced.');
            record.failed = true;
            return;
        }

        // a vertex and the two edges from it, with the texture coordinates of the three vertices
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
            }
        }

        // the box around both children of the root, of which the second may be missing
        const { nodesF32 } = builder;
        for (let i = 0; i < 3; i++) {
            record.box[i] = Math.min(nodesF32[i], nodesF32[8 + i]);
            record.box[3 + i] = Math.max(nodesF32[4 + i], nodesF32[12 + i]);
        }
        record.nodes = nodes.slice(0, TOP_NODES * SC_NODE_WORDS);

        record.nodeBase = this._append(nodes);
        record.triBase = this._append(u32);
        record.ready = true;
        this.triangleCount += triangles.count;
        this._instancesDirty = true;
        this._emissiveDirty = true;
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
            const material = /** @type {StandardMaterial} */ (key);
            const o = base + record.index * SC_MATERIAL_WORDS;
            let changed = false;
            const set = (word, value) => {
                value = Math.fround(value);
                if (f32[o + word] !== value) {
                    f32[o + word] = value;
                    changed = true;
                }
            };

            const { diffuseMap, emissiveMap, opacityMap, alphaTest } = material;
            const cutoff = alphaTest > 0 && opacityMap ? alphaTest : 0;
            const albedoLayer = diffuseMap || cutoff > 0 ?
                pool.getLayer(diffuseMap ?? opacityMap, cutoff > 0 ? opacityMap : null, material.opacityMapChannel) : -1;
            const emissiveLayer = emissiveMap ? pool.getLayer(emissiveMap) : -1;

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
                dirtyMin = Math.min(dirtyMin, record.index);
                dirtyMax = Math.max(dirtyMax, record.index);
            }
        }
        Debug.assert(u32.length === f32.length);
        this._upload(base + dirtyMin * SC_MATERIAL_WORDS, (dirtyMax - dirtyMin + 1) * SC_MATERIAL_WORDS);
    }

    /**
     * Writes the instances which moved, and updates the hierarchy over them.
     *
     * @param {number} budget - The time to spend on refining the hierarchy, in milliseconds.
     * @private
     */
    _writeInstances(budget) {
        const { _active: active, _worldF32: f32, _worldU32: u32 } = this;
        const base = this.layout[1] * 4;
        const count = active.length;
        const rebuild = this._instancesDirty;

        // the instances change places, and hold whether they are listed
        if (rebuild) this._emissiveDirty = true;
        let dirtyMin = Infinity;
        let dirtyMax = -1;

        for (let i = 0; i < count; i++) {
            const instance = active[i];
            const { node } = instance.meshInstance;
            const world = node.getWorldTransform();
            if (!rebuild && instance.version === node._aabbVer) continue;
            instance.version = node._aabbVer;
            instance.index = i;
            dirtyMin = Math.min(dirtyMin, i);
            dirtyMax = i;
            if (instance.material.luminance > 0) this._emissiveMoved.add(instance);

            // the rows of the transform from world to object space
            const o = base + i * SC_INSTANCE_WORDS;
            const m = _inverse.copy(world).invert().data;
            for (let row = 0; row < 3; row++) {
                for (let col = 0; col < 4; col++) {
                    f32[o + row * 4 + col] = m[col * 4 + row];
                }
            }
            u32[o + 14] = instance.material.index;

            if (!rebuild) {
                this._topLevel.move(i, world);
                this._nextTopLevel?.move(i, world);
                this._entriesDirty = true;
            }
        }

        this._instancesDirty = false;
        this.instanceCount = count;
        if (rebuild) {
            this._settled = 0;
            this._refined = false;
            this._nextTopLevel = null;
            this._topLevel = this._createTopLevel(count);
            this._topLevel.step();
            this._writeTopLevel(true);
        } else if (count > 0) {
            this._settled++;
            this._refineTopLevel(dirtyMax >= 0, budget);
            if (this._entriesDirty) this._writeEntries();
        }
        if (dirtyMax >= 0) {
            this._upload(base + dirtyMin * SC_INSTANCE_WORDS, (dirtyMax - dirtyMin + 1) * SC_INSTANCE_WORDS);
        }
    }

    /**
     * @param {number} parts - The number of leaves.
     * @returns {SurfaceCacheTopLevel} The hierarchy over the instances, to be built.
     * @private
     */
    _createTopLevel(parts) {
        return new SurfaceCacheTopLevel(this._active.map(({ meshInstance, mesh }) => ({
            transform: meshInstance.node.getWorldTransform(),
            nodeBase: this._sceneWords / 4 + mesh.nodeBase,
            triBase: this._sceneWords / 4 + mesh.triBase,
            box: mesh.box,
            nodes: mesh.nodes
        })), parts);
    }

    /**
     * Replaces the hierarchy over the instances by a better one, once the scene has settled or many
     * instances moved, and refits it when they do.
     *
     * @param {boolean} moved - Whether instances moved.
     * @param {number} budget - The time to spend, in milliseconds.
     * @private
     */
    _refineTopLevel(moved, budget) {
        const { settled } = this;
        if (!this._nextTopLevel && ((settled && !this._refined) || this._topLevel.refits >= MAX_REFITS)) {
            this._refined = settled;
            const { length } = this._active;
            const parts = settled ? Math.min(length * SC_INSTANCE_PARTS, this._maxParts) : length;
            this._nextTopLevel = this._createTopLevel(parts);
        } else if (this._nextTopLevel?.step(performance.now() + budget)) {
            this._topLevel = this._nextTopLevel;
            this._nextTopLevel = null;
            this._writeTopLevel(true);
            return;
        }
        if (moved) {
            this._topLevel.refit();
            this._writeTopLevel(false);
        }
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
     * Writes the leaves of the hierarchy over the instances. They hold all that takes a ray into their
     * instance: the rows of its transform, its index, with the highest bit set when its material has holes,
     * the node to start at, and the offsets of the nodes and the triangles of its mesh.
     *
     * @private
     */
    _writeEntries() {
        this._entriesDirty = false;
        const { _worldU32: u32, _active: active } = this;
        const { entries, count } = this._topLevel;
        const base = this.layout[0] * 4;
        const instanceBase = this.layout[1] * 4;
        for (let i = 0; i < count; i++) {
            const e = i * SC_ENTRY_WORDS;
            const o = base + i * SC_LEAF_WORDS;
            const instance = entries[e];
            const source = instanceBase + instance * SC_INSTANCE_WORDS;
            for (let k = 0; k < 12; k++) {
                u32[o + k] = u32[source + k];
            }
            u32[o + 12] = active[instance].material.cutout ? (instance | 0x80000000) >>> 0 : instance;
            u32[o + 13] = entries[e + 1];
            u32[o + 14] = entries[e + 2];
            u32[o + 15] = entries[e + 3];
        }
        this._upload(base, count * SC_LEAF_WORDS);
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
            const { x, y, z } = instance.meshInstance.aabb.halfExtents;
            return { instance, power: instance.material.luminance * (x * y + y * z + z * x) };
        })
        .sort((a, b) => b.power - a.power);

        const instanceBase = this.layout[1] * 4;
        const listed = [];
        let count = 0;
        for (const { instance } of emitters) {
            const { mesh } = instance;
            mesh.triangles ??= readTriangles(mesh.mesh, mesh.uvSet);
            if (mesh.triangles && count + mesh.triangles.count <= SC_MAX_EMISSIVE) {
                mesh.topology ??= createLightTopology(mesh.triangles);
                listed.push(instance);
                count += mesh.triangles.count;
            } else {
                this._worldF32[instanceBase + instance.index * SC_INSTANCE_WORDS + 15] = 0;
            }
        }

        if (count > this._maxEmissive) {
            // reallocating marks everything dirty, for the next update
            this._allocateWorld(this._maxInstances, this._maxMaterials, nextPowerOfTwo(count, 64));
            this.instanceCount = 0;
            this.emissive[0] = 0;
            return;
        }

        this.emissiveCount = count;
        this.emissive[0] = count;
        const same = listed.length === this._emitters.length && listed.every((instance, i) => instance === this._emitters[i]);
        if (!same) {
            const kept = new Set(listed);
            for (const instance of this._emitters) {
                if (!kept.has(instance)) {
                    instance.power = 0;
                    this._goneEmitters.push(instance);
                }
            }
            this._emitters = listed;
            this.emissiveVersion++;
            this._lightTree.setEmitters(listed.map(instance => this._createEmitter(instance)));
            listed.forEach(instance => this._emissiveMoved.add(instance));
        }
        this._updateEmissive();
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
    _createEmitter({ meshInstance, mesh, material, openness }) {
        return {
            triangles: mesh.triangles,
            topology: mesh.topology,
            transform: meshInstance.node.getWorldTransform().data,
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
     * Sets how much of the light of the lamps leaves their surroundings.
     *
     * @param {Uint32Array} rays - For each emissive triangle, how many of its rays did.
     */
    setOpenness(rays) {
        this._emitters.forEach((instance, i) => {
            const { triangle, triangles } = this._lightTree.getRange(i);

            // few, but not none, may still leave when none of the rays did
            instance.openness = Float32Array.from(rays.subarray(triangle, triangle + triangles), n => (n + 0.5) / (SC_PROBE_RAYS + 0.5));
            this._emissiveMoved.add(instance);
        });
    }

    /**
     * How much the light of the lamps around a point changed since the last call.
     *
     * @param {Vec3} position - The point.
     * @param {{ change: number, total: number }} result - Receives the change, and the total, both added
     * to what it holds.
     */
    addLampChange(position, result) {
        const add = (instance) => {
            const { power, lastPower, meshInstance } = instance;

            // the light at the point, had the lamp been a few meters further
            const scale = 1 / (Math.PI * (position.distanceSq(meshInstance.aabb.center) + 100));
            result.change += Math.abs(power - lastPower) * scale;
            result.total += Math.max(power, lastPower) * scale;
            instance.lastPower = power;
        };
        this._emitters.forEach(add);
        this._goneEmitters.forEach(add);
        this._goneEmitters.length = 0;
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
            if (!all) {
                const { triangle, triangles, node, nodes } = tree.getRange(i);
                this._upload(triangleBase + triangle * SC_EMISSIVE_WORDS, triangles * SC_EMISSIVE_WORDS);
                this._upload(nodeBase + node * SC_LIGHT_NODE_WORDS, nodes * SC_LIGHT_NODE_WORDS);
            }
            this._upload(word, 1);
        });
        moved.clear();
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
