import { Debug } from '../../../core/debug.js';
import { Mat4 } from '../../../core/math/mat4.js';
import { Vec3 } from '../../../core/math/vec3.js';
import { BoundingBox } from '../../../core/shape/bounding-box.js';
import { MESHLET_CELL_SIZE, OBJECT_FLAG_HIDDEN } from '../../../scene/meshlet/constants.js';
import { SurfaceCacheProxyLoader } from './surface-cache-proxy-loader.js';

/**
 * @import { MeshletInstanceList } from '../../../scene/meshlet/meshlet-instance-list.js'
 * @import { MeshletLightingProxy, MeshletLightingTable } from '../../../scene/meshlet/meshlet-lighting.js'
 * @import { MeshletWorld } from '../../../scene/meshlet/meshlet-world.js'
 * @import { Renderer } from '../../../scene/renderer/renderer.js'
 * @import { ProxyAsset } from './surface-cache-proxy-loader.js'
 * @import { SurfaceCacheWorld } from './surface-cache-world.js'
 */

// The most parts of instances to trace, and the most triangles of their finest proxies. Scenes with more of either
// are traced as a selection around the camera
const MAX_PARTS = 16384;
const MAX_TRIANGLES = 2 ** 20;

// The most a proxy is off the surface, relative to the size of the patches there. It is what the rays leaving
// the patches can deal with, and what the patches do not resolve. The levels of most proxies are off by 2 cm times a
// power of four, which this just allows for patches of 25 cm times a power of two
const LEVEL_ERROR = 0.161;

// how far the camera moves before another selection, in patches of the finest cascade
const SELECT_DISTANCE = 16;

// The importances the selection tells apart: 64 for each time they double, up to that of what is around the camera
const IMPORTANCE_BINS = 1024;
const IMPORTANCE_STEPS = 64;

// how much more has to be ready for the rays to see it while others are still loading
const PROGRESS = 1.25;

const _matrix = new Mat4();
const _localBox = new BoundingBox();
const _box = new BoundingBox();
const _sphere = new Float32Array(4);
const _from = new Vec3();
const _to = new Vec3();
const _corner = new Vec3();

/**
 * An entity placing the instances of an asset.
 *
 * @typedef {object} MeshletRun
 * @property {MeshletInstanceList} list - The instances of the asset.
 * @property {ProxyAsset} asset - The proxies of the asset.
 * @property {MeshletWorld} world - The world which renders them.
 * @property {number} base - The index of the first instance in it.
 * @property {boolean} hidden - Whether that one is hidden.
 * @property {Mat4} root - The transform of the entity.
 * @property {Mat4} selectedRoot - The same when the instances to trace were last selected.
 * @property {Map<number, SurfaceCacheMeshlet[]>} meshlets - The parts of the instances which are traced.
 * @ignore
 */

/**
 * A part of a primitive which some of the selected instances have.
 *
 * @typedef {object} SelectedPart
 * @property {MeshletLightingProxy[]} levels - Its levels of detail.
 * @property {ProxyAsset} asset - The asset it belongs to.
 * @property {number} error - The most it can be off the surface, in its own space.
 * @property {number} distance - The distance of the closest instance.
 * @property {MeshletLightingProxy|null} wanted - The level to trace.
 * @property {MeshletLightingProxy|null} ready - The level which can be traced, until the wanted one is there.
 * @ignore
 */

/**
 * An instance of such a part.
 *
 * @typedef {object} SelectedInstance
 * @property {SurfaceCacheMeshlet} meshlet - What is traced of it.
 * @property {SelectedPart} part - The part.
 * @property {MeshletRun} run - The entity placing it.
 * @property {number} index - Its index in the instances of the asset.
 * @ignore
 */

/**
 * What to trace of a scene with too many instances for all of them.
 *
 * @typedef {object} MeshletSelection
 * @property {SelectedInstance[]} entries - The instances.
 * @property {SelectedPart[]} waiting - The parts whose level is not ready.
 * @property {number} count - The number of all parts.
 * @property {number} ready - How much of it is ready.
 * @property {number} shown - How much of it was when the rays last got to see it.
 * @property {boolean} complete - Whether they see all of it.
 * @ignore
 */

/**
 * @param {MeshletLightingProxy} proxy - A proxy.
 * @returns {BoundingBox} The box around it in its own space, until the next call.
 */
const getLocalBox = ({ box }) => {
    _localBox.center.set(box[0] + box[3], box[1] + box[4], box[2] + box[5]).mulScalar(0.5);
    _localBox.halfExtents.set(box[3] - box[0], box[4] - box[1], box[5] - box[2]).mulScalar(0.5);
    return _localBox;
};

/**
 * @param {number} radius - The radius of an instance.
 * @param {number} distance - Its distance.
 * @returns {number} How important it is, 0 to IMPORTANCE_BINS - 1.
 */
const getImportance = (radius, distance) => {
    if (distance <= radius) return IMPORTANCE_BINS - 1;
    return Math.max(Math.floor(Math.log2(radius / distance) * IMPORTANCE_STEPS) + IMPORTANCE_BINS - 1, 0);
};

/**
 * @param {MeshletRun[]} runs - Entities, in the order of their instances.
 * @param {number} instance - The index of an instance.
 * @returns {MeshletRun|null} The entity placing it, or null when that is none of them.
 */
const findRun = (runs, instance) => {
    let low = 0;
    let high = runs.length;
    while (low < high) {
        const middle = (low + high) >> 1;
        if (runs[middle].base <= instance) low = middle + 1;
        else high = middle;
    }
    const run = runs[low - 1];
    return run && instance < run.base + run.list.count ? run : null;
};

/**
 * @param {SelectedPart} part - A part.
 * @param {SurfaceCacheWorld} world - What traces it.
 * @returns {MeshletLightingProxy|null} The level which can be traced and is the closest to the wanted one. When
 * there are two, that is the coarser one, as the finer is not much better.
 */
const findReady = ({ levels, wanted }, world) => {
    const index = levels.indexOf(wanted);
    for (let i = index; i < levels.length; i++) {
        if (world.isReady(levels[i])) return levels[i];
    }
    for (let i = index - 1; i >= 0; i--) {
        if (world.isReady(levels[i])) return levels[i];
    }
    return null;
};

/**
 * An instance of a part of a meshlet primitive, as the rays see it.
 *
 * @ignore
 */
class SurfaceCacheMeshlet {
    /** The levels of detail, the finest first. @type {MeshletLightingProxy[]} */
    levels;

    /** The one the rays are to see. @type {MeshletLightingProxy} */
    proxy;

    /** Its transform to world space. */
    transform = new Mat4();

    /** The largest scale of that. */
    scale = 1;

    /** Increases when the transform changes. */
    version = 0;

    /** @private */
    _aabb = new BoundingBox();

    /** @private */
    _aabbVersion = 0;

    /** @param {MeshletLightingProxy[]} levels - The levels of detail, the finest first. */
    constructor(levels) {
        this.levels = levels;
        this.proxy = levels[0];
    }

    /**
     * @param {Mat4} root - The transform of the entity.
     * @param {Mat4} local - The transform of the instance in it.
     */
    setTransform(root, local) {
        this.transform.mul2(root, local);
        this.version++;
        const m = this.transform.data;
        this.scale = Math.sqrt(Math.max(
            m[0] * m[0] + m[1] * m[1] + m[2] * m[2],
            m[4] * m[4] + m[5] * m[5] + m[6] * m[6],
            m[8] * m[8] + m[9] * m[9] + m[10] * m[10]
        ));
    }

    /**
     * How far its finest triangles are off the surface, in world space.
     *
     * @type {number}
     */
    get error() {
        return this.levels[0].error * this.scale;
    }

    /**
     * The box around it in world space.
     *
     * @type {BoundingBox}
     */
    get aabb() {
        if (this._aabbVersion !== this.version) {
            this._aabbVersion = this.version;
            this._aabb.setFromTransformedAabb(getLocalBox(this.levels[0]), this.transform);
        }
        return this._aabb;
    }
}

/**
 * The meshlets of the scene as the rays of the surface cache see them.
 *
 * What the camera renders of them is up to the GPU, from pages which stream, and in many more triangles
 * than light needs. So the rays trace the lighting proxies baked next to them instead, and rendering them
 * is left alone. Assets without do not block or bounce light.
 *
 * Small scenes are traced with all of their instances. Of large ones, those are selected which appear the largest
 * from the camera, wherever it looks, with proxies as coarse as the patches of the cache are there. The
 * selection follows the camera, a few steps behind, and only what it needs of the proxies is loaded.
 *
 * @ignore
 */
class SurfaceCacheMeshlets {
    /** The instances to trace. @type {SurfaceCacheMeshlet[]} */
    instances = [];

    /** Increases when those change, or their proxies. */
    version = 0;

    /** Whether they are a selection around the camera. */
    selected = false;

    /** How far the triangles next to the camera can be off the surface, in world space. */
    error = 0;

    /** The renderer, which owns the meshlets. @type {Renderer} */
    renderer;

    /** @private */
    _loader = new SurfaceCacheProxyLoader();

    /** What had arrived when the instances were listed, and the tables of it. @private */
    _loaderVersion = 0;

    /** @private */
    _tableVersion = 0;

    /** The worlds the instances were listed for, and their versions. @type {{ world: MeshletWorld|null, version: number }[]} @private */
    _worlds = [];

    /** The entities placing each list of instances. @type {Map<MeshletInstanceList, MeshletRun[]>} @private */
    _runs = new Map();

    /** The number of parts each list places, and the table that is by. @type {WeakMap<MeshletInstanceList, { table: MeshletLightingTable|null, count: number }>} @private */
    _partCounts = new WeakMap();

    /** The boxes around the instances of lists, in the space of their entity, once one of those moved. @type {WeakMap<MeshletInstanceList, BoundingBox>} @private */
    _bounds = new WeakMap();

    /** Whether the instances to trace are to be found again. @private */
    _dirty = true;

    /** Whether some may have moved or be hidden since that was last looked into, in a large scene. @private */
    _changed = false;

    /** The number of proxies a small scene waits for. @private */
    _waiting = 0;

    /** The next selection, while it is being made. @type {Generator<void, MeshletSelection>|null} @private */
    _work = null;

    /** The last one. @type {MeshletSelection|null} @private */
    _selection = null;

    /** The instances of the last one the rays got to see. @type {SelectedInstance[]} @private */
    _shown = [];

    /** Where the camera was for the last one, and how far its finest cascade reached. @private */
    _selectedFrom = new Vec3();

    /** @private */
    _selectedReach = 0;

    /** How far the finest triangles of its instances are off the surface, in world space. @private */
    _selectedError = 0;

    /** @param {Renderer} renderer - The renderer, which owns the meshlets. */
    constructor(renderer) {
        this.renderer = renderer;
    }

    /**
     * The number of assets and proxies which are loading, and of selections being made.
     *
     * @type {number}
     */
    get pending() {
        const { _loader: loader, _selection: selection } = this;
        if (!this.selected) return loader.pending + this._waiting;
        return loader.pending + (selection?.waiting.length ?? 0) + (this._work || this._dirty || !selection?.complete ? 1 : 0);
    }

    /**
     * Forgets the instances, and lists them again at the next update.
     */
    reset() {
        this._worlds.length = 0;
        this._runs.clear();
        this._work = null;
        this._selection = null;
        this._shown.length = 0;
        this.instances = [];
        this.version++;
        this._dirty = true;
    }

    /**
     * Lets go of the scene, until the next update. What is loaded stays with the assets.
     */
    stop() {
        this.reset();
        this._loader.setAssets(new Map());
        this._loader.request([]);
    }

    /**
     * Follows the meshlets of the scene. Unless something was added, moved or hidden, or the camera moves
     * through a large scene, this does next to nothing: the streaming of the meshlets does not matter to the
     * proxies.
     *
     * @param {SurfaceCacheWorld} world - What traces the instances.
     * @param {Vec3} position - The position of the camera.
     * @param {number} patchSize - The size of the patches of the finest cascade.
     * @param {number} reach - How far that reaches from the camera along each axis.
     * @param {number} deadline - The time to stop working at, as given by performance.now.
     */
    update(world, position, patchSize, reach, deadline) {
        const { _loader: loader } = this;
        const changed = this._follow();
        this._changed ||= changed;
        const arrived = this._loaderVersion !== loader.version;
        this._loaderVersion = loader.version;
        if (this.selected) {
            this._updateSelection(world, position, patchSize, reach, deadline);
        } else {
            if (this._dirty) this._requestAll(world);
            if (this._dirty || changed || arrived) this._listAll(world);
            this._dirty = false;
        }
        loader.update();
    }

    /**
     * Finds out what changed in the scene.
     *
     * @returns {boolean} Whether instances may have moved or be hidden.
     * @private
     */
    _follow() {
        // the worlds are replaced as assets come and go, and a new one starts over with its version
        const directors = this.renderer.meshletDirector?.directors ?? [];
        const { _worlds: worlds, _loader: loader } = this;
        let replaced = worlds.length !== directors.length;
        let changed = false;
        worlds.length = directors.length;
        for (let i = 0; i < directors.length; i++) {
            const world = directors[i].world?.finalized ? directors[i].world : null;
            const version = world?.casterVersion ?? 0;
            const last = worlds[i];
            if (!last || last.world !== world) replaced = true;
            if (last?.version !== version) changed = true;
            if (replaced || changed) worlds[i] = { world, version };
        }
        if (this._tableVersion !== loader.tableVersion) {
            this._tableVersion = loader.tableVersion;
            replaced = true;
        }
        for (const { manifest } of loader.assets.keys()) {
            // unloaded, which the world finds out later. Its instances have no bounds any more
            if (!manifest) replaced = true;
        }
        if (replaced) {
            // a selection being made goes through the instances of the worlds
            this._work = null;
            this._dirty = true;
        }
        if (replaced || changed) this._listRuns();
        return replaced || changed;
    }

    /**
     * Brings the entities up to date with the scene.
     *
     * @private
     */
    _listRuns() {
        const placed = [];
        const resources = new Map();
        for (const { world } of this._worlds) {
            for (const placement of world?.placements ?? []) {
                // an asset can be unloaded before the world lets go of it
                const { resource } = placement;
                if (!resource.manifest) continue;
                if (!resource.lighting) {
                    Debug.warnOnce('SurfaceCacheGiEffect: meshlets without baked lighting proxies (MAG_meshlets_lighting) do not block or bounce light.');
                    continue;
                }
                resources.set(resource, world);
                placed.push({ world, placement });
            }
        }
        this._loader.setAssets(resources);

        const { assets } = this._loader;
        const { _runs: previous } = this;
        const runs = new Map();
        let parts = 0;
        for (const { world, placement } of placed) {
            const { resource, instances: list, roots, instanceBase } = placement;
            const asset = assets.get(resource);

            // more than one placement can share a list
            const ofList = runs.get(list) ?? [];
            runs.set(list, ofList);
            for (let i = 0; i < roots.length; i++) {
                const root = roots[i] ?? Mat4.IDENTITY;
                const base = instanceBase + i * list.count;
                const hidden = list.count > 0 && (world.instanceFlags[base] & OBJECT_FLAG_HIDDEN) !== 0;
                let run = previous.get(list)?.[ofList.length];
                if (!run) {
                    run = { list, asset, world, base, hidden, root: root.clone(), selectedRoot: root.clone(), meshlets: new Map() };
                }
                ofList.push(run);
                run.asset = asset;
                run.world = world;
                run.base = base;
                if (run.hidden !== hidden) {
                    run.hidden = hidden;
                    this._dirty = true;
                }
                if (!run.root.equals(root)) {
                    run.root.copy(root);
                    for (const [index, meshlets] of run.meshlets) {
                        list.getMatrix(index, _matrix);
                        meshlets.forEach(meshlet => meshlet.setTransform(root, _matrix));
                    }
                }
            }
            parts += roots.length * this._countParts(list, asset.table);
        }
        this._runs = runs;

        let triangles = 0;
        for (const { table } of assets.values()) triangles += table?.triangleCount ?? 0;
        const selected = parts > MAX_PARTS || triangles > MAX_TRIANGLES;
        if (this.selected !== selected) {
            this.selected = selected;
            this._selection = null;
            this._shown.length = 0;
            this._dirty = true;
        }
    }

    /**
     * @param {MeshletInstanceList} list - The instances of an asset.
     * @param {MeshletLightingTable|null} table - The table of its proxies, once loaded.
     * @returns {number} The number of parts they have.
     * @private
     */
    _countParts(list, table) {
        let parts = this._partCounts.get(list);
        if (parts?.table !== table) {
            parts = { table, count: list.count };
            if (table) {
                parts.count = list.primIndex.reduce((sum, primitive) => sum + table.getPartCount(primitive), 0);
            }
            this._partCounts.set(list, parts);
        }
        return parts.count;
    }

    /**
     * @param {MeshletRun} run - An entity, of which the table of the asset is loaded.
     * @param {number} index - The index of one of its instances.
     * @returns {SurfaceCacheMeshlet[]} The parts of that. They are the same ones until the instance is let go of,
     * as the hierarchies refer to them.
     * @private
     */
    _getMeshlets(run, index) {
        let meshlets = run.meshlets.get(index);
        if (!meshlets) {
            const { list, asset: { table }, root } = run;
            const primitive = list.primIndex[index];
            const first = table.getFirstPart(primitive);
            list.getMatrix(index, _matrix);
            meshlets = Array.from({ length: table.getPartCount(primitive) }, (_, part) => {
                const meshlet = new SurfaceCacheMeshlet(table.getLevels(first + part));
                meshlet.setTransform(root, _matrix);
                return meshlet;
            });
            run.meshlets.set(index, meshlets);
        }
        return meshlets;
    }

    /**
     * Requests the finest proxies of all parts.
     *
     * @param {SurfaceCacheWorld} world - What traces the instances.
     * @private
     */
    _requestAll(world) {
        const queue = [];
        for (const asset of this._loader.assets.values()) {
            for (let part = 0; part < (asset.table?.partCount ?? 0); part++) {
                queue.push({ proxy: asset.table.getLevels(part)[0], asset });
            }
        }
        this._loader.request(queue);
        world.prepare([]);
    }

    /**
     * Lists all instances.
     *
     * @param {SurfaceCacheWorld} world - What traces them.
     * @private
     */
    _listAll(world) {
        const instances = [];
        const missing = new Set();
        const isThere = proxy => proxy.loaded || world.isReady(proxy);
        let changed = false;
        this.error = 0;
        for (const runs of this._runs.values()) {
            for (const run of runs) {
                const { list, asset: { table }, world: { instanceFlags }, base } = run;
                if (!table) continue;
                for (let i = 0; i < list.count; i++) {
                    if (table.getPartCount(list.primIndex[i]) === 0) continue;
                    for (const meshlet of this._getMeshlets(run, i)) {
                        const { levels } = meshlet;
                        const proxy = levels.find(isThere);
                        if (proxy !== levels[0]) missing.add(levels);
                        if (!proxy || instanceFlags[base + i] & OBJECT_FLAG_HIDDEN) continue;
                        changed ||= proxy !== meshlet.proxy || meshlet !== this.instances[instances.length];
                        meshlet.proxy = proxy;
                        instances.push(meshlet);
                        this.error = Math.max(this.error, meshlet.error);
                    }
                }
            }
        }
        this._waiting = missing.size;
        if (changed || instances.length !== this.instances.length) {
            this.instances = instances;
            this.version++;
        }
    }

    /**
     * Has the selection follow the camera, and the rays see it as it loads.
     *
     * @param {SurfaceCacheWorld} world - What traces the instances.
     * @param {Vec3} position - The position of the camera.
     * @param {number} patchSize - The size of the patches of the finest cascade.
     * @param {number} reach - How far that reaches from the camera along each axis.
     * @param {number} deadline - The time to stop working at.
     * @private
     */
    _updateSelection(world, position, patchSize, reach, deadline) {
        if (this._work) {
            do {
                const { done, value } = this._work.next();
                if (done) {
                    this._work = null;
                    this._selection = value;
                }
            } while (this._work && performance.now() < deadline);
            if (this._work) return;
        }

        const { _selection: selection } = this;
        if (selection) this._updateReady(selection, world);

        // the rays see one change after the other
        if (world.replacing) return;
        const next = this._isOutdated(position, patchSize, reach);
        if (selection && !selection.complete) {
            // Each is seen once when anything of it is ready, however fast the camera moves on. What else loads of
            // it is seen with the next one, which does not wait for that
            const { waiting, ready, shown } = selection;
            const isProgress = waiting.length === 0 || ready >= Math.max(shown * PROGRESS, 1);
            if (isProgress && (shown === 0 || !next)) {
                this._show(selection);
                return;
            }
        }
        if (next) {
            this._dirty = false;
            this._selection = null;
            this._selectedFrom.copy(position);
            this._selectedReach = reach;
            for (const runs of this._runs.values()) {
                for (const run of runs) run.selectedRoot.copy(run.root);
            }
            this._work = this._createSelection(world, position.clone(), patchSize, reach);
        }
    }

    /**
     * @param {Vec3} position - The position of the camera.
     * @param {number} patchSize - The size of the patches of the finest cascade.
     * @param {number} reach - How far that reaches from the camera along each axis.
     * @returns {boolean} Whether it is time for another selection.
     * @private
     */
    _isOutdated(position, patchSize, reach) {
        if (this._loader.starting) return false;
        const distance = patchSize * SELECT_DISTANCE;
        if (this._dirty || this._selectedReach !== reach || this._selectedFrom.distance(position) > distance) return true;
        if (!this._changed) return false;
        this._changed = false;

        // Whether any other instances are hidden or not is found out with the next selection. That can have to wait
        this._dirty = Array.from(this._runs.values()).some(runs => runs.some(run => this._hasMoved(run, distance))) ||
            this._shown.some(({ run, index }) => (run.world.instanceFlags[run.base + index] & OBJECT_FLAG_HIDDEN) !== 0);
        return this._dirty;
    }

    /**
     * @param {MeshletRun} run - An entity.
     * @param {number} distance - A distance.
     * @returns {boolean} Whether some of its instances may have moved further than that since the last selection.
     * @private
     */
    _hasMoved({ list, asset: { table }, root, selectedRoot }, distance) {
        if (!table || root.equals(selectedRoot)) return false;
        const { center, halfExtents } = this._getBounds(list, table);

        // nothing in a box moves further than its corners do
        for (let i = 0; i < 8; i++) {
            _corner.set(
                center.x + (i & 1 ? halfExtents.x : -halfExtents.x),
                center.y + (i & 2 ? halfExtents.y : -halfExtents.y),
                center.z + (i & 4 ? halfExtents.z : -halfExtents.z)
            );
            root.transformPoint(_corner, _from);
            selectedRoot.transformPoint(_corner, _to);
            if (_from.distance(_to) > distance) return true;
        }
        return false;
    }

    /**
     * @param {MeshletInstanceList} list - The instances of an asset.
     * @param {MeshletLightingTable} table - The table of its proxies.
     * @returns {BoundingBox} The box around them, in the space of the entity.
     * @private
     */
    _getBounds(list, table) {
        let bounds = this._bounds.get(list);
        if (!bounds) {
            for (let i = 0; i < list.count; i++) {
                const primitive = list.primIndex[i];
                const first = table.getFirstPart(primitive);
                const count = table.getPartCount(primitive);
                if (count > 0) list.getMatrix(i, _matrix);
                for (let part = first; part < first + count; part++) {
                    _box.setFromTransformedAabb(getLocalBox(table.getLevels(part)[0]), _matrix);
                    if (bounds) bounds.add(_box);
                    else bounds = _box.clone();
                }
            }
            bounds ??= new BoundingBox();
            this._bounds.set(list, bounds);
        }
        return bounds;
    }

    /**
     * Selects the instances which appear the largest from the camera, and the level of detail of each part of them.
     *
     * @param {SurfaceCacheWorld} world - What traces them.
     * @param {Vec3} position - The position of the camera.
     * @param {number} patchSize - The size of the patches of the finest cascade.
     * @param {number} reach - How far that reaches from the camera along each axis.
     * @yields {void}
     * @returns {Generator<void, MeshletSelection>} The work.
     * @private
     */
    *_createSelection(world, position, patchSize, reach) {
        const { x, y, z } = position;

        // an earlier one can have been dropped before the rays saw it
        this._letGo();
        yield;

        // The instances of at least the lowest importance which leaves room for all of them. That rises on the way,
        // which starts at the largest instances, so most of the others are skipped by the cells they are in
        const counts = new Uint32Array(IMPORTANCE_BINS);
        let total = 0;
        let lowest = 0;
        const foundRuns = [];
        const foundIndices = [];
        const foundBins = [];
        for (const { world: { cells, instanceFlags }, runs } of this._listPlaced()) {
            const { spheres, maxRadii, instanceOrder, cellCount } = cells;
            let run = null;
            for (let cell = cellCount - 1; cell >= 0; cell--) {
                if (cell % 16 === 0) yield;
                const s = cell * 4;
                const distance = Math.hypot(spheres[s] - x, spheres[s + 1] - y, spheres[s + 2] - z) - spheres[s + 3];
                if (getImportance(maxRadii[cell], distance) < lowest) continue;

                const end = Math.min((cell + 1) * MESHLET_CELL_SIZE, instanceOrder.length);
                for (let p = cell * MESHLET_CELL_SIZE; p < end; p++) {
                    const instance = instanceOrder[p];
                    if (instanceFlags[instance] & OBJECT_FLAG_HIDDEN) continue;
                    if (!run || instance < run.base || instance >= run.base + run.list.count) {
                        run = findRun(runs, instance);
                        if (!run) continue;
                    }
                    const index = instance - run.base;
                    const parts = run.asset.table.getPartCount(run.list.primIndex[index]);
                    if (parts === 0) continue;

                    cells.sphereOf(instance, _sphere, 0);
                    const bin = getImportance(_sphere[3], Math.hypot(_sphere[0] - x, _sphere[1] - y, _sphere[2] - z));
                    if (bin < lowest) continue;
                    foundRuns.push(run);
                    foundIndices.push(index);
                    foundBins.push(bin);
                    counts[bin] += parts;
                    total += parts;
                    while (total > MAX_PARTS && lowest < IMPORTANCE_BINS - 1) {
                        total -= counts[lowest++];
                    }
                }
            }
        }

        // how much detail each part needs, by the closest instance
        const entries = [];
        const parts = new Map();
        this._selectedError = Infinity;
        for (let i = 0; i < foundBins.length && entries.length < MAX_PARTS; i++) {
            if (i % 1024 === 0) yield;
            if (foundBins[i] < lowest) continue;
            const run = foundRuns[i];
            const index = foundIndices[i];
            for (const meshlet of this._getMeshlets(run, index)) {
                const { levels, scale, aabb: { center, halfExtents } } = meshlet;
                let part = parts.get(levels);
                if (!part) {
                    part = { levels, asset: run.asset, error: Infinity, distance: Infinity, wanted: null, ready: null };
                    parts.set(levels, part);
                }
                const distance = Math.max(
                    Math.abs(center.x - x) - halfExtents.x,
                    Math.abs(center.y - y) - halfExtents.y,
                    Math.abs(center.z - z) - halfExtents.z,
                    0
                );
                const cascade = Math.max(Math.ceil(Math.log2(distance / reach)), 0);
                part.distance = Math.min(part.distance, distance);
                part.error = Math.min(part.error, LEVEL_ERROR * patchSize * 2 ** cascade / scale);
                this._selectedError = Math.min(this._selectedError, meshlet.error);
                entries.push({ meshlet, part, run, index });
            }
        }
        yield;
        const waiting = Array.from(parts.values()).sort((a, b) => a.distance - b.distance);
        yield;

        // First something for each part, also for those far away, then what it needs. When the camera never stops, the
        // parts it comes to would otherwise wait behind better ones for those it is about to leave
        const first = [];
        const queue = [];
        const kept = [];
        for (const part of waiting) {
            const { levels, asset } = part;
            [part.wanted] = levels;
            for (const level of levels) {
                if (level.error <= part.error) part.wanted = level;
            }
            part.ready = findReady(part, world);
            const coarsest = levels[levels.length - 1];
            if (!part.ready) first.push({ proxy: coarsest, asset });
            if (part.ready && part.ready !== part.wanted) kept.push(part.ready);
            if (part.ready || coarsest !== part.wanted) queue.push({ proxy: part.wanted, asset });
        }
        const requests = first.concat(queue);
        world.prepare(requests.map(({ proxy }) => proxy).concat(kept));
        yield;
        this._loader.request(requests);
        return { entries, waiting, count: waiting.length, ready: 0, shown: 0, complete: false };
    }

    /**
     * @returns {{ world: MeshletWorld, runs: MeshletRun[] }[]} The worlds, each with the entities in it whose proxies
     * are known, in the order of their instances.
     * @private
     */
    _listPlaced() {
        const all = Array.from(this._runs.values()).flat().filter(run => run.asset.table && run.list.count > 0);
        return this._worlds.filter(({ world }) => world).map(({ world }) => ({
            world,
            runs: all.filter(run => run.world === world).sort((a, b) => a.base - b.base)
        }));
    }

    /**
     * Finds out what of a selection is ready since the last time.
     *
     * @param {MeshletSelection} selection - The selection.
     * @param {SurfaceCacheWorld} world - What traces the instances.
     * @private
     */
    _updateReady(selection, world) {
        if (selection.waiting.length === 0) return;
        let standIns = 0;
        selection.waiting = selection.waiting.filter((part) => {
            part.ready = findReady(part, world);
            if (part.ready === part.wanted) return false;
            if (part.ready) standIns++;
            return true;
        });

        // those with their level count twice, so that also the change from a coarser one is progress
        selection.ready = (selection.count - selection.waiting.length) * 2 + standIns;
    }

    /**
     * Lists what is ready of a selection.
     *
     * @param {MeshletSelection} selection - The selection.
     * @private
     */
    _show(selection) {
        const { entries } = selection;
        const instances = [];
        for (const { meshlet, part } of entries) {
            if (!part.ready) continue;
            meshlet.proxy = part.ready;
            instances.push(meshlet);
        }
        this.instances = instances;
        this.error = this._selectedError;
        this.version++;
        selection.shown = selection.ready;
        selection.complete = selection.waiting.length === 0;

        if (this._shown !== entries) {
            this._shown = entries;
            this._letGo();
        }
    }

    /**
     * Lets go of the instances which are not in the selection the rays last got to see.
     *
     * @private
     */
    _letGo() {
        // when the scene has just become a large one, they see all instances of the small one
        const kept = new Set(this.instances);
        for (const { meshlet } of this._shown) kept.add(meshlet);
        for (const runs of this._runs.values()) {
            for (const { meshlets } of runs) {
                for (const [index, parts] of meshlets) {
                    if (!parts.some(meshlet => kept.has(meshlet))) meshlets.delete(index);
                }
            }
        }
    }
}

export { SurfaceCacheMeshlet, SurfaceCacheMeshlets };
