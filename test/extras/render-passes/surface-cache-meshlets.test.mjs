import { expect } from 'chai';

import { Mat4 } from '../../../src/core/math/mat4.js';
import { Quat } from '../../../src/core/math/quat.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { SurfaceCacheMeshlets } from '../../../src/extras/effects/surface-cache-gi/surface-cache-meshlets.js';
import { OBJECT_FLAG_HIDDEN } from '../../../src/scene/meshlet/constants.js';
import { MeshletCells } from '../../../src/scene/meshlet/meshlet-cells.js';
import { FETCH_PRIORITY_IDLE } from '../../../src/scene/meshlet/streaming/meshlet-fetch-scheduler.js';
import { encodeMeshletLighting } from '../../scene/meshlet/meshlet-lighting-fixture.mjs';

describe('SurfaceCacheMeshlets', function () {

    // a triangle of 1 x 1
    const triangle = (error, part = 0) => ({ positions: [0, 0, 0, 1, 0, 0, 0, 0, 1], indices: [0, 2, 1], colors: [0xffffffff], error, part });
    const small = encodeMeshletLighting([triangle(0.02), null]);

    /** @type {{ url: string, offset: number, length: number, options: object }[]} */
    let requests;

    // how many of the next requests fail
    let failures;

    // whether the requests wait until they are answered by hand
    let manual;

    /** @type {Map<string, Uint8Array>} */
    let files;

    const scheduler = {
        fetchRange(url, offset, length, options) {
            const request = { url, offset, length, options, answer: null };
            requests.push(request);
            const bytes = files.get(url).subarray(offset, offset + length);
            if (manual) {
                return new Promise((resolve) => {
                    // as the scheduler does when it gets to the request, unless that is on its way already
                    request.answer = (sent = false) => resolve(sent || options.stillWanted() ? bytes : null);
                });
            }
            return failures-- > 0 ? Promise.reject(new Error('offline')) : Promise.resolve(bytes);
        }
    };

    const createList = (count, primIndex, getPosition) => ({
        count,
        primIndex: Uint32Array.from({ length: count }, (_, i) => primIndex(i)),
        getMatrix: (i, matrix) => matrix.setTranslate(...getPosition(i)),
        getPosition
    });

    // an asset with its instances
    let uid = 0;
    const createAsset = ({ file, tableByteLength }, list, byteLength = file.length) => {
        const uri = `${uid++}_lighting.bin`;
        files.set(`https://host/${uri}`, file);
        return { manifest: {}, lighting: { uri, byteLength, tableByteLength, hash: 'abc' }, list };
    };

    // an asset of two primitives, of which one has a proxy, placed at x = 0, 1, 2 ... in its own space
    const createResource = count => createAsset(small, createList(count, i => i % 2, i => [i, 0, 0]));

    const device = {
        buffers: new Set(),
        _vram: { sb: 0 },
        createBufferImpl: () => ({ allocate() {}, destroy() {}, write() {} })
    };

    const createWorld = (placed) => {
        let base = 0;
        const spheres = [];
        const placements = placed.map(({ resource, roots, radius = () => 0.75 }) => {
            const placement = { resource, instances: resource.list, roots, instanceBase: base };
            base += roots.length * resource.list.count;
            for (const root of roots) {
                for (let i = 0; i < resource.list.count; i++) {
                    const position = new Vec3(...resource.list.getPosition(i));
                    if (root) root.transformPoint(position, position);
                    spheres.push([position.x, position.y, position.z, radius(i)]);
                }
            }
            return placement;
        });
        return {
            finalized: true,
            casterVersion: 0,
            placements,
            instanceFlags: new Uint32Array(base),
            streamInfo: placed.map(({ resource }) => ({ resource, baseUrl: 'https://host/', fetchOptions: null })),
            fetchScheduler: scheduler,
            cells: new MeshletCells(device, base, (i, out, offset) => out.set(spheres[i], offset))
        };
    };

    const settle = () => new Promise((resolve) => {
        setTimeout(resolve, 0);
    });

    const xs = instances => instances.map(instance => instance.transform.getTranslation(new Vec3()).x);

    let renderer;
    let meshlets;

    // what traces the instances, which here builds the hierarchies when told to
    let tracer;

    const patchSize = 0.25;
    const reach = 31 * patchSize;
    const camera = new Vec3();

    const update = (deadline = Infinity) => meshlets.update(tracer, camera, patchSize, reach, deadline);

    beforeEach(function () {
        requests = [];
        failures = 0;
        manual = false;
        files = new Map();
        camera.set(0, 0, 0);
        renderer = { meshletDirector: null };
        meshlets = new SurfaceCacheMeshlets(renderer);
        tracer = {
            ready: new Set(),
            prepared: [],
            replacing: false,
            isReady: proxy => tracer.ready.has(proxy),
            prepare: (proxies) => {
                tracer.prepared = proxies;
            },
            build: () => tracer.prepared.filter(proxy => proxy.loaded).forEach(proxy => tracer.ready.add(proxy))
        };
    });

    const place = async (...placed) => {
        const world = createWorld(placed);
        renderer.meshletDirector = { directors: [{ world }] };
        update();
        await settle();
        update();
        return world;
    };

    it('has nothing without meshlets', function () {
        update();
        expect(meshlets.instances).to.deep.equal([]);
        expect(meshlets.pending).to.equal(0);
    });

    it('lists the instances of an asset once its proxies are there', async function () {
        const resource = createResource(4);
        const world = createWorld([{ resource, roots: [new Mat4().setTranslate(10, 0, 0), null] }]);
        renderer.meshletDirector = { directors: [{ world }] };
        update();
        expect(meshlets.pending).to.equal(1);
        expect(meshlets.instances.length).to.equal(0);
        await settle();
        update();
        expect(meshlets.pending).to.equal(0);

        // the second primitive has no proxy
        expect(xs(meshlets.instances)).to.deep.equal([10, 12, 0, 2]);
        expect(requests.length).to.equal(1);
        expect(requests[0].url).to.equal(`https://host/${resource.lighting.uri}`);
        expect(requests[0].length).to.equal(small.file.length);
        expect(requests[0].options.cacheVersion).to.equal('abc');
        expect(meshlets.error).to.be.closeTo(0.02, 1e-6);
    });

    it('gives the instances a box and an error in world space', async function () {
        await place({ resource: createResource(1), roots: [new Mat4().setTRS(new Vec3(0, 5, 0), new Quat(), new Vec3(1, 1, -3))] });
        const [{ aabb, error }] = meshlets.instances;
        expect(error).to.be.closeTo(0.06, 1e-6);
        expect(aabb.getMin().z).to.be.closeTo(-3, 1e-3);
        expect(aabb.getMax().z).to.be.closeTo(0, 1e-3);
        expect(aabb.center.y).to.be.closeTo(5, 1e-3);
    });

    it('follows what moves and hides, and keeps the instances', async function () {
        const root = new Mat4();
        const world = await place({ resource: createResource(3), roots: [root] });
        const [first, second] = meshlets.instances;
        const version = first.version;

        // nothing changed
        meshlets.instances.length = 0;
        update();
        expect(meshlets.instances.length).to.equal(0);

        root.setTranslate(7, 0, 0);
        world.casterVersion++;
        update();
        expect(meshlets.instances).to.deep.equal([first, second]);
        expect(xs(meshlets.instances)).to.deep.equal([7, 9]);
        expect(first.version).to.equal(version + 1);

        world.instanceFlags[0] = OBJECT_FLAG_HIDDEN;
        world.casterVersion++;
        update();
        expect(meshlets.instances).to.deep.equal([second]);
        expect(first.version).to.equal(version + 1);

        world.instanceFlags[0] = 0;
        world.casterVersion++;
        update();
        expect(meshlets.instances).to.deep.equal([first, second]);
        expect(requests.length).to.equal(1);
    });

    it('keeps the instances of an asset when another one replaces the world', async function () {
        const resource = createResource(1);
        await place({ resource, roots: [null] });
        const [first] = meshlets.instances;
        await place({ resource, roots: [null] }, { resource: createResource(1), roots: [null] });
        expect(meshlets.instances.length).to.equal(2);
        expect(meshlets.instances[0]).to.equal(first);
        expect(requests.length).to.equal(2);
    });

    it('has the same proxies for an asset which comes back', async function () {
        const resource = createResource(1);
        await place({ resource, roots: [null] });
        const [{ proxy }] = meshlets.instances;
        renderer.meshletDirector = { directors: [] };
        update();
        expect(meshlets.instances.length).to.equal(0);
        expect(meshlets._runs.size).to.equal(0);

        await place({ resource, roots: [new Mat4().setTranslate(3, 0, 0)] });
        expect(meshlets.instances[0].proxy).to.equal(proxy);
        expect(xs(meshlets.instances)).to.deep.equal([3]);
        expect(requests.length).to.equal(1);
    });

    it('sends the requests again after a stop', async function () {
        const resource = createResource(1);
        renderer.meshletDirector = { directors: [{ world: createWorld([{ resource, roots: [null] }]) }] };
        update();
        meshlets.stop();
        update();
        expect(requests[0].options.stillWanted()).to.equal(false);
        expect(requests.length).to.equal(2);
        await settle();
        update();
        expect(meshlets.instances.length).to.equal(1);

        // what is loaded stays with the assets
        meshlets.stop();
        update();
        expect(meshlets.instances.length).to.equal(1);
        expect(requests.length).to.equal(2);
    });

    it('drops the requests when stopped', async function () {
        manual = true;
        await place({ resource: createResource(1), roots: [null] });
        meshlets.stop();
        requests[0].answer();
        await settle();
        expect(meshlets.pending).to.equal(0);
        expect(meshlets.instances.length).to.equal(0);

        update();
        expect(requests.length).to.equal(2);
        requests[1].answer();
        await settle();
        update();
        expect(meshlets.instances.length).to.equal(1);
    });

    it('ignores a load of before the asset left and came back', async function () {
        manual = true;
        const placed = { resource: createResource(1), roots: [new Mat4().setTranslate(10, 0, 0)] };
        await place(placed);
        renderer.meshletDirector = { directors: [] };
        update();
        await place(placed);
        expect(requests.length).to.equal(2);

        requests[0].answer();
        await settle();
        update();
        expect(meshlets.pending).to.equal(1);
        requests[1].answer();
        await settle();
        update();
        expect(xs(meshlets.instances)).to.deep.equal([10]);
        expect(requests.length).to.equal(2);
    });

    it('keeps the proxies it has when an earlier load still arrives', async function () {
        manual = true;
        const placed = { resource: createResource(1), roots: [null] };
        await place(placed);
        renderer.meshletDirector = { directors: [] };
        update();
        await place(placed);
        requests[1].answer();
        await settle();
        update();
        const [{ proxy }] = meshlets.instances;
        requests[0].answer(true);
        await settle();
        await place();
        await place(placed);
        expect(meshlets.instances[0].proxy).to.equal(proxy);
    });

    it('waits behind all the camera needs', async function () {
        await place({ resource: createResource(1), roots: [null] });
        expect(requests[0].options.priority).to.equal(FETCH_PRIORITY_IDLE);
    });

    it('leaves out assets without proxies', async function () {
        await place({ resource: { ...createResource(1), lighting: null }, roots: [null] }, { resource: createResource(1), roots: [null] });
        expect(meshlets.instances.length).to.equal(1);
        expect(meshlets.pending).to.equal(0);
    });

    it('requests a file again after a failure', async function () {
        this.timeout(5000);
        failures = 1;
        await place({ resource: createResource(1), roots: [null] });
        expect(meshlets.pending).to.equal(1);
        await new Promise((resolve) => {
            setTimeout(resolve, 1100);
        });
        update();
        expect(requests.length).to.equal(2);
        await settle();
        update();
        expect(meshlets.pending).to.equal(0);
        expect(meshlets.instances.length).to.equal(1);
    });

    // an asset whose file is too large to load as a whole. Each primitive has 100 instances in a row, one
    // after the other along x
    describe('in a large scene', function () {

        const COUNT = 20000;
        const MAX_PARTS = 16384;

        /** @type {ReturnType<typeof createAsset>} */
        let resource;

        beforeEach(function () {
            const primitives = Array.from({ length: COUNT / 100 }, () => [triangle(0.02), triangle(0.08), triangle(0.32)]);
            resource = createAsset(encodeMeshletLighting(primitives), createList(COUNT, i => Math.floor(i / 100), i => [i, 0, 0]), 2 ** 26);
            camera.set(10000, 0, 0);
        });

        // goes on until nothing is left to do
        const finish = async () => {
            for (let i = 0; i < 100; i++) {
                update();
                await settle(); // eslint-disable-line no-await-in-loop
                tracer.build();
                if (i > 2 && meshlets.pending === 0) return;
            }
            throw new Error('does not finish');
        };

        const distances = () => xs(meshlets.instances).map(x => Math.abs(x - camera.x));

        it('traces the instances which appear the largest', async function () {
            await place({ resource, roots: [null] });
            expect(meshlets.selected).to.equal(true);
            await finish();
            const { length } = meshlets.instances;
            expect(length).to.be.above(MAX_PARTS * 0.95);
            expect(length).to.be.at.most(MAX_PARTS);
            expect(new Set(xs(meshlets.instances)).size).to.equal(length);

            // none closer than the furthest is missing
            expect(Math.max(...distances()) * 2).to.be.at.most(length);
        });

        it('leaves out none which is closer than others', async function () {
            const { file, tableByteLength } = encodeMeshletLighting([triangle(0.02)]);
            const grid = createList(COUNT, () => 0, i => [(i % 160) * 10, 0, Math.floor(i / 160) * 10]);
            await place({ resource: createAsset({ file, tableByteLength }, grid, 2 ** 26), roots: [null] });
            const distance = (x, z) => Math.hypot(x - camera.x, z - camera.z);
            for (const [x, z] of [[300, 200], [1200, 900], [800, 1000]]) {
                camera.set(x, 0, z);
                await finish(); // eslint-disable-line no-await-in-loop
                const { instances } = meshlets;
                const furthest = Math.max(...instances.map(({ transform }) => distance(transform.data[12], transform.data[14])));
                let closer = 0;
                for (let i = 0; i < COUNT; i++) {
                    const [px, , pz] = grid.getPosition(i);
                    if (distance(px, pz) < furthest) closer++;
                }
                expect(instances.length).to.be.at.least(closer);
                expect(instances.length).to.be.within(MAX_PARTS * 0.95, MAX_PARTS);
            }
        });

        it('prefers a large instance far away to small ones', async function () {
            const landmark = createAsset(small, createList(1, () => 0, () => [40000, 0, 0]), 2 ** 26);
            await place({ resource, roots: [null] }, { resource: landmark, roots: [null], radius: () => 100 });
            await finish();
            expect(Math.max(...xs(meshlets.instances))).to.equal(40000);
        });

        it('counts the parts of an instance, and keeps them together', async function () {
            const cut = createAsset(
                encodeMeshletLighting([[triangle(0.02, 0), triangle(0.02, 1), triangle(0.02, 2)]]),
                createList(COUNT / 2, () => 0, i => [i, 0, 0]), 2 ** 26
            );
            camera.set(5000, 0, 0);
            await place({ resource: cut, roots: [null] });
            await finish();
            const { length } = meshlets.instances;
            expect(length).to.be.above(MAX_PARTS * 0.95);
            expect(length).to.be.at.most(MAX_PARTS);
            expect(length).to.equal(new Set(xs(meshlets.instances)).size * 3);
        });

        it('takes proxies as coarse as the patches are there', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const errors = new Map();
            for (const { proxy, transform } of meshlets.instances) {
                errors.set(Math.floor(transform.data[12] / 100), proxy.error);
            }

            // by the closest instance of each: 1, 101 and more units away
            expect(errors.get(100)).to.be.closeTo(0.02, 1e-6);
            expect(errors.get(99)).to.be.closeTo(0.02, 1e-6);
            expect(errors.get(101)).to.be.closeTo(0.32, 1e-6);
            expect(errors.get(50)).to.be.closeTo(0.32, 1e-6);

            // they are finer again close to the camera
            camera.set(10130, 0, 0);
            await finish();
            const { proxy } = meshlets.instances.find(({ transform }) => transform.data[12] === 10200);
            expect(proxy.error).to.be.closeTo(0.32, 1e-6);
            camera.set(10175, 0, 0);
            await finish();
            const closer = meshlets.instances.find(({ transform }) => transform.data[12] === 10200);
            expect(closer.proxy.error).to.be.closeTo(0.08, 1e-6);
        });

        it('takes finer proxies for enlarged instances', async function () {
            await place({ resource, roots: [new Mat4().setTRS(Vec3.ZERO, Quat.IDENTITY, new Vec3(1, 5, 1))] });
            await finish();

            // the error grows with the scale, so 101 units away the coarsest is too coarse
            const { proxy } = meshlets.instances.find(({ transform }) => transform.data[12] === 10110);
            expect(proxy.error).to.be.closeTo(0.08, 1e-6);
        });

        it('works within the time it has', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const expected = new Set(xs(meshlets.instances));

            meshlets.reset();
            let steps = 0;
            while (meshlets.instances.length === 0 && steps < 1000) {
                update(0);
                steps++;
            }
            expect(steps).to.be.above(10);
            expect(new Set(xs(meshlets.instances))).to.deep.equal(expected);
        });

        it('shows coarse proxies until those it needs are ready', async function () {
            manual = true;
            await place({ resource, roots: [null] });
            expect(requests[0].length).to.equal(resource.lighting.tableByteLength);
            requests[0].answer();
            await settle();
            update();
            update();
            expect(meshlets.instances.length).to.equal(0);

            // the coarsest are the first to be built
            expect(requests.length).to.equal(2);
            requests[1].answer();
            await settle();
            const coarse = tracer.prepared.filter(({ error }) => error > 0.3);
            expect(tracer.prepared.slice(0, 2)).to.deep.equal(coarse.slice(0, 2));
            coarse.forEach(proxy => tracer.ready.add(proxy));
            update();
            expect(meshlets.instances.length).to.be.above(MAX_PARTS * 0.5);
            expect(meshlets.pending).to.be.above(0);
            const near = () => meshlets.instances.find(({ transform }) => transform.data[12] === 10000);
            const before = near();
            expect(before.proxy.error).to.be.closeTo(0.32, 1e-6);

            manual = false;
            await finish();
            expect(near()).to.equal(before);
            expect(before.proxy.error).to.be.closeTo(0.02, 1e-6);
            expect(meshlets.instances.length).to.be.above(MAX_PARTS * 0.95);
        });

        it('loads only what it needs, with few requests', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const loaded = meshlets._loader.assets.get(resource).table;
            let fine = 0;
            for (let part = 0; part < loaded.partCount; part++) {
                if (loaded.getLevels(part)[0].loaded) fine++;
            }
            expect(fine).to.equal(2);
            expect(requests.length).to.be.at.most(4);
            expect(requests.every(({ options }) => options.priority === FETCH_PRIORITY_IDLE)).to.equal(true);
        });

        it('has at most two requests on their way', async function () {
            manual = true;
            await place({ resource, roots: [null] }, ...Array.from({ length: 5 }, () => ({ resource: createResource(1), roots: [null] })));
            expect(requests.length).to.equal(2);
        });

        it('follows the camera once it moved far enough', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const { version, instances } = meshlets;
            camera.set(10003.9, 0, 0);
            await finish();
            expect(meshlets.version).to.equal(version);

            camera.set(11000, 0, 0);
            await finish();
            expect(meshlets.version).to.be.above(version);
            expect(Math.max(...distances())).to.be.at.most(MAX_PARTS / 2 + 1);

            // those which stay are the same ones, and the others are let go of
            const kept = new Set(instances);
            expect(meshlets.instances.filter(instance => kept.has(instance)).length).to.be.above(MAX_PARTS * 0.8);
            const [[run]] = Array.from(meshlets._runs.values());
            expect(run.meshlets.size).to.equal(meshlets.instances.length);
        });

        it('waits for the rays to see the last change', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const { version } = meshlets;
            tracer.replacing = true;
            camera.set(11000, 0, 0);
            for (let i = 0; i < 5; i++) update();
            expect(meshlets.version).to.equal(version);
            tracer.replacing = false;
            await finish();
            expect(meshlets.version).to.be.above(version);
        });

        it('follows the camera while proxies of the last place never arrive', async function () {
            const buildCoarse = () => {
                tracer.prepared.filter(({ loaded, error }) => loaded && error > 0.3).forEach(proxy => tracer.ready.add(proxy));
            };
            const go = async () => {
                for (let i = 0; i < 20; i++) {
                    update();
                    await settle(); // eslint-disable-line no-await-in-loop
                    buildCoarse();
                }
            };
            await place({ resource, roots: [null] });
            await go();
            expect(meshlets.instances.length).to.be.above(0);
            expect(meshlets.pending).to.be.above(0);

            camera.set(2000, 0, 0);
            await go();
            expect(meshlets.pending).to.be.above(0);
            expect(Math.min(...distances())).to.be.at.most(1);
            expect(Math.max(...xs(meshlets.instances))).to.be.below(MAX_PARTS + 1000);
        });

        it('goes on when an asset is unloaded before its instances leave', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const { cells } = renderer.meshletDirector.directors[0].world;
            cells.sphereOf = () => {
                throw new Error('has no bounds any more');
            };
            Object.assign(resource, { manifest: null });
            camera.set(11000, 0, 0);
            for (let i = 0; i < 5; i++) update();
            update(0);
            expect(meshlets.instances.length).to.equal(0);
        });

        it('lets go of the instances of a selection which was dropped', async function () {
            await place({ resource, roots: [null] });
            await finish();
            const [[run]] = Array.from(meshlets._runs.values());
            const before = run.meshlets.size;
            for (let round = 1; round < 6; round++) {
                camera.set(10000 - round * 1500, 0, 0);
                update(0);
                for (let i = 0; i < 1000 && meshlets._work && run.meshlets.size <= before; i++) update(0);
                expect(run.meshlets.size).to.be.above(before);
                meshlets._work = null;
                meshlets._dirty = true;
            }
            await finish();
            expect(run.meshlets.size).to.equal(meshlets.instances.length);
        });

        const checkMoved = async (change, x) => {
            const root = new Mat4();
            const world = await place({ resource, roots: [root] });
            await finish();
            change(root);

            // the cells follow the entity. The camera is where none of the instances selected before are now
            world.cells = new MeshletCells(device, COUNT, (i, out, offset) => {
                const { x: px, y, z } = root.transformPoint(new Vec3(i, 0, 0));
                out.set([px, y, z, 0.75], offset);
            });
            world.casterVersion++;
            camera.set(x + 0.1, 0, 0);
            meshlets._selectedFrom.copy(camera);
            await finish();
            expect(Math.min(...distances())).to.be.at.most(0.51);
            expect(meshlets.instances.length).to.be.above(MAX_PARTS * 0.7);
        };

        it('selects again when an entity is turned in its place', async function () {
            await checkMoved(root => root.setFromEulerAngles(0, 180, 0), -500);
        });

        it('selects again when an entity is scaled in its place', async function () {
            await checkMoved(root => root.setScale(0.5, 1, 1), 500);
        });

        it('drops the lamps of assets which left once much is loaded', async function () {
            const lamps = Array.from({ length: 200 }, () => [{ ...triangle(0.02), emission: [0xffffffff], flags: 2 }]);
            const other = createAsset(encodeMeshletLighting(lamps), createList(COUNT, i => Math.floor(i / 100), i => [i, 0, 0]), 2 ** 26);
            await place({ resource: other, roots: [null] });
            await finish();
            const loader = meshlets._loader;
            const { table } = loader.assets.get(other);
            const countLoaded = () => Array.from({ length: table.partCount }, (_, i) => table.getLevels(i)[0]).filter(({ loaded }) => loaded).length;
            const count = countLoaded();
            expect(count).to.be.above(0);

            // as if a lot was loaded
            loader._loadedBytes += 2 ** 27;
            loader.request([]);
            expect(countLoaded()).to.equal(count);
            await place({ resource, roots: [null] });
            loader.request([]);
            expect(countLoaded()).to.equal(0);
        });

        it('leaves out hidden instances', async function () {
            const world = await place({ resource, roots: [null] });
            await finish();
            const { length } = meshlets.instances;
            for (let i = 9000; i < 11000; i++) world.instanceFlags[i] = OBJECT_FLAG_HIDDEN;
            world.casterVersion++;
            await finish();
            expect(Math.min(...distances())).to.be.at.least(1000);
            expect(meshlets.instances.length).to.be.closeTo(length, length * 0.05);
        });

        it('moves the instances with their entity', async function () {
            const root = new Mat4();
            const world = await place({ resource, roots: [root] });
            await finish();
            const [first] = meshlets.instances;
            const { version } = first;
            const x = first.transform.data[12];
            root.setTranslate(1, 0, 0);
            world.casterVersion++;
            update();
            expect(first.version).to.equal(version + 1);
            expect(first.transform.data[12]).to.equal(x + 1);
        });

        it('goes on when the world is replaced while it selects', async function () {
            await place({ resource, roots: [null] });
            update(0);
            update(0);
            expect(meshlets._work).to.not.equal(null);
            const other = createWorld([{ resource, roots: [null] }]);
            other.instanceFlags.fill(OBJECT_FLAG_HIDDEN, 0, 10001);
            renderer.meshletDirector = { directors: [{ world: other }] };
            await finish();
            expect(Math.min(...xs(meshlets.instances))).to.equal(10001);
        });

        it('requests proxies again after a failure', async function () {
            this.timeout(5000);
            await place({ resource, roots: [null] });
            failures = 1;
            update();
            await settle();
            const count = requests.length;
            update();
            expect(requests.length).to.equal(count);
            await new Promise((resolve) => {
                setTimeout(resolve, 1100);
            });
            await finish();
            expect(meshlets.instances.length).to.be.above(MAX_PARTS * 0.95);
        });

        it('becomes a small one when most of it leaves', async function () {
            await place({ resource, roots: [null] });
            await finish();
            await place({ resource: createResource(3), roots: [null] });
            expect(meshlets.selected).to.equal(false);
            expect(xs(meshlets.instances)).to.deep.equal([0, 2]);
            expect(meshlets.pending).to.equal(0);
        });
    });
});
