import { expect } from 'chai';

import { Color } from '../../../src/core/math/color.js';
import { Mat4 } from '../../../src/core/math/mat4.js';
import { Quat } from '../../../src/core/math/quat.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import {
    SC_CHANGE_SURFACE, SC_EMPTY, SC_INSTANCE_WORDS, SC_LEAF, SC_LEAF_WORDS, SC_NODE_WORDS, SC_TRIANGLE_WORDS
} from '../../../src/extras/effects/surface-cache-gi/constants.js';
import { SurfaceCacheMeshlet } from '../../../src/extras/effects/surface-cache-gi/surface-cache-meshlets.js';
import { SurfaceCacheWorld } from '../../../src/extras/effects/surface-cache-gi/surface-cache-world.js';
import { NullGraphicsDevice } from '../../../src/platform/graphics/null/null-graphics-device.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { GraphNode } from '../../../src/scene/graph-node.js';
import { StandardMaterial } from '../../../src/scene/materials/standard-material.js';
import { MeshInstance } from '../../../src/scene/mesh-instance.js';
import { Mesh } from '../../../src/scene/mesh.js';
import { MeshletLightingTable } from '../../../src/scene/meshlet/meshlet-lighting.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';
import { encodeMeshletLighting } from '../../scene/meshlet/meshlet-lighting-fixture.mjs';

// The world is written to buffers in the memory of the CPU, and traced there the way the shaders do
describe('SurfaceCacheWorld', function () {
    this.timeout(20000);

    // a repeatable pseudorandom sequence
    let seed = 1;
    const random = () => {
        seed = (seed * 16807) % 2147483647;
        return seed / 2147483647;
    };
    const between = (min, max) => min + random() * (max - min);

    // What is written arrives before the commands of the frame, of which the copies are
    let commands;

    class Buffer {
        allocate(device, size) {
            this.buffer = new Uint32Array(size / 4);
        }

        destroy() {
            this.buffer = null;
        }

        write(device, offset, data, dataOffset = 0, size = data.length - dataOffset) {
            const words = new Uint32Array(data.buffer, data.byteOffset + dataOffset * 4, size);
            this.buffer.set(words, offset / 4);
        }
    }

    /** @type {SurfaceCacheWorld} */
    let world;

    /** @type {{ instances: SurfaceCacheMeshlet[], version: number, selected: boolean }} */
    let meshlets;

    /** @type {MeshInstance[]} */
    let meshInstances;

    /** @type {NullGraphicsDevice} */
    let device;

    const createWorld = () => {
        world = new SurfaceCacheWorld(device);

        // with little room, for it to be used up
        world._resize(world._sceneWords, 2 ** 13);
        world._upload(0, world._sceneWords);
    };

    beforeEach(function () {
        jsdomSetup();
        seed = 1;
        commands = [];
        device = new NullGraphicsDevice(document.createElement('canvas'));
        device.supportsCompute = true;
        device.createBufferImpl = () => new Buffer();
        device.getCommandEncoder = () => ({
            copyBufferToBuffer: (source, from, target, to, size) => {
                commands.push(() => target.set(source.subarray(from / 4, (from + size) / 4), to / 4));
            }
        });
        device.createComputeImpl = () => ({ destroy: () => {}, updateBindGroup: () => {}, setupDispatch: () => {} });
        createWorld();
        meshlets = { instances: [], version: 0, selected: false };
        meshInstances = [];
    });

    afterEach(function () {
        world.destroy();
        jsdomTeardown();
    });

    // the levels of a part, of triangles spread over a box of 2 x 2 x 2
    const createLevels = (...counts) => {
        const { file } = encodeMeshletLighting([counts.map((count, i) => {
            const positions = [];
            for (let t = 0; t < count; t++) {
                const center = [between(-0.8, 0.8), between(-0.8, 0.8), between(-0.8, 0.8)];
                for (let k = 0; k < 9; k++) positions.push(center[k % 3] + between(-0.2, 0.2));
            }
            return { positions, indices: positions.slice(0, count * 3).map((_, j) => j), colors: Array(count).fill(0xffffffff), error: 0.02 * 4 ** i };
        })]);
        const levels = new MeshletLightingTable(file).getLevels(0);
        levels.forEach(level => level.load(file, 0));
        return levels;
    };

    const place = (meshlet, spread) => {
        const position = new Vec3(between(-spread, spread), between(-spread, spread), between(-spread, spread));
        const rotation = new Quat().setFromEulerAngles(between(0, 360), between(0, 360), between(0, 360));
        meshlet.setTransform(new Mat4().setTRS(position, rotation, new Vec3(between(0.5, 2), between(0.5, 2), between(-2, -0.5))), Mat4.IDENTITY);
        return meshlet;
    };

    const add = (levels, spread = 10) => {
        meshlets.instances.push(place(new SurfaceCacheMeshlet(levels), spread));
        meshlets.version++;
    };

    // a frame, without any time to work beyond what is always done unless told otherwise
    const update = (deadline = 0) => {
        world.update(meshInstances, meshlets, deadline);
        commands.forEach(command => command());
        commands.length = 0;
    };

    const finish = () => {
        for (let i = 0; i < 5000; i++) {
            update();
            if (world.pending === 0 && !world.replacing) return i + 1;
        }
        throw new Error('does not finish');
    };

    const intersect = (origin, direction, read, o, tMax) => {
        const e1 = read(o + 4);
        const e2 = read(o + 8);
        const h = new Vec3().cross(direction, e2);
        const det = e1.dot(h);
        const s = new Vec3().sub2(origin, read(o));
        const q = new Vec3().cross(s, e1);
        const u = s.dot(h) / det;
        const v = direction.dot(q) / det;
        const t = e2.dot(q) / det;
        return det !== 0 && u >= 0 && v >= 0 && u + v <= 1 && t > 0 && t < tMax ? t : tMax;
    };

    // the closest hit according to the buffer
    const trace = (origin, direction) => {
        const u32 = world._worldBuffer.impl.buffer;
        const f32 = new Float32Array(u32.buffer);
        const u8 = new Uint8Array(u32.buffer);
        const read = o => new Vec3(f32[o], f32[o + 1], f32[o + 2]);
        let best = Infinity;
        let index = -1;
        const visit = (ref, nodeBase, rayOrigin, rayDirection, enter) => {
            if (ref === SC_EMPTY) return;
            if (ref & SC_LEAF) {
                enter(ref & 0x0fffffff, (ref >>> 28 & 7) + 1);
                return;
            }
            const o = nodeBase * 4 + ref * SC_NODE_WORDS;
            for (let k = 0; k < 4; k++) {
                let near = 0;
                let far = best;
                for (let axis = 0; axis < 3; axis++) {
                    const scale = 2 ** ((u32[o + 3] >>> (axis * 8) & 255) - 127);
                    const start = f32[o + axis];
                    const a = (start + u8[(o + 4 + axis) * 4 + k] * scale - rayOrigin[axis]) / rayDirection[axis];
                    const b = (start + u8[(o + 7 + axis) * 4 + k] * scale - rayOrigin[axis]) / rayDirection[axis];
                    near = Math.max(near, Math.min(a, b));
                    far = Math.min(far, Math.max(a, b));
                }
                if (near <= far * 1.000001) visit(u32[o + 12 + k], nodeBase, rayOrigin, rayDirection, enter);
            }
        };
        visit(0, 0, origin.toArray(), direction.toArray(), (entry) => {
            const o = world.layout[0] * 4 + entry * SC_LEAF_WORDS;
            const row = k => f32.subarray(o + k * 4, o + k * 4 + 4);
            const local = (p, w) => new Vec3(...[0, 1, 2].map(k => row(k)[0] * p.x + row(k)[1] * p.y + row(k)[2] * p.z + row(k)[3] * w));
            const localOrigin = local(origin, 1);
            const localDirection = local(direction, 0);
            const [word, node, nodeBase, triBase] = u32.subarray(o + 12, o + 16);
            const instance = word & 0x7fffff;
            visit(node, nodeBase, localOrigin.toArray(), localDirection.toArray(), (first, count) => {
                for (let i = first; i < first + count; i++) {
                    const t = intersect(localOrigin, localDirection, read, triBase * 4 + i * SC_TRIANGLE_WORDS, best);
                    if (t < best) {
                        best = t;
                        index = instance;
                    }
                }
            });
        });
        return { t: best, instance: index };
    };

    // the closest hit of the instances the world says the rays see
    const expected = (origin, direction, geometry) => {
        let best = Infinity;
        for (const { mesh, source } of world._active) {
            const inverse = source.transform.clone().invert();
            const localOrigin = inverse.transformPoint(origin);
            const localDirection = inverse.transformVector(direction);
            let positions = geometry.get(mesh.mesh);
            if (!positions) {
                positions = mesh.mesh.getPositions();
                geometry.set(mesh.mesh, positions);
            }
            for (let t = 0; t < positions.length; t += 9) {
                const corner = new Vec3(positions[t], positions[t + 1], positions[t + 2]);
                const read = o => (o === 0 ? corner : new Vec3(positions[t + o - 1], positions[t + o], positions[t + o + 1]).sub(corner));
                // the edges are to the second and the third vertex
                const edges = o => (o === 0 ? corner : o === 4 ? read(4) : new Vec3(positions[t + 6], positions[t + 7], positions[t + 8]).sub(corner));
                best = intersect(localOrigin, localDirection, edges, 0, best);
            }
        }
        return best;
    };

    const geometry = new Map();
    const check = (rays, spread = 10, targets = world._active.map(({ source }) => source)) => {
        let hits = 0;
        for (let i = 0; i < rays; i++) {
            const origin = new Vec3(between(-spread, spread), between(-spread, spread), between(-spread, spread));
            const target = new Vec3(between(-1, 1), between(-1, 1), between(-1, 1));
            if (targets.length > 0) target.add(targets[Math.floor(random() * targets.length)].aabb.center);
            const direction = target.sub(origin).normalize();
            const hit = trace(origin, direction);
            const t = expected(origin, direction, geometry);
            if (t < Infinity) hits++;
            if (t === Infinity) expect(hit.t).to.equal(Infinity);
            else expect(hit.t).to.be.closeTo(t, 1e-3);
        }
        return hits;
    };

    const watchEvictions = () => {
        const evict = world._evict.bind(world);
        let evictions = 0;
        world._evict = (words) => {
            evictions++;
            return evict(words);
        };
        return () => evictions;
    };

    // a device whose buffers have room for that many words of meshes next to the scene
    const limitMeshes = (words) => {
        world.destroy();
        const size = (2 ** 23 + words) * 4;
        device.limits = { maxStorageBufferBindingSize: size, maxBufferSize: size };
        createWorld();
    };

    const countBuilds = () => {
        const build = world._buildMesh.bind(world);
        let built = 0;
        world._buildMesh = function *(record) {
            yield* build(record);
            built++;
        };
        return () => built;
    };

    // a triangle with a material of its own
    const addMeshInstance = (material = new StandardMaterial()) => {
        const mesh = new Mesh(device);
        const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
        mesh.setPositions(positions);
        mesh.update();

        // the device does not keep them
        mesh.getVertexStream = (semantic, data) => {
            data.set(positions.slice(0, data.length));
            return 3;
        };
        const meshInstance = new MeshInstance(mesh, material, new GraphNode());
        meshInstances.push(meshInstance);
        return meshInstance;
    };

    const createLamp = () => {
        const material = new StandardMaterial();
        material.emissive = new Color(1, 1, 1);
        return material;
    };

    const createTextured = () => {
        const material = new StandardMaterial();
        material.diffuseMap = new Texture(device, { width: 4, height: 4, mipmaps: false });
        return material;
    };

    // what destroying an entity, and unloading its assets, does
    const destroyMeshInstance = (meshInstance) => {
        const { material } = meshInstance;
        meshInstance.destroy();
        material.destroy();
        material.diffuseMap?.destroy();
    };

    it('starts out empty', function () {
        update();
        expect(trace(Vec3.ZERO, new Vec3(1, 1, 1)).t).to.equal(Infinity);
    });

    it('is traced as the instances are placed', function () {
        const parts = Array.from({ length: 5 }, (_, i) => createLevels(5 + i * 40));
        for (let i = 0; i < 60; i++) add(parts[i % 5]);
        finish();
        expect(world.instanceCount).to.equal(60);
        expect(check(200)).to.be.above(60);
    });

    it('stays right while instances come, go, move and change their level', function () {
        const parts = Array.from({ length: 40 }, () => createLevels(Math.floor(between(20, 200)), 12, 3));
        world.meshLimit = 40000;
        const countEvictions = watchEvictions();
        for (let step = 0; step < 300; step++) {
            const { instances } = meshlets;
            const kind = random();
            if (kind < 0.3) {
                for (let i = 0; i < 6; i++) add(parts[Math.floor(random() * parts.length)]);
            } else if (kind < 0.5) {
                meshlets.instances = instances.filter(() => random() > 0.3);
                meshlets.version++;
            } else if (kind < 0.6) {
                instances.forEach((meshlet) => {
                    if (random() < 0.2) place(meshlet, 10);
                });
            } else if (kind < 0.7) {
                const wanted = parts.map(levels => levels[Math.floor(random() * 3)]);
                parts.forEach((levels, i) => instances.filter(meshlet => meshlet.levels === levels).forEach((meshlet) => {
                    meshlet.proxy = wanted[i];
                }));
                meshlets.version++;
            } else if (kind < 0.72) {
                world.reset();
            }
            update(random() < 0.3 ? Infinity : 0);
            check(6);
        }
        finish();
        expect(countEvictions()).to.be.above(5);
        expect(world.instanceCount).to.equal(meshlets.instances.length);
        check(100);
    });

    it('stays right while the meshes of a large scene change', function () {
        const parts = Array.from({ length: 100 }, () => createLevels(16, 8, 4));
        for (let i = 0; i < 2100; i++) add(parts[i % 100], 60);
        world.meshLimit = 22000;
        const countEvictions = watchEvictions();
        let swaps = 0;
        let active = world._active;
        for (let step = 0; step < 150; step++) {
            // the instances of some parts change their level, or make way for others
            if (random() < 0.5) {
                for (let i = 0; i < 12; i++) {
                    const part = Math.floor(random() * 100);
                    const level = Math.floor(random() * 3);
                    const isLeaving = random() < 0.3;
                    if (isLeaving) parts[part] = createLevels(16, 8, 4);
                    for (let k = part; k < 2100; k += 100) {
                        if (isLeaving) meshlets.instances[k] = place(new SurfaceCacheMeshlet(parts[part]), 60);
                        meshlets.instances[k].proxy = parts[part][level];
                    }
                }
                meshlets.version++;
            }
            update(random() < 0.2 ? performance.now() + 2 : 0);
            check(4, 60);
            if (active !== world._active) swaps++;
            active = world._active;
        }
        expect(swaps).to.be.above(5);
        expect(countEvictions()).to.be.above(5);
        finish();
        check(20, 60);
    });

    it('keeps the meshes of a scene being prepared, though it is outdated already', function () {
        const levels = createLevels(20, 19, 400);
        for (let i = 0; i < 2100; i++) add(levels, 60);
        const setLevel = (level) => {
            meshlets.instances.forEach((meshlet) => {
                meshlet.proxy = levels[level];
            });
            meshlets.version++;
        };
        finish();
        world.meshLimit = 1;
        setLevel(1);
        while (!world._next) update();
        setLevel(2);
        const countEvictions = watchEvictions();
        const active = world._active;
        while (world._active === active) update();
        expect(countEvictions()).to.be.above(0);
        expect(world._active[0].mesh.mesh).to.equal(levels[1]);
        check(50, 60);
    });

    it('does not write to what is copied to a larger buffer', function () {
        world.meshLimit = 10000;
        for (let round = 0; round < 4; round++) {
            // meshes nothing needs any more, and in one frame many others
            meshlets.instances = [];
            for (let i = 0; i < 8 * 2 ** round; i++) add(createLevels(Math.floor(between(30, 60))));
            update(Infinity);
            finish();
            check(60);
        }
    });

    it('makes room by the meshes not in use, and keeps those it is asked to', function () {
        // room for about a quarter of them
        world.meshLimit = 60000;
        const parts = Array.from({ length: 60 }, () => createLevels(200));
        world.prepare(parts.slice(0, 3).map(([proxy]) => proxy));
        for (let i = 0; i < parts.length; i += 4) {
            meshlets.instances = [];
            for (let k = 0; k < 4; k++) add(parts[i + k]);
            finish();
            check(20);
        }
        expect(world._memory.end).to.be.below(world.meshLimit * 1.2);
        const ready = parts.filter(([proxy]) => world.isReady(proxy)).length;
        expect(ready).to.be.within(8, 40);
        expect(parts.slice(0, 3).every(([proxy]) => world.isReady(proxy))).to.equal(true);
        expect(parts.slice(-4).every(([proxy]) => world.isReady(proxy))).to.equal(true);
        expect(world.triangleCount).to.equal(ready * 200);
    });

    it('goes over the limit for meshes in use', function () {
        world.meshLimit = 10000;
        for (let i = 0; i < 20; i++) add(createLevels(200));
        finish();
        expect(world.instanceCount).to.equal(20);
        expect(world._memory.used).to.be.above(40000);
        check(100);
    });

    it('prepares proxies before any instance has them', function () {
        const levels = createLevels(20);
        world.prepare(levels);
        expect(world.isReady(levels[0])).to.equal(false);
        for (let i = 0; i < 5; i++) update();
        expect(world.isReady(levels[0])).to.equal(true);
        add(levels);
        update();
        expect(world.instanceCount).to.equal(1);
    });

    it('replaces a large scene at once, after some frames of work', function () {
        const parts = Array.from({ length: 5 }, () => createLevels(24));
        for (let i = 0; i < 2500; i++) add(parts[i % 5], 60);
        finish();
        expect(world.takeChanges()).to.equal(1);
        expect(world.takeChanges()).to.equal(0);
        const before = world._active;
        check(30, 60);

        // the rays see the old ones until then, also where they have moved to
        const gone = meshlets.instances.splice(0, 100);
        for (let i = 0; i < 100; i++) add(parts[i % 5], 60);
        let frames = 0;
        do {
            expect(world._active).to.equal(before);
            place(meshlets.instances[frames], 60);
            place(gone[frames], 60);
            update();
            check(5, 60);
            check(3, 60, gone.slice(0, frames + 1));
            frames++;
        } while (world.replacing);
        expect(frames).to.be.above(3);
        expect(world.instanceCount).to.equal(2500);
        expect(world._active.some(({ source }) => gone.includes(source))).to.equal(false);
        // as many came as went
        expect(world.takeChanges()).to.be.closeTo(200 / 2500, 1e-6);
        expect(check(50, 60, meshlets.instances.slice(0, frames))).to.be.above(5);
        check(50, 60);
    });

    it('has the rays of patches pass through the backs of coarse proxies only when they are selected', function () {
        const levels = createLevels(20, 10);
        add(levels);
        meshlets.instances[0].setTransform(new Mat4().setTRS(Vec3.ZERO, Quat.IDENTITY, new Vec3(3, 3, 3)), Mat4.IDENTITY);
        const code = () => {
            const words = world._worldBuffer.impl.buffer;
            return words[world.layout[0] * 4 + 12] >>> 23 & 255;
        };
        finish();
        expect(code()).to.equal(0);

        meshlets.selected = true;
        meshlets.instances[0].proxy = levels[1];
        meshlets.version++;
        finish();
        const length = 2 ** ((code() - 1) / 8 - 10);
        expect(length).to.be.within(0.08 * 3 * 4, 0.08 * 3 * 4 * 1.1);
    });

    it('starts over after a reset, with nothing to trace until then', function () {
        const parts = [createLevels(30)];
        for (let i = 0; i < 2500; i++) add(parts[0], 60);
        finish();
        world.reset();
        const direction = new Vec3(1, 0.01, 0.02);
        for (let i = 0; i < 20; i++) expect(trace(new Vec3(-60, i * 2, 0), direction).t).to.equal(Infinity);
        update();
        check(20, 60);
        finish();
        expect(world.instanceCount).to.equal(2500);
        check(50, 60);
    });

    it('is written again after the buffers were lost', function () {
        add(createLevels(30), 1);
        finish();
        world._worldBuffer.impl.buffer.fill(0);
        world.restore();
        expect(trace(Vec3.ZERO, new Vec3(1, 1, 1)).t).to.equal(Infinity);
        finish();
        expect(check(100, 2)).to.be.above(10);
    });

    it('holds the words of the instances its hits refer to', function () {
        const levels = createLevels(30);
        for (let i = 0; i < 10; i++) add(levels);
        finish();
        const words = world._worldBuffer.impl.buffer;
        const f32 = new Float32Array(words.buffer);
        world._active.forEach(({ source }, i) => {
            const m = source.transform.clone().invert().data;
            const o = world.layout[1] * 4 + i * SC_INSTANCE_WORDS;
            for (let k = 0; k < 12; k++) {
                expect(f32[o + k]).to.be.closeTo(m[(k % 4) * 4 + Math.floor(k / 4)], 1e-5);
            }
        });
    });

    it('uploads only what changes when an instance of a large scene moves', function () {
        const parts = [createLevels(24), createLevels(60)];
        for (let i = 0; i < 2100; i++) add(parts[i & 1], 60);
        finish();
        const buffer = world._worldBuffer;
        const write = buffer.write.bind(buffer);
        for (const moved of [[7], [0, 1000, 2099]]) {
            let words = 0;
            buffer.write = (offset, data, from, count) => {
                words += count;
                write(offset, data, from, count);
            };
            for (const i of moved) place(meshlets.instances[i], 60);
            update();
            buffer.write = write;
            expect(words).to.be.within(1, 40000);
            expect(buffer.impl.buffer.slice(0, world._sceneWords)).to.deep.equal(world._worldU32.slice(0, world._sceneWords));
            check(30, 60);
        }
    });

    it('builds a large mesh in many pieces', function () {
        add(createLevels(20000));
        const build = world._buildMesh.bind(world);
        let pieces = 0;
        world._buildMesh = function *(record) {
            for (const piece of build(record)) {
                pieces++;
                yield piece;
            }
        };
        finish();
        expect(pieces).to.be.above(100);
        check(20);
    });

    it('makes room before the largest buffer of the device is full', function () {
        // room for about a quarter of them
        limitMeshes(60000);
        for (let i = 0; i < 15; i++) {
            meshlets.instances = [];
            for (let k = 0; k < 4; k++) add(createLevels(200));
            finish();
            expect(world.instanceCount).to.equal(4);
            check(20);
        }
        expect(world._memory.end).to.be.at.most(60000);
    });

    it('tries meshes there was no room for again once others are gone', function () {
        limitMeshes(60000);
        const parts = Array.from({ length: 30 }, () => createLevels(200));
        const show = (list) => {
            meshlets.instances = [];
            list.forEach(levels => add(levels));
            finish();
        };
        const built = countBuilds();
        show(parts);
        const traced = new Set(world._active.map(({ source }) => source.levels));
        expect(traced.size).to.be.within(8, 25);
        const { triangleCount } = world;

        // but does not build them in vain, though others come and go
        expect(built()).to.equal(30);
        for (let i = 0; i < 5; i++) {
            show(parts.concat([parts[0]]));
            show(parts);
        }
        expect(built()).to.equal(30);
        expect(world.triangleCount).to.equal(triangleCount);

        const others = parts.filter(levels => !traced.has(levels)).slice(0, 8);
        show(others);
        expect(world.instanceCount).to.equal(others.length);
        expect(built()).to.equal(30 + others.length);
        check(50);
    });

    it('lets meshes make way in the frame after the buffer grew', function () {
        limitMeshes(60000);
        for (let i = 0; i < 4; i++) add(createLevels(200));
        finish();
        const built = countBuilds();

        // they fit only without the others, which cannot go in the frame most of them are built
        meshlets.instances = [];
        for (let i = 0; i < 10; i++) add(createLevels(200));
        update(Infinity);
        expect(built()).to.be.below(10);
        update(Infinity);
        finish();
        expect(world.instanceCount).to.equal(10);
        expect(built()).to.equal(10);
        check(50);
    });

    it('does not take regular instances which come and go for meshlets', function () {
        const parts = [createLevels(24), createLevels(24)];
        for (let i = 0; i < 2100; i++) add(parts[0], 60);
        const { instances } = meshlets;
        const meshInstance = addMeshInstance();
        let frame = 0;
        const toggle = () => {
            meshInstances = ++frame & 2 ? [meshInstance] : [];
            update();
        };
        finish();
        for (let i = 0; i < 30; i++) {
            toggle();
            expect(world.replacing).to.equal(false);
        }
        expect(world.pending).to.be.above(0);

        // the meshlets still have to be there when it says so
        for (let step = 0; step < 3; step++) {
            instances[step] = place(new SurfaceCacheMeshlet(parts[1]), 60);
            meshlets.version++;
            let frames = 0;
            do {
                toggle();
                expect(++frames).to.be.below(300);
            } while (world.replacing);
            expect(frames).to.be.above(2);
            const traced = new Set(world._active.map(({ source }) => source));
            expect(instances.every(meshlet => traced.has(meshlet))).to.equal(true);
            traced.delete(meshInstance);
            expect(traced.size).to.equal(instances.length);
        }
    });

    it('goes on without a lamp which was destroyed, also while the rays still see it', function () {
        const levels = createLevels(12);
        for (let i = 0; i < 2100; i++) add(levels, 60);
        const parent = new GraphNode();
        parent.setLocalPosition(3, 4, 0);
        const lamp = addMeshInstance(createLamp());
        parent.addChild(lamp.node);
        const other = createLamp();
        addMeshInstance(other);
        finish();
        expect(world.emissiveCount).to.equal(2);
        const takeChange = () => {
            world.changes.update(Vec3.ZERO);
            const { data, count } = world.changes;
            let change = 0;
            for (let i = 0; i < count; i++) {
                if (data[i * 8 + 5] !== SC_CHANGE_SURFACE) change += data[i * 8 + 4];
            }
            world.changes.clear();
            return change;
        };
        takeChange();
        expect(takeChange()).to.equal(0);

        parent.removeChild(lamp.node);
        destroyMeshInstance(lamp);
        meshInstances = meshInstances.slice(1);
        const before = world._active;
        update();
        expect(world._active).to.equal(before);

        // the lamps are listed again while it is one of them
        other.emissive = new Color(0, 0, 0);
        update();
        expect(world._active).to.equal(before);
        expect(world.emissiveCount).to.equal(1);
        takeChange();
        finish();
        expect(world.emissiveCount).to.equal(0);

        const luminance = 1;
        expect(takeChange()).to.be.closeTo(0.5 * luminance / Math.PI, 1e-6);
        expect(takeChange()).to.equal(0);
    });

    it('tells how far something moved, relative to its size', function () {
        const small = addMeshInstance();
        const { center, halfExtents } = small.aabb;
        const radius = halfExtents.length();
        const spread = radius * radius * 0.5;
        const other = addMeshInstance();
        other.node.setLocalPosition(20, 0, 0);
        finish();
        const take = () => {
            update();
            world.changes.update(Vec3.ZERO);
            return Array.from({ length: world.changes.count }, (_, i) => Array.from(world.changes.data.subarray(i * 8, i * 8 + 5)));
        };
        take();
        expect(take()).to.deep.equal([]);

        small.node.setLocalPosition(radius * 0.25, 0, 0);
        const [[x,,, moved, amount], ...rest] = take();
        expect(rest.length).to.equal(0);
        expect(x).to.be.closeTo(center.x + radius * 0.25, 1e-5);
        expect(moved).to.be.closeTo(spread, 1e-5);
        expect(amount / spread).to.be.closeTo(0.25, 1e-5);

        // it does not count as more than being somewhere else
        small.node.setLocalPosition(5, 0, 0);
        expect(take()[0][4] / spread).to.be.closeTo(1, 1e-5);

        // it is gone, and looks different
        other.material.diffuse = new Color(0, 0, 0);
        meshInstances = [other];
        expect(take().map(change => change[4] / change[3])).to.deep.equal([1, 1]);
    });

    it('can ask a destroyed mesh instance for its box', function () {
        const meshInstance = addMeshInstance();
        meshInstance.destroy();
        expect(meshInstance.aabb.halfExtents.length()).to.equal(0);
    });

    it('lets go of the materials of what is gone, and uses their room again', function () {
        const kept = addMeshInstance(createTextured());
        for (let round = 0; round < 12; round++) {
            meshInstances = [kept];
            for (let i = 0; i < 7; i++) addMeshInstance(createTextured());
            finish();
            expect(world._materials.size).to.equal(8);
            const indices = world._active.map(({ material }) => material.index);
            expect(new Set(indices).size).to.equal(8);
            expect(Math.max(...indices)).to.be.below(20);
            const layers = world._active.map(({ material }) => material.albedoLayer);
            expect(new Set(layers).size).to.equal(8);
            meshInstances.slice(1).forEach(destroyMeshInstance);
        }
        expect(world.pool.texture.arrayLength).to.equal(16);
        expect(world._active.find(({ source }) => source === kept).material).to.deep.include({ index: 2, albedoLayer: 0 });
    });

    it('keeps the materials of a large scene until the rays do not see them any more', function () {
        const levels = createLevels(12);
        for (let i = 0; i < 2100; i++) add(levels, 60);
        const meshInstance = addMeshInstance(createTextured());
        const { material } = meshInstance;
        finish();
        const record = world._materials.get(material);
        meshInstances = [];
        destroyMeshInstance(meshInstance);
        update();
        addMeshInstance(createTextured());
        update();
        expect(world._materials.get(material)).to.equal(record);
        expect(record.albedoLayer).to.equal(0);
        expect(world._materials.get(meshInstances[0].material).index).to.not.equal(record.index);
        finish();
        expect(world._materials.has(material)).to.equal(false);
    });

    it('does not copy the maps of a mesh again which was gone for a moment', function () {
        const toggled = addMeshInstance(createTextured());
        const others = [addMeshInstance(createTextured())];
        update();
        expect(world.pool._computes.length).to.equal(2);
        const { albedoLayer } = world._materials.get(toggled.material);
        for (let i = 0; i < 4; i++) {
            meshInstances = i & 1 ? [toggled, ...others] : others;
            update();
            expect(world._materials.size).to.equal(1 + (i & 1));
            expect(world.pool._computes.length).to.equal(0);
        }
        expect(world._materials.get(toggled.material).albedoLayer).to.equal(albedoLayer);
    });
});
