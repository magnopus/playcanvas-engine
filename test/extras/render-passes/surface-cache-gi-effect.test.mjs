import { expect } from 'chai';

import { Color } from '../../../src/core/math/color.js';
import { SC_PATCH_WORDS } from '../../../src/extras/effects/surface-cache-gi/constants.js';
import { SurfaceCacheGiEffect } from '../../../src/extras/effects/surface-cache-gi/surface-cache-gi-effect.js';
import { CameraFrame } from '../../../src/extras/render-passes/camera-frame.js';
import { Entity } from '../../../src/framework/entity.js';
import { PIXELFORMAT_RGBA8, TEXTURETYPE_RGBP } from '../../../src/platform/graphics/constants.js';
import { RenderTarget } from '../../../src/platform/graphics/render-target.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { TONEMAP_LINEAR } from '../../../src/scene/constants.js';
import { StandardMaterial } from '../../../src/scene/materials/standard-material.js';
import { createApp } from '../../app.mjs';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

// Dawn's null backend validates the API and compiles the shaders, but executes no GPU work, so what
// the shaders compute is only checked on a backend which runs them
const executesGpuWork = !!process.env.PC_WEBGPU_BACKEND && process.env.PC_WEBGPU_BACKEND !== 'null';

describe('SurfaceCacheGiEffect', function () {
    this.timeout(60000);

    /** @type {import('../../../src/framework/application.js').Application} */
    let app;

    /** @type {CameraFrame} */
    let cameraFrame;

    /** @type {SurfaceCacheGiEffect} */
    let gi;

    /** @type {Entity} */
    let camera;

    beforeEach(function () {
        jsdomSetup();
        app = createApp();
        app.graphicsDevice.canvas.width = 256;
        app.graphicsDevice.canvas.height = 256;

        camera = new Entity('Camera');
        camera.addComponent('camera', { fov: 60, farClip: 100, clearColor: new Color(0, 0, 0) });
        app.root.addChild(camera);

        cameraFrame = new CameraFrame(app, camera.camera);
        gi = new SurfaceCacheGiEffect(app.graphicsDevice);
    });

    afterEach(function () {
        cameraFrame.destroy();
        app.destroy();
        jsdomTeardown();
    });

    const createMaterial = (albedo, emissive = 0) => {
        const material = new StandardMaterial();
        material.diffuse = new Color(albedo, albedo, albedo).gamma();
        material.emissive = new Color(1, 1, 1);
        material.emissiveIntensity = emissive;
        material.useMetalness = false;
        material.specular = new Color(0, 0, 0);
        material.update();
        return material;
    };

    const addBox = (position, scale, material) => {
        const entity = new Entity();
        entity.addComponent('render', { type: 'box', material });
        entity.setLocalPosition(...position);
        entity.setLocalScale(...scale);
        app.root.addChild(entity);
        return entity;
    };

    // a room of 4 x 4 x 4 around the camera, of thick walls
    const addRoom = (material) => {
        for (let axis = 0; axis < 3; axis++) {
            for (const side of [-1, 1]) {
                const position = [0, 0, 0];
                const scale = [6, 6, 6];
                position[axis] = side * 2.5;
                scale[axis] = 1;
                addBox(position, scale, material);
            }
        }
    };

    const enable = () => {
        cameraFrame.addEffect(gi);
        cameraFrame.update();
    };

    const renderFrames = async (count) => {
        for (let i = 0; i < count; i++) {
            app.render();
            if (i % 16 === 15) {
                // eslint-disable-next-line no-await-in-loop
                await new Promise((resolve) => {
                    setTimeout(resolve, 0);
                });
            }
        }
    };

    const unpackNormal = (packed) => {
        const x = (packed << 16 >> 16) / 32767;
        const y = (packed >> 16) / 32767;
        const z = 1 - Math.abs(x) - Math.abs(y);
        const t = Math.max(-z, 0);
        const n = [x + (x >= 0 ? -t : t), y + (y >= 0 ? -t : t), z];
        const length = Math.hypot(...n);
        return n.map(v => v / length);
    };

    const average = patches => patches.reduce((sum, patch) => sum + patch.light, 0) / patches.length;

    // the patches between the tail and the head of the ring, and those which are gone
    const readCache = async () => {
        const { ringBuffer, patchBuffer, lookupBuffer, gridSize } = gi._renderer;
        const ring = await ringBuffer.read(0, 16, new Uint32Array(4), true);
        const words = await patchBuffer.read(0, patchBuffer.byteSize, new Uint32Array(patchBuffer.byteSize / 4), true);
        const lookup = await lookupBuffer.read(0, lookupBuffer.byteSize, new Uint32Array(lookupBuffer.byteSize / 4), true);
        const floats = new Float32Array(words.buffer);
        const patches = [];
        let gaps = 0;
        for (let i = ring[1]; i !== ring[0]; i++) {
            const slot = i & gridSize[2];
            const o = slot * SC_PATCH_WORDS;
            if (words[o + 3] === 0xffffffff) {
                gaps++;
                continue;
            }
            const normal = unpackNormal(words[o + 4]);
            patches.push({
                slot,
                cell: words[o + 3],
                position: floats.slice(o, o + 3),
                normal,
                count: floats[o + 7],
                light: floats[o + 8] + floats[o + 9] * normal[0] + floats[o + 10] * normal[1] + floats[o + 11] * normal[2]
            });
        }
        return { ring, patches, gaps, lookup };
    };

    // every entry of the lookup points to the patch of its cell, and every patch has its entry
    const checkLookup = ({ patches, lookup }) => {
        const entries = lookup.reduce((sum, slot) => sum + (slot !== 0 ? 1 : 0), 0);
        expect(entries).to.equal(patches.length);
        for (const patch of patches) {
            expect(lookup[patch.cell]).to.equal(patch.slot + 1);
        }
    };

    it('takes part on WebGPU only', function () {
        expect(gi.active).to.equal(app.graphicsDevice.isWebGPU);
        enable();
        expect(!!camera.camera.shaderParams.giEnabled).to.equal(app.graphicsDevice.isWebGPU);
        app.render();

        gi.enabled = false;
        cameraFrame.update();
        expect(!!camera.camera.shaderParams.giEnabled).to.equal(false);
        app.render();
    });

    it('rounds the sizes to what the grid and the ring can use', function () {
        gi.resolution = 50;
        gi.maxPatches = 50000;
        gi.cascades = 20;
        gi.downsample = 0;
        expect(gi._sizes()).to.deep.equal({ resolution: 64, cascades: 8, maxPatches: 65536, downsample: 1 });
    });

    it('renders with every kind of light, and each debug view', async function () {
        addBox([0, -2, -5], [10, 1, 10], createMaterial(0.5));
        addBox([1, 1, -5], [1, 1, 1], createMaterial(0.5, 5));
        for (const type of ['directional', 'omni', 'spot']) {
            const light = new Entity();
            light.addComponent('light', { type, castShadows: true, range: 10 });
            light.setLocalPosition(0, 3, -4);
            app.root.addChild(light);
        }
        gi.enabled = true;
        enable();
        for (const mode of ['none', 'patches', 'irradiance', 'screen', 'albedo', 'cascades', 'history']) {
            gi.debugMode = mode;
            cameraFrame.update();
            await renderFrames(3); // eslint-disable-line no-await-in-loop
        }
    });

    describe('light', function () {

        beforeEach(function () {
            if (!executesGpuWork) this.skip();
            app.scene.ambientLight = new Color(0, 0, 0);
            gi.enabled = true;
            gi.resolution = 32;
            gi.cascades = 3;
            gi.maxPatches = 8192;
        });

        it('converges to the light of a closed emissive room', async function () {
            // every surface emits 1 and reflects half, so the light everywhere is 1 / (1 - 0.5) = 2. The
            // wide view sees parts of all walls but one, and patches it does not see are only created
            // where the rays of those it sees hit, and gather light every few frames
            camera.camera.fov = 120;
            addRoom(createMaterial(0.5, 1));
            enable();
            await renderFrames(1000);

            const cache = await readCache();
            checkLookup(cache);
            const seen = cache.patches.filter(patch => patch.count > 30);
            expect(seen.length).to.be.above(100);
            expect(average(seen)).to.be.closeTo(2, 0.1);
        });

        it('takes surfaces without a patch to receive the light of those hitting them', async function () {
            // the same room, without patches for what the camera does not see. The light is even, so what the
            // rays find there makes no difference
            camera.camera.fov = 60;
            gi.bounceAllocation = false;
            addRoom(createMaterial(0.5, 1));
            enable();
            await renderFrames(600);

            const { patches } = await readCache();
            const seen = patches.filter(patch => patch.count > 30);
            expect(seen.length).to.be.above(50);
            expect(average(seen)).to.be.closeTo(2, 0.1);
        });

        // the light in a closed room whose surfaces emit 1
        const roomLight = async (material) => {
            camera.camera.fov = 120;
            addRoom(material);
            enable();
            await renderFrames(600);
            const { patches } = await readCache();
            const seen = patches.filter(patch => patch.count > 30);
            expect(seen.length).to.be.above(100);
            return average(seen);
        };

        it('bounces the light the specular layer reflects', async function () {
            // a layer which reflects a quarter of the light facing it, and 0.22 of all light at this
            // roughness, on a surface reflecting a quarter of the rest
            const material = createMaterial(0.25, 1);
            material.specular = new Color(0.25, 0.25, 0.25).gamma();
            material.gloss = 0.45;
            material.update();
            const reflectance = 0.22 + 0.78 * 0.25;
            expect(await roomLight(material)).to.be.closeTo(1 / (1 - reflectance), 0.08);
        });

        it('bounces the light a metal reflects once', async function () {
            const material = createMaterial(0.5, 1);
            material.useMetalness = true;
            material.metalness = 1;
            material.update();
            expect(await roomLight(material)).to.be.closeTo(2, 0.1);
        });

        it('is reflected by rough metals, which the sky does not light', async function () {
            const { graphicsDevice: device } = app;
            const sky = new Texture(device, { width: 512, height: 512, format: PIXELFORMAT_RGBA8, type: TEXTURETYPE_RGBP, mipmaps: false });
            sky.lock().fill(0);
            sky.unlock();
            app.scene.envAtlas = sky;

            const size = 256;
            const colorBuffer = new Texture(device, { width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: false });
            const renderTarget = new RenderTarget({ colorBuffer });
            cameraFrame.destroy();
            camera.camera.renderTarget = renderTarget;
            cameraFrame = new CameraFrame(app, camera.camera);
            cameraFrame.rendering.toneMapping = TONEMAP_LINEAR;

            // a room which emits 0.5, and a metal without any light but that in the middle of the view
            addRoom(createMaterial(0, 0.5));
            const metal = createMaterial(1);
            metal.useMetalness = true;
            metal.metalness = 1;
            metal.gloss = 0.4;
            metal.update();
            addBox([0, 0, -1.5], [1, 1, 0.2], metal);
            enable();

            const center = async () => {
                await renderFrames(200);
                const pixels = await colorBuffer.read(0, 0, size, size, { renderTarget, immediate: true });
                const o = (size * size / 2 + size / 2) * 4;
                return new Color(pixels[o] / 255, pixels[o + 1] / 255, pixels[o + 2] / 255).linear().g;
            };

            // it reflects nearly all of the light facing it
            const reflected = await center();
            gi.reflectionOcclusion = 0;
            cameraFrame.update();
            const environment = await center();

            expect(reflected).to.be.within(0.35, 0.55);
            expect(environment).to.be.below(0.02);
        });

        it('converges to the light of a uniform sky', async function () {
            app.scene.ambientLight = new Color(0.5, 0.5, 0.5);
            const sky = new Color().linear(app.scene.ambientLight).r;
            addBox([0, -2, -5], [10, 1, 10], createMaterial(0.5));
            camera.setLocalEulerAngles(-20, 0, 0);
            enable();
            await renderFrames(200);

            // the light on the open top of the box is that of the sky
            const { patches } = await readCache();
            const top = patches.filter(patch => patch.count > 60 && patch.normal[1] > 0.99);
            expect(top.length).to.be.above(50);
            for (const { light } of top) {
                expect(light).to.be.closeTo(sky, sky * 0.05);
            }
        });

        it('gathers the light of a small emissive surface', async function () {
            // a panel of 0.4 x 0.4, 3 above the floor. Its sides and top light nothing below it
            addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
            addBox([0, 1.5 + 0.005, 0], [0.4, 0.01, 0.4], createMaterial(0, 50));
            camera.setLocalPosition(0, 1, 1);
            camera.setLocalEulerAngles(-70, 0, 0);
            enable();
            await renderFrames(400);

            const { patches } = await readCache();
            const floor = patches.filter(({ position, normal, count }) => count > 60 && normal[1] > 0.99 && position[1] < 0 && Math.hypot(position[0], position[2]) < 0.4);
            expect(floor.length).to.be.above(5);
            const expected = 0.75 * 50 * 0.16 / (Math.PI * 9);
            expect(average(floor)).to.be.closeTo(expected, expected * 0.1);
        });

        // the light patches of the floor right below the origin receive from lamps facing down at a height
        const floorLight = async () => {
            camera.setLocalPosition(0, 1, 1);
            camera.setLocalEulerAngles(-70, 0, 0);
            enable();
            await renderFrames(500);
            const { patches } = await readCache();
            const floor = patches.filter(({ position, normal, count }) => count > 60 && normal[1] > 0.99 && position[1] < 0 && Math.hypot(position[0], position[2]) < 0.4);
            expect(floor.length).to.be.above(5);
            return average(floor);
        };

        it('gathers the light of a mirrored emissive surface', async function () {
            addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
            addBox([0, 1.505, 0], [-0.4, 0.01, 0.4], createMaterial(0, 50));
            const expected = 0.75 * 50 * 0.16 / (Math.PI * 9);
            expect(await floorLight()).to.be.closeTo(expected, expected * 0.1);
        });

        it('gathers the light of many small lamps', async function () {
            // a grid of lamps of different power
            addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
            const materials = [200, 400, 1000].map(emissive => createMaterial(0, emissive));
            let expected = 0;
            for (let i = 0; i < 225; i++) {
                const x = (i % 15 - 7) * 0.3;
                const z = (Math.floor(i / 15) - 7) * 0.3;
                addBox([x, 1.505, z], [0.02, 0.01, 0.02], materials[i % 3]);

                // the bands of the spherical harmonics up to the first, with the cosines at both ends
                const d2 = 9 + x * x + z * z;
                const cosine = 3 / Math.sqrt(d2);
                const facing = 0.0004 * cosine + 0.0002 * (Math.abs(x) + Math.abs(z)) / Math.sqrt(d2);
                expected += (0.25 + 0.5 * cosine) * materials[i % 3].emissiveIntensity * facing / (Math.PI * d2);
            }
            expect(await floorLight()).to.be.closeTo(expected, expected * 0.1);
        });

        it('gathers the light which leaves the housing of a lamp', async function () {
            // only the bottom of the lamp lights the floor, its sides face the black inside of the housing
            addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
            addBox([0, 1.75, 0], [0.2, 0.5, 0.2], createMaterial(0, 200));
            const black = createMaterial(0);
            addBox([0, 2.1, 0], [0.4, 0.1, 0.4], black);
            for (const side of [-0.15, 0.15]) {
                addBox([side, 1.75, 0], [0.05, 0.7, 0.4], black);
                addBox([0, 1.75, side], [0.4, 0.7, 0.05], black);
            }
            const expected = 0.75 * 200 * 0.04 / (Math.PI * 9);
            expect(await floorLight()).to.be.closeTo(expected, expected * 0.1);
        });

        it('gathers the light the sun bounces', async function () {
            // the sun lights the floor from right above, except below the slab, whose underside
            // receives the light the floor reflects
            const material = createMaterial(0.5);
            addBox([0, -2.5, 0], [60, 1, 60], material);
            addBox([0, 1.25, 0], [1, 0.5, 1], material);
            const sun = new Entity();
            sun.addComponent('light', { type: 'directional', intensity: 1 });
            app.root.addChild(sun);
            camera.camera.fov = 100;
            camera.setLocalPosition(0, -1, 2.5);
            camera.setLocalEulerAngles(30, 0, 0);
            gi.bounce = 0;
            enable();
            await renderFrames(400);

            const underside = async () => {
                const { patches } = await readCache();
                const result = patches.filter(patch => patch.normal[1] < -0.99 && Math.abs(patch.position[1] - 1) < 0.01);
                expect(result.length).to.be.above(5);
                return average(result);
            };

            // all of the floor but the shadow, which has a form factor of 0.034. The first two bands of
            // the spherical harmonics hold 3/4 of the irradiance of light from a single direction
            const expected = 0.5 * (1 - 0.75 * 0.034);
            expect(await underside()).to.be.closeTo(expected, expected * 0.1);

            // the patches notice when they no longer see the sun
            addBox([0, 20, 0], [200, 1, 200], material);
            await renderFrames(400);
            expect(await underside()).to.be.below(expected * 0.05);
        });

        it('gathers the light a spot light bounces', async function () {
            // a disk of the floor is lit from right above, and the patches of the ceiling receive the
            // light it reflects
            addRoom(createMaterial(0.5));
            const light = new Entity();
            light.addComponent('light', { type: 'spot', range: 10, innerConeAngle: 9.99, outerConeAngle: 10, intensity: 100, falloffMode: 0 });
            light.setLocalPosition(0, 1.9, 0);
            app.root.addChild(light);
            camera.setLocalEulerAngles(80, 0, 0);
            gi.bounce = 0;
            enable();
            await renderFrames(300);

            const { patches } = await readCache();
            const ceiling = patches.filter(patch => patch.count > 60 && patch.position[1] > 1.99 && Math.hypot(patch.position[0], patch.position[2]) < 0.5);
            expect(ceiling.length).to.be.above(5);

            // the form factor of the disk, which is small and faces the patch. The first two bands of the
            // spherical harmonics hold 3/4 of the irradiance of light from a single direction
            const height = 3.9;
            const radius = height * Math.tan(10 * Math.PI / 180);
            const falloff = 1 - height / 10;
            const expected = 0.75 * 0.5 * 100 * falloff * radius * radius / (16 + radius * radius);
            expect(average(ceiling)).to.be.closeTo(expected, expected * 0.1);
        });
    });

    describe('ring', function () {

        beforeEach(function () {
            if (!executesGpuWork) this.skip();
            gi.enabled = true;
            gi.resolution = 32;
            gi.cascades = 3;
            gi.maxAge = 8;
        });

        it('reclaims the patches no longer in demand', async function () {
            gi.maxPatches = 8192;
            addRoom(createMaterial(0.5));
            enable();
            for (let turn = 0; turn < 8; turn++) {
                camera.setLocalEulerAngles(0, turn * 45, 0);
                await renderFrames(12); // eslint-disable-line no-await-in-loop
                checkLookup(await readCache()); // eslint-disable-line no-await-in-loop
            }

            // the gaps left behind move to the tail
            await renderFrames(200);
            const cache = await readCache();
            checkLookup(cache);
            expect(cache.gaps).to.be.below(cache.patches.length * 0.2 + 256);
            expect(cache.patches.length).to.be.above(200);
        });

        it('recovers when gaps fill the ring', async function () {
            // each turn leaves its patches behind, more in total than there are slots
            gi.maxPatches = 4096;
            gi.patchSize = 0.1;
            addRoom(createMaterial(0.5));
            enable();
            for (let turn = 0; turn < 60; turn++) {
                camera.setLocalEulerAngles(0, turn * 90, 0);
                app.render();
            }
            gi.maxAge = 120;
            await renderFrames(150);

            const cache = await readCache();
            checkLookup(cache);
            expect(cache.gaps).to.be.below(cache.patches.length * 0.2 + 256);
        });

        it('stays consistent when full', async function () {
            gi.maxPatches = 1024;
            addRoom(createMaterial(0.5));
            enable();
            for (let turn = 0; turn < 8; turn++) {
                camera.setLocalEulerAngles(0, turn * 45, 0);
                await renderFrames(12); // eslint-disable-line no-await-in-loop
                const cache = await readCache(); // eslint-disable-line no-await-in-loop
                expect(cache.ring[0] - cache.ring[1]).to.be.at.most(1024);
                checkLookup(cache);
            }
        });
    });
});
