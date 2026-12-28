import { expect } from 'chai';

import { Color } from '../../../src/core/math/color.js';
import { Mat4 } from '../../../src/core/math/mat4.js';
import { Quat } from '../../../src/core/math/quat.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { SC_PATCH_WORDS } from '../../../src/extras/effects/surface-cache-gi/constants.js';
import { SurfaceCacheGiEffect } from '../../../src/extras/effects/surface-cache-gi/surface-cache-gi-effect.js';
import { SurfaceCacheMaterialPool } from '../../../src/extras/effects/surface-cache-gi/surface-cache-material-pool.js';
import { SurfaceCacheMeshlet } from '../../../src/extras/effects/surface-cache-gi/surface-cache-meshlets.js';
import { CameraFrame } from '../../../src/extras/render-passes/camera-frame.js';
import { Entity } from '../../../src/framework/entity.js';
import { PIXELFORMAT_RGBA8, TEXTURETYPE_RGBP } from '../../../src/platform/graphics/constants.js';
import { RenderTarget } from '../../../src/platform/graphics/render-target.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { TONEMAP_LINEAR } from '../../../src/scene/constants.js';
import { BoxGeometry } from '../../../src/scene/geometry/box-geometry.js';
import { PlaneGeometry } from '../../../src/scene/geometry/plane-geometry.js';
import { StandardMaterial } from '../../../src/scene/materials/standard-material.js';
import { MeshInstance } from '../../../src/scene/mesh-instance.js';
import { Mesh } from '../../../src/scene/mesh.js';
import { MESHLET_LIGHTING_FLAG_OPACITY } from '../../../src/scene/meshlet/constants.js';
import { MeshletLightingTable } from '../../../src/scene/meshlet/meshlet-lighting.js';
import { createApp } from '../../app.mjs';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';
import { encodeMeshletLighting } from '../../scene/meshlet/meshlet-lighting-fixture.mjs';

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

    // as scEvaluateChannel does
    const evaluate = ([x, ...l], n) => {
        const cosine = l[0] * n[0] + l[1] * n[1] + l[2] * n[2];
        const linear = Math.max(x + cosine, 0);
        const strength = Math.hypot(...l);
        const focus = Math.min(strength / Math.max(2 * x, 1e-6), 1);
        if (focus <= 0.5) return linear;
        const p = 1 + 2 * focus;
        const a = (1 - focus) / (1 + focus);
        const lobe = x * (a + (1 - a) * (p + 1) * (0.5 + 0.5 * cosine / strength) ** p);
        return linear + (lobe - linear) * (2 * focus - 1);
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
                seen: words[o + 6],
                light: floats[o + 8] + floats[o + 9] * normal[0] + floats[o + 10] * normal[1] + floats[o + 11] * normal[2],
                filtered: evaluate(floats.subarray(o + 20, o + 24), normal),
                shown: floats[o + 44]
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

    describe('passes', function () {

        beforeEach(function () {
            if (!app.graphicsDevice.isWebGPU) this.skip();
            addBox([0, -2, -5], [10, 1, 10], createMaterial(0.5));
            gi.resolution = 16;
            gi.cascades = 1;
            gi.maxPatches = 1024;
        });

        const renderTwoCameras = (samples) => {
            const { graphicsDevice: device } = app;
            const other = new Entity();
            other.addComponent('camera', { fov: 60, farClip: 100 });
            app.root.addChild(other);
            const otherFrame = new CameraFrame(app, other.camera);
            const otherGi = new SurfaceCacheGiEffect(device);
            Object.assign(otherGi, gi._sizes());

            const bound = [];
            for (const [frame, effect] of [[cameraFrame, gi], [otherFrame, otherGi]]) {
                frame.rendering.samples = samples;
                frame.addEffect(effect);
                frame.update();
                expect(effect._updatePass.reciprocal).to.equal(samples === 1);
                frame.renderPassCamera.scenePass.onBefore = () => {
                    const values = ['scScreen', 'scLitSize', 'scView[0]', 'scLit'].map(name => device.scope.resolve(name).value);
                    const { screenTexture, litSize, view } = effect._renderer;
                    const expected = [screenTexture, litSize, view, effect._litParams];
                    bound.push(values.every((value, i) => value === expected[i]));
                };
            }
            app.render();
            app.render();
            otherGi.destroy();
            otherFrame.destroy();
            expect(bound).to.deep.equal([true, true, true, true]);
        };

        it('bind the light of each camera to its own scene pass', function () {
            renderTwoCameras(1);
        });

        it('bind the light of each camera to its own scene pass after a prepass', function () {
            renderTwoCameras(4);
        });

        it('leave the light to the effect which replaced it when destroyed', function () {
            const { shaderParams } = camera.camera;
            enable();
            cameraFrame.removeEffect(gi);
            expect(shaderParams.giEnabled).to.equal(false);

            const next = new SurfaceCacheGiEffect(app.graphicsDevice);
            Object.assign(next, gi._sizes());
            cameraFrame.addEffect(next);
            cameraFrame.update();
            gi.destroy();
            expect(shaderParams.giEnabled).to.equal(true);

            next.destroy();
            expect(shaderParams.giEnabled).to.equal(false);
        });

        it('show the light of the last update while the number of denoiser steps changes', function () {
            const { graphicsDevice: device } = app;
            enable();
            const { scenePass } = cameraFrame.renderPassCamera;
            const { _renderer: renderer } = gi;
            let written = null;
            const update = renderer.update.bind(renderer);
            renderer.update = (...args) => {
                update(...args);
                written = renderer._screenTextures[gi.denoiseSteps & 1];
            };
            const shown = [];
            scenePass.onBefore = () => {
                shown.push(written === null || device.scope.resolve('scScreen').value === written);
            };
            for (const steps of [0, 1, 2, 1, 0]) {
                gi.denoiseSteps = steps;
                cameraFrame.update();
                app.render();
            }
            expect(shown).to.deep.equal([true, true, true, true, true]);
        });

        it('are released when the effect is added to a camera frame which did not notice its removal', function () {
            const { buffers, textures } = app.graphicsDevice;
            const surfaceCacheTextures = () => Array.from(textures).filter(texture => texture.name.startsWith('SurfaceCache')).length;
            enable();
            app.render();
            const { patchBuffer, lookupBuffer } = gi._renderer;
            const textureCount = surfaceCacheTextures();
            expect(textureCount).to.be.above(0);

            cameraFrame.removeEffect(gi);
            cameraFrame.enabled = false;
            cameraFrame.addEffect(gi);
            cameraFrame.enabled = true;
            app.render();
            expect(gi._renderer.patchBuffer).to.not.equal(patchBuffer);
            expect(buffers.has(patchBuffer)).to.equal(false);
            expect(buffers.has(lookupBuffer)).to.equal(false);
            expect(surfaceCacheTextures()).to.equal(textureCount);
        });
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

        it('gathers the right amount of light from one side', async function () {
            // a long wall which emits 1, next to a black floor. The light arrives along the floor, which plain
            // harmonics of the first order take for a third more than it is
            camera.setLocalPosition(0, 3, 0);
            camera.setLocalEulerAngles(-90, 0, 0);
            addBox([0, -0.5, 0], [60, 1, 60], createMaterial(0));
            addBox([0, 1, -4.5], [60, 2, 1], createMaterial(0, 1));
            enable();
            await renderFrames(600);
            const { patches } = await readCache();
            const seen = patches.filter(({ position, normal, count }) => count > 30 && normal[1] > 0.99 && Math.abs(position[0]) < 1.5 && Math.abs(position[2]) < 1.5);
            expect(seen.length).to.be.above(20);

            // the part of the sky a strip of infinite length covers, by the cosine
            const expected = seen.reduce((sum, { position }) => {
                const distance = position[2] + 4;
                return sum + 0.5 * (1 - distance / Math.hypot(distance, 2));
            }, 0) / seen.length;
            expect(average(seen) / expected).to.be.closeTo(1, 0.06);
            const filtered = seen.reduce((sum, { filtered }) => sum + filtered, 0) / seen.length;
            expect(filtered / expected).to.be.closeTo(1, 0.08);
        });

        it('finds the light of a small window, and soon', async function () {
            // a black room with an opening of 0.5 x 0.5 to the sky in the ceiling, 2 above the floor
            app.scene.ambientLight = new Color(1, 1, 1);
            const black = createMaterial(0);
            addBox([0, -2.5, 0], [6, 1, 6], black);
            for (const side of [-1, 1]) {
                addBox([side * 2.5, 0, 0], [1, 6, 6], black);
                addBox([0, 0, side * 2.5], [6, 6, 1], black);
                addBox([side * 1.625, 0.05, 0], [2.75, 0.1, 6], black);
                addBox([0, 0.05, side * 1.625], [0.5, 0.1, 2.75], black);
            }
            camera.setLocalPosition(0, -0.2, 0);
            camera.setLocalEulerAngles(-90, 0, 0);
            enable();

            // the average light below the window and how much the patches differ from what they should get
            const measure = async (guiding, frames) => {
                gi.guiding = guiding;
                cameraFrame.update();
                gi.reset();
                await renderFrames(frames);
                let light = 0;
                let expected = 0;
                let error = 0;
                let count = 0;
                const { patches } = await readCache();
                for (const patch of patches) {
                    const [x, y, z] = patch.position;
                    if (patch.count < Math.min(frames - 5, 30) || patch.normal[1] < 0.99 || y > -1.9 || Math.abs(x) > 0.5 || Math.abs(z) > 0.5) continue;
                    // the sky by the cosine, over the points of the opening the thickness of the ceiling leaves
                    let sky = 0;
                    const steps = 32;
                    for (let i = 0; i < steps * steps; i++) {
                        const px = ((i % steps + 0.5) / steps - 0.5) * 0.5 - x;
                        const pz = ((Math.floor(i / steps) + 0.5) / steps - 0.5) * 0.5 - z;
                        const top = 2.1 / 2;
                        if (Math.abs(px * top + x) > 0.25 || Math.abs(pz * top + z) > 0.25) continue;
                        const d2 = px * px + pz * pz + 4;
                        sky += 4 / (d2 * d2) / Math.PI * 0.25 / (steps * steps);
                    }
                    light += patch.light;
                    expected += sky;
                    error += (patch.light - sky) ** 2;
                    count++;
                }
                expect(count).to.be.above(8);
                return { gain: light / expected, noise: Math.sqrt(error / count) / (expected / count) };
            };

            const guided = await measure(true, 1500);
            const uniform = await measure(false, 1500);
            expect(guided.gain).to.be.closeTo(1, 0.15);
            expect(guided.noise).to.be.below(uniform.noise * 0.75);

            // the patches trace more rays at first, as few of them find the window
            const errors = [];
            for (let i = 0; i < 5; i++) {
                // eslint-disable-next-line no-await-in-loop
                errors.push((await measure(true, 20)).noise);
            }
            expect(errors.reduce((sum, error) => sum + error, 0) / errors.length).to.be.below(0.7);
        });

        it('settles while nothing changes, and follows what does afterwards', async function () {
            const material = createMaterial(0, 0.5);
            addRoom(material);
            enable();
            await renderFrames(1500);
            const settled = (await readCache()).patches.filter(({ count }) => count > 200);
            expect(settled.length).to.be.above(50);
            expect(average(settled)).to.be.closeTo(0.5, 0.02);

            // something which moves all the time elsewhere does not keep the history from growing
            const box = addBox([0, 0, 20], [1, 1, 1], createMaterial(0.5));
            for (let i = 0; i < 100; i++) {
                box.translate(0, 0.01, 0);
                // eslint-disable-next-line no-await-in-loop
                await renderFrames(4);
            }
            expect(Math.max(...(await readCache()).patches.map(({ count }) => count))).to.be.above(200);

            // the light of a material
            await renderFrames(1500);
            material.emissiveIntensity = 0.1;
            material.update();
            await renderFrames(150);
            const { patches } = await readCache();
            expect(average(patches.filter(({ count }) => count > 8))).to.be.closeTo(0.1, 0.02);
        });

        it('forgets the light around something which moves, and only there', async function () {
            app.scene.ambientLight = new Color(0.5, 0.5, 0.5);
            addBox([0, -2, 0], [40, 1, 40], createMaterial(0.5));
            camera.camera.fov = 100;
            camera.setPosition(0, 1.5, 0);
            camera.setLocalEulerAngles(-90, 0, 0);
            const box = addBox([-2.5, -1, 0], [0.5, 1, 0.5], createMaterial(0.5));
            enable();
            await renderFrames(900);
            const read = async (x) => {
                const { patches } = await readCache();
                const near = patches.filter(({ position, normal, seen }) => seen > 0 && normal[1] > 0.99 && Math.hypot(position[0] - x, position[2]) < 0.8);
                expect(near.length).to.be.above(5);
                return near.reduce((sum, { count }) => sum + count, 0) / near.length;
            };
            expect(await read(-2.5)).to.be.above(100);
            expect(await read(2.5)).to.be.above(100);
            for (let i = 0; i < 40; i++) {
                box.setLocalPosition(-2.5 + (i & 1) * 0.05, -1, 0);
                // eslint-disable-next-line no-await-in-loop
                await renderFrames(1);
            }
            expect(await read(-2.5)).to.be.below(30);
            expect(await read(2.5)).to.be.above(100);
        });

        ['lamp', 'spot light', 'sun'].forEach((kind) => {
            it(`loses the light of a ${kind} soon after it was removed`, async function () {
                // a floor and a wall, which bounce it
                const material = createMaterial(0.5);
                addBox([0, -2, 0], [12, 1, 12], material);
                addBox([0, 0, -4], [12, 8, 1], material);
                camera.setPosition(0, 1, 3);
                camera.setLocalEulerAngles(-20, 0, 0);
                let source;
                if (kind === 'lamp') {
                    source = addBox([0, 1.5, -1], [0.6, 0.6, 0.6], createMaterial(0, 40));
                } else {
                    source = new Entity();
                    source.addComponent('light', { type: kind === 'sun' ? 'directional' : 'spot', range: 20, intensity: 4 });
                    source.setLocalEulerAngles(30, 0, 0);
                    source.setLocalPosition(0, 2, -1);
                    app.root.addChild(source);
                }
                enable();
                await renderFrames(600);
                const read = async () => average((await readCache()).patches.filter(({ seen }) => seen > 0).map(({ filtered }) => ({ light: filtered })));
                const before = await read();
                expect(before).to.be.above(0.01);

                source.enabled = false;
                await renderFrames(15);
                expect(await read()).to.be.below(before * 0.12);
            });
        });

        it('keeps the light of surfaces out of view while nothing changes', async function () {
            // black, so that no rays demand the patches
            addBox([0, 0, -5], [6, 6, 1], createMaterial(0, 0.5));
            app.scene.ambientLight = new Color(0.5, 0.5, 0.5);
            enable();
            await renderFrames(600);
            const cells = new Set((await readCache()).patches.filter(({ count }) => count > 80).map(({ cell }) => cell));
            expect(cells.size).to.be.above(50);

            const known = async () => (await readCache()).patches.filter(({ cell, count }) => cells.has(cell) && count > 80);
            camera.setLocalEulerAngles(0, 180, 0);
            await renderFrames(600);
            expect((await known()).length).to.be.above(cells.size * 0.9);

            // it may not be right anymore when something changed in the meantime
            app.scene.ambientLight = new Color(0.1, 0.1, 0.1);
            await renderFrames(10);
            expect((await known()).length).to.equal(0);
        });

        it('does not show a patch much brighter than those around before its light settled', async function () {
            addRoom(createMaterial(0, 0.5));
            enable();
            await renderFrames(20);

            // as if one of its rays found something small and very bright
            const { patchBuffer } = gi._renderer;
            const { slot, cell } = (await readCache()).patches.find(({ position: [x, y, z], normal }) => normal[2] > 0.99 && z < -1.9 && Math.hypot(x, y) < 0.3);
            const size = SC_PATCH_WORDS * 4;
            const words = new Float32Array(await patchBuffer.read(slot * size, size, new Uint8Array(size), true).then(({ buffer }) => buffer));
            const light = words.subarray(8, 32).map(value => value * 100);
            patchBuffer.write(slot * size + 8 * 4, light, 0, light.length);

            // the mean of what its rays bring, and of the square of that
            const moments = new Float32Array([5, 5000]);
            patchBuffer.write(slot * size + 42 * 4, moments, 0, 2);
            await renderFrames(2);

            const find = async () => (await readCache()).patches.find(patch => patch.cell === cell);
            const bright = await find();
            expect(bright.filtered).to.be.above(5);
            expect(bright.filtered * bright.shown).to.be.below(1);

            await renderFrames(1500);
            const settled = await find();
            expect(settled.filtered).to.be.closeTo(0.5, 0.05);
            expect(settled.shown).to.be.above(0.95);
        });

        it('shows a patch whose light settled next to dark ones', async function () {
            addRoom(createMaterial(0, 0.5));
            enable();
            await renderFrames(300);
            const isFront = ({ position: [x, y, z], normal }) => normal[2] > 0.99 && z < -1.9 && Math.hypot(x, y) < 1;
            const { patches } = await readCache();
            const { cell, position } = patches.find(patch => isFront(patch) && Math.hypot(patch.position[0], patch.position[1]) < 0.3);
            const { patchBuffer } = gi._renderer;
            const dark = new Float32Array(24);
            const others = patches.filter(patch => isFront(patch) && patch.cell !== cell);
            expect(others.length).to.be.above(8);
            for (const { slot } of others) patchBuffer.write((slot * SC_PATCH_WORDS + 8) * 4, dark, 0, 24);
            await renderFrames(1);
            const patch = (await readCache()).patches.find(other => other.cell === cell);
            expect(Math.hypot(patch.position[0] - position[0], patch.position[1] - position[1])).to.be.below(0.5);
            expect(patch.shown).to.be.above(0.95);
        });

        it('knows the light behind the camera before it turns', async function () {
            app.scene.ambientLight = new Color(0.5, 0.5, 0.5);
            addRoom(createMaterial(0.5, 0.5));
            enable();
            // the wall behind the camera, which looks at the opposite one
            const readBehind = async () => (await readCache()).patches.filter(({ position, normal }) => normal[2] < -0.99 && position[2] > 1.9);
            await renderFrames(300);
            const behind = await readBehind();
            expect(behind.length).to.be.above(50);
            expect(behind.every(({ seen }) => seen === 0)).to.equal(true);
            expect(behind.filter(({ count }) => count > 30).length / behind.length).to.be.above(0.9);
            const front = (await readCache()).patches.filter(({ position, normal, count }) => normal[2] > 0.99 && position[2] < -1.9 && count > 30);
            expect(average(behind)).to.be.closeTo(average(front), average(front) * 0.05);

            // it does not grow old there while something changes
            const box = addBox([0, 0, 20], [1, 1, 1], createMaterial(0.5));
            for (let i = 0; i < 100; i++) {
                box.translate(0, 0.01, 0);
                // eslint-disable-next-line no-await-in-loop
                await renderFrames(4);
            }
            expect((await readBehind()).length).to.be.above(50);
        });

        it('keeps the history of surfaces which leave the view for a moment', async function () {
            app.scene.ambientLight = new Color(0.5, 0.5, 0.5);
            addRoom(createMaterial(0.5, 0.5));
            enable();
            await renderFrames(600);
            const settled = new Set((await readCache()).patches.filter(({ count }) => count > 100).map(({ cell }) => cell));
            expect(settled.size).to.be.above(50);

            camera.setLocalEulerAngles(0, 180, 0);
            await renderFrames(60);
            const kept = (await readCache()).patches.filter(({ cell }) => settled.has(cell));
            expect(kept.length).to.be.above(50);
            expect(kept.filter(({ count }) => count > 60).length / kept.length).to.be.above(0.95);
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
            const expected = 50 * 0.16 / (Math.PI * 9);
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
            const expected = 50 * 0.16 / (Math.PI * 9);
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

                // with the cosines at both ends
                const d2 = 9 + x * x + z * z;
                const cosine = 3 / Math.sqrt(d2);
                const facing = 0.0004 * cosine + 0.0002 * (Math.abs(x) + Math.abs(z)) / Math.sqrt(d2);
                expected += cosine * materials[i % 3].emissiveIntensity * facing / (Math.PI * d2);
            }
            expect(await floorLight()).to.be.closeTo(expected, expected * 0.1);
        });

        it('gathers the light of a lamp of too many triangles to sample', async function () {
            // only the rays find it
            addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
            const panel = new Entity();
            panel.addComponent('render', { type: 'asset' });
            const mesh = Mesh.fromGeometry(app.graphicsDevice, new PlaneGeometry({ widthSegments: 184, lengthSegments: 184 }));
            panel.render.meshInstances = [new MeshInstance(mesh, createMaterial(0, 5))];
            panel.setLocalPosition(0, 1.5, 0);
            panel.setLocalEulerAngles(180, 0, 0);
            panel.setLocalScale(4, 1, 4);
            app.root.addChild(panel);
            gi.buildBudget = 1000;
            const light = await floorLight();
            expect(gi._renderer.world.emissiveCount).to.equal(0);

            // the light in the middle below a square of 4 x 4 at a height of 3
            let expected = 0;
            const steps = 200;
            for (let i = 0; i < steps * steps; i++) {
                const x = ((i % steps + 0.5) / steps - 0.5) * 4;
                const z = ((Math.floor(i / steps) + 0.5) / steps - 0.5) * 4;
                const d2 = 9 + x * x + z * z;
                const cosine = 3 / Math.sqrt(d2);
                expected += 5 * cosine * cosine * (16 / steps / steps) / (Math.PI * d2);
            }
            expect(light).to.be.closeTo(expected, expected * 0.1);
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
            const expected = 200 * 0.04 / (Math.PI * 9);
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

            // all of the floor but the shadow, which has a form factor of 0.034
            const expected = 0.5 * (1 - 0.034);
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

            // the form factor of the disk, which is small and faces the patch
            const height = 3.9;
            const radius = height * Math.tan(10 * Math.PI / 180);
            const falloff = 1 - height / 10;
            const expected = 0.5 * 100 * falloff * radius * radius / (16 + radius * radius);
            expect(average(ceiling)).to.be.closeTo(expected, expected * 0.1);
        });

        // The camera sees the boxes as usual, while the rays only find their lighting proxies
        describe('of meshlets', function () {

            /** @type {SurfaceCacheMeshlet[]} */
            let proxies;

            beforeEach(function () {
                proxies = [];
            });

            // a light as RGB9E5
            const packLight = (light) => {
                const exponent = Math.floor(Math.log2(light)) + 1;
                const mantissa = Math.round(light * 2 ** (9 - exponent));
                return ((exponent + 15 << 27) | (mantissa << 18) | (mantissa << 9) | mantissa) >>> 0;
            };

            const addProxy = (position, scale, albedo, emissive = 0, opacity = 1, error = 0) => {
                const { positions, indices } = new BoxGeometry();
                const triangles = indices.length / 3;
                const root = Math.round(Math.sqrt(albedo) * 255);
                const color = ((Math.round(opacity * 255) << 24) | (root << 16) | (root << 8) | root) >>> 0;
                const { file } = encodeMeshletLighting([{
                    positions: Array.from(positions),
                    indices: Array.from(indices),
                    colors: Array(triangles).fill(color),
                    emission: emissive > 0 ? Array(triangles).fill(packLight(emissive)) : undefined,
                    flags: opacity < 1 ? MESHLET_LIGHTING_FLAG_OPACITY : 0,
                    error
                }]);
                const levels = new MeshletLightingTable(file).getLevels(0);
                levels[0].load(file, 0);
                const meshlet = new SurfaceCacheMeshlet(levels);
                meshlet.setTransform(new Mat4().setTRS(new Vec3(...position), Quat.IDENTITY, new Vec3(...scale)), Mat4.IDENTITY);
                proxies.push(meshlet);
            };

            const addProxies = (albedo, emissive) => {
                for (const { entity } of app.root.findComponents('render')) {
                    addProxy(entity.getLocalPosition().toArray(), entity.getLocalScale().toArray(), albedo, emissive);
                }
            };

            const enableProxies = (selected = false) => {
                enable();
                const { world, meshlets } = gi._renderer;
                const update = world.update.bind(world);
                world.update = (meshInstances, _, deadline) => update([], meshlets, deadline);
                let count = 0;
                meshlets.update = () => {
                    meshlets.instances = proxies;
                    meshlets.selected = selected;
                    if (count !== proxies.length) meshlets.version++;
                    count = proxies.length;
                };
            };

            // the settled patches around the origin. How many varies, as they move within their cells
            const readFloor = async () => {
                const { patches } = await readCache();
                const floor = patches.filter(({ position, normal, count }) => count > 30 && normal[1] > 0.99 && position[1] < 0 && Math.hypot(position[0], position[2]) < 0.4);
                expect(floor.length).to.be.above(2);
                return average(floor);
            };

            const closedRoom = async (samples) => {
                camera.camera.fov = 120;
                cameraFrame.rendering.samples = samples;
                addRoom(createMaterial(0.5, 1));
                addProxies(0.5, 1);
                enableProxies();
                expect(gi._updatePass.reciprocal).to.equal(samples === 1);
                await renderFrames(600);

                const cache = await readCache();
                checkLookup(cache);
                const seen = cache.patches.filter(patch => patch.count > 30);
                expect(seen.length).to.be.above(100);
                expect(average(seen)).to.be.closeTo(2, 0.1);
            };

            it('converges to the light of a closed emissive room', async function () {
                await closedRoom(1);
            });

            it('converges with the depth of a prepass, which multisampling needs', async function () {
                await closedRoom(4);
            });

            // a panel above the floor, and between them a sheet which the camera does not see
            const panelLight = async (opacity, side = 0.4) => {
                addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
                addProxies(0.5, 0);
                addProxy([0, 1.505, 0], [side, 0.01, 0.4], 0, 50);
                if (opacity !== null) addProxy([0, 0.5, 0], [8, 0.01, 8], 0, 0, opacity);
                camera.setLocalPosition(0, 1, 1);
                camera.setLocalEulerAngles(-70, 0, 0);
                enableProxies();
                await renderFrames(500);
                return readFloor();
            };
            const panel = 50 * 0.16 / (Math.PI * 9);

            it('gathers the light of a small emissive surface', async function () {
                expect(await panelLight(null)).to.be.closeTo(panel, panel * 0.1);
            });

            it('gathers the light of a mirrored emissive surface', async function () {
                expect(await panelLight(null, -0.4)).to.be.closeTo(panel, panel * 0.1);
            });

            it('blocks all of the light with an opaque surface', async function () {
                expect(await panelLight(1)).to.be.below(panel * 0.001);
            });

            // whether a ray passes a translucent surface is random, which takes longer to even out
            const readSteadyFloor = async () => {
                let sum = 0;
                for (let i = 0; i < 6; i++) {
                    await renderFrames(130); // eslint-disable-line no-await-in-loop
                    sum += await readFloor(); // eslint-disable-line no-await-in-loop
                }
                return sum / 6;
            };

            // a ray passes both sides of the sheet
            const translucent = panel * 0.6 * 0.6;

            it('lets a part of the light through a translucent surface', async function () {
                await panelLight(0.4);
                expect(await readSteadyFloor()).to.be.closeTo(translucent, translucent * 0.1);
            });

            it('still knows its lamps and holes after a reset, and after all was hidden', async function () {
                await panelLight(0.4);
                gi.reset();
                await renderFrames(400);
                expect(await readSteadyFloor()).to.be.closeTo(translucent, translucent * 0.1);

                const { world } = gi._renderer;
                const count = world.emissiveCount;
                expect(count).to.be.above(0);
                const all = proxies.splice(0);
                await renderFrames(3);
                expect(world.emissiveCount).to.equal(0);
                proxies.push(...all);
                await renderFrames(400);
                expect(world.emissiveCount).to.equal(count);
                expect(await readSteadyFloor()).to.be.closeTo(translucent, translucent * 0.1);
            });

            it('gathers the light the sun bounces', async function () {
                const material = createMaterial(0.5);
                addBox([0, -2.5, 0], [60, 1, 60], material);
                addBox([0, 1.25, 0], [1, 0.5, 1], material);
                addProxies(0.5, 0);
                const sun = new Entity();
                sun.addComponent('light', { type: 'directional', intensity: 1 });
                app.root.addChild(sun);
                camera.camera.fov = 100;
                camera.setLocalPosition(0, -1, 2.5);
                camera.setLocalEulerAngles(30, 0, 0);
                gi.bounce = 0;
                enableProxies();
                await renderFrames(400);

                const { patches } = await readCache();
                const underside = patches.filter(patch => patch.normal[1] < -0.99 && Math.abs(patch.position[1] - 1) < 0.01);
                expect(underside.length).to.be.above(5);
                const expected = 0.5 * (1 - 0.034);
                expect(average(underside)).to.be.closeTo(expected, expected * 0.1);
            });

            it('gathers light where a coarse proxy is in front of the surface', async function () {
                // the floor of the proxies is 10 cm above the one the camera sees. The error is in the space of the
                // box, which is 10 across
                const floorLight = async (error, selected) => {
                    proxies.length = 0;
                    addProxy([0, -1.9, 0], [10, 1, 10], 0.5, 0, 1, error);
                    addProxy([0, 1.505, 0], [0.4, 0.01, 0.4], 0, 50);
                    gi._renderer.meshlets.selected = selected;
                    gi.reset();
                    await renderFrames(500);
                    return readFloor();
                };
                addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
                camera.setLocalPosition(0, 1, 1);
                camera.setLocalEulerAngles(-70, 0, 0);
                enableProxies(true);

                // rays pass the backs of triangles within four errors
                expect(await floorLight(0.005)).to.be.closeTo(panel, panel * 0.1);
                expect(await floorLight(0.001)).to.be.below(panel * 0.01);
            });

            it('makes way for the ambient light toward the end of a large scene', async function () {
                const { graphicsDevice: device } = app;
                const size = 256;
                const colorBuffer = new Texture(device, { width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: false });
                const renderTarget = new RenderTarget({ colorBuffer });
                cameraFrame.destroy();
                camera.camera.renderTarget = renderTarget;
                cameraFrame = new CameraFrame(app, camera.camera);
                cameraFrame.rendering.toneMapping = TONEMAP_LINEAR;

                // the rays see a roof over all of the floor, which the camera does not
                app.scene.ambientLight = new Color(1, 1, 1);
                addBox([0, -10.5, 0], [200, 1, 200], createMaterial(0.5));
                addProxies(0.5, 0);
                addProxy([0, 1, 0], [200, 0.1, 200], 0);
                camera.setLocalEulerAngles(-30, 0, 0);
                gi.cascades = 4;
                enableProxies(true);
                await renderFrames(1);
                const { fadeDistance } = gi._renderer;
                expect(fadeDistance).to.be.within(15, 50);

                // the light of the floor at the bottom of the view, and further away than the cache reaches
                const lights = async (frames) => {
                    await renderFrames(frames);
                    const pixels = await colorBuffer.read(0, 0, size, size, { renderTarget, immediate: true });
                    const light = degrees => new Color(0, pixels[Math.round(size / 2 * (1 + Math.tan((degrees - 30) * Math.PI / 180) / Math.tan(Math.PI / 6))) * size * 4 + size * 2 + 1] / 255, 0).linear().g;
                    return [light(55), light(Math.atan(10 / fadeDistance / 1.2) * 180 / Math.PI)];
                };
                const [near, far] = await lights(200);
                cameraFrame.removeEffect(gi);
                cameraFrame.update();
                const [open, farOpen] = await lights(3);
                expect(open).to.be.closeTo(0.5, 0.02);
                expect(near).to.be.below(open * 0.1);
                expect(far).to.be.closeTo(farOpen * 0.8, 0.02);

                // it can be added again, also before the camera frame noticed
                cameraFrame.addEffect(gi);
                cameraFrame.update();
                expect((await lights(200))[0]).to.be.closeTo(near, 0.01);
                cameraFrame.removeEffect(gi);
                cameraFrame.addEffect(gi);
                cameraFrame.update();
                expect((await lights(3))[0]).to.be.closeTo(near, 0.01);
            });

            it('follows the light while many instances of a large scene change', async function () {
                addBox([0, -2, 0], [10, 1, 10], createMaterial(0.5));
                for (let i = 0; i < 40; i++) addProxy([i * 2, -2, 0], [1, 1, 1], 0.5);
                camera.setLocalEulerAngles(-70, 0, 0);
                enableProxies(true);
                const history = () => gi._renderer._historyParams[0];
                await renderFrames(60);
                expect(history()).to.equal(gi.history);

                // what comes and goes as the camera moves is far away
                addProxy([0, -4, -30], [1, 1, 1], 0.5);
                await renderFrames(3);
                expect(history()).to.equal(gi.history);

                for (let i = 0; i < 20; i++) addProxy([i * 2, -6, 0], [1, 1, 1], 0.5);
                const frames = [];
                for (let i = 0; i < 60; i++) {
                    await renderFrames(1); // eslint-disable-line no-await-in-loop
                    frames.push(history());
                }
                const short = frames.filter(h => h < gi.history);
                expect(short.length).to.be.within(35, 45);
                expect(Math.max(...short)).to.be.at.most(16);
                expect(frames.at(-1)).to.equal(gi.history);
            });

            it('keeps the scene when the passes are built again, until it is not in use', async function () {
                await panelLight(null);
                const world = gi._world;
                const count = world.instanceCount;
                expect(count).to.equal(2);

                gi.cascades -= 1;
                cameraFrame.update();
                await renderFrames(1);
                expect(gi._renderer.world).to.equal(world);
                expect(world.instanceCount).to.equal(count);
                expect(world.triangleCount).to.be.above(0);

                gi.enabled = false;
                cameraFrame.update();
                await renderFrames(1);
                await new Promise((resolve) => {
                    setTimeout(resolve, 0);
                });
                expect(gi._world).to.equal(null);
                expect(gi._meshlets).to.equal(null);

                gi.enabled = true;
                cameraFrame.update();
                await renderFrames(1);
                expect(gi._world).to.not.equal(null);
                expect(gi._world).to.not.equal(world);
                gi.destroy();
                expect(gi._world).to.equal(null);
            });

            it('still knows the scene after the device was restored', async function () {
                await panelLight(null);
                const { _worldBuffer: worldBuffer } = gi._world;
                worldBuffer.write(0, new Uint32Array(worldBuffer.byteSize / 4), 0, worldBuffer.byteSize / 4);
                gi._renderer.reset();
                await renderFrames(200);
                expect(await readFloor()).to.be.below(panel * 0.01);

                app.graphicsDevice.fire('devicerestored');
                await renderFrames(500);
                expect(await readFloor()).to.be.closeTo(panel, panel * 0.1);
            });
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

describe('SurfaceCacheGiEffect while content is destroyed', function () {
    this.timeout(60000);

    let app;
    let cameraFrame;
    let gi;

    beforeEach(function () {
        jsdomSetup();
        app = createApp();
        app.graphicsDevice.canvas.width = 64;
        app.graphicsDevice.canvas.height = 64;
        const camera = new Entity('Camera');
        camera.addComponent('camera', { fov: 60, farClip: 100 });
        app.root.addChild(camera);
        cameraFrame = new CameraFrame(app, camera.camera);
        gi = new SurfaceCacheGiEffect(app.graphicsDevice);
        cameraFrame.addEffect(gi);
        cameraFrame.update();
        if (!app.graphicsDevice.isWebGPU) this.skip();
    });

    afterEach(function () {
        cameraFrame.destroy();
        app.destroy();
        jsdomTeardown();
    });

    const addBox = (material) => {
        const entity = new Entity();
        entity.addComponent('render', { type: 'box', material });
        entity.setLocalPosition(0, 0, -5);
        app.root.addChild(entity);
        return entity;
    };

    const createTexture = (red = 255) => {
        const levels = [new Uint8Array(64).map((_, i) => (i % 4 === 0 ? red : 255))];
        return new Texture(app.graphicsDevice, { width: 4, height: 4, format: PIXELFORMAT_RGBA8, mipmaps: false, levels });
    };

    it('goes on without a lamp', function () {
        const material = new StandardMaterial();
        material.emissive = new Color(1, 1, 1);
        addBox(new StandardMaterial());
        const lamp = addBox(material);
        for (let i = 0; i < 3; i++) app.render();
        expect(gi._world.emissiveCount).to.equal(12);
        lamp.destroy();
        for (let i = 0; i < 3; i++) app.render();
        expect(gi._world.emissiveCount).to.equal(0);
    });

    it('goes on without the textures of what was replaced', function () {
        addBox(new StandardMaterial());
        for (let round = 0; round < 5; round++) {
            const content = Array.from({ length: 6 }, () => {
                const material = new StandardMaterial();
                material.diffuseMap = createTexture();
                return { material, entity: addBox(material) };
            });
            for (let i = 0; i < 2; i++) app.render();
            expect(gi._world._materials.size).to.equal(7);
            for (const { material, entity } of content) {
                entity.destroy();
                material.destroy();
                material.diffuseMap.destroy();
            }
        }
        expect(gi._world.pool.texture.arrayLength).to.equal(16);
    });

    it('keeps the maps of destroyed textures when the pool grows', async function () {
        if (!executesGpuWork) this.skip();
        const pool = new SurfaceCacheMaterialPool(app.graphicsDevice);
        const first = createTexture(0);
        const layer = pool.acquire(first);
        pool.update();
        first.destroy();
        for (let i = 0; i < 16; i++) pool.acquire(createTexture());
        pool.update();
        expect(pool.texture.arrayLength).to.equal(32);
        expect(pool.acquire(first)).to.equal(layer);

        const other = createTexture();
        other.destroy();
        expect(pool.acquire(other)).to.equal(-1);

        const read = async index => Array.from(await pool.texture.read(0, 0, 1, 1, { layer: index, immediate: true }));
        expect(await read(layer)).to.deep.equal([0, 255, 255, 255]);
        expect(await read(16)).to.deep.equal([255, 255, 255, 255]);
        pool.destroy();
    });
});
