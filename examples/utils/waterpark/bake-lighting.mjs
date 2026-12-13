// Run against the development server. Only the baking tab sees the unstripped source GLB.
import { readFile, writeFile } from 'node:fs/promises';

import { launch } from 'puppeteer';

const source = await readFile(process.argv[2]);
const origin = process.argv[3] ?? 'http://localhost:5555';
const browser = await launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
try {
    const page = await browser.newPage();
    let invalid = false;
    page.on('console', (message) => {
        const text = message.text();
        console.log(text);
        if (/validation error|ASSERT FAILED|is required for rendering but was not set/i.test(text)) invalid = true;
    });
    page.on('pageerror', (error) => {
        console.error(error);
        invalid = true;
    });
    const url = `${origin}/iframe/graphics_meshlet-waterpark.html`;
    const template = await (await fetch(url)).text();
    const map = template.match(/<script type="importmap">[\s\S]+?<\/script>/)[0];
    await page.setRequestInterception(true);
    page.on('request', (request) => {
        if (request.isNavigationRequest()) {
            request.respond({ contentType: 'text/html', body: `${map}<canvas width="256" height="256"></canvas>` });
        } else if (request.url() === `${origin}/tidal.glb`) {
            request.respond({ contentType: 'model/gltf-binary', body: source });
        } else {
            request.continue();
        }
    });
    await page.goto(url);
    const result = await page.evaluate(async () => {
        const pc = await import('playcanvas');
        const canvas = document.querySelector('canvas');
        const device = await pc.createGraphicsDevice(canvas, { deviceTypes: ['webgpu'], antialias: false });
        const app = new pc.Application(canvas, { graphicsDevice: device });
        const asset = new pc.Asset('Tidal', 'container', { url: '/tidal.glb' });
        await new Promise((resolve, reject) => {
            new pc.AssetListLoader([asset], app.assets).load(err => (err ? reject(err) : resolve()));
        });
        const hall = asset.resource.instantiateRenderEntity();
        app.root.addChild(hall);

        // The offline capture uses the full source mesh and direct sun to compute bounced light.
        const bounds = new pc.BoundingBox(new pc.Vec3(0, 5.5, 0), new pc.Vec3(16, 7, 27));
        const sun = new pc.Entity('Sun');
        sun.addComponent('light', {
            type: 'directional',
            color: new pc.Color(1, 0.88, 0.68),
            intensity: 4.2,
            castShadows: true,
            shadowBounds: bounds,
            shadowResolution: 2048,
            shadowUpdateMode: pc.SHADOWUPDATE_THISFRAME,
            normalOffsetBias: 0.06
        });
        sun.setEulerAngles(29, -146, 0);
        app.root.addChild(sun);

        // Uniform overcast daylight enters through the gaps between the roof panels.
        const sky = new pc.Texture(device, {
            width: 4, height: 4, cubemap: true, mipmaps: false, format: pc.PIXELFORMAT_RGBA8
        });
        for (let face = 0; face < 6; face++) {
            const pixels = sky.lock({ face });
            for (let i = 0; i < pixels.length; i += 4) pixels.set([162, 208, 241, 255], i);
            sky.unlock();
        }
        app.scene.skybox = sky;
        app.scene.skyboxIntensity = 1.8;
        const volume = new pc.ProbeVolume(device, { aabb: bounds, resolution: [20, 9, 34] });
        const baker = new pc.ProbeVolumeBaker(app, volume, { faceSize: 12, emissive: true, probesPerFrame: 16 });
        for (const render of hall.findComponents('render')) {
            for (const mi of render.meshInstances) {
                volume.applyToMaterial(mi.material);
                mi.material.update();
            }
        }
        app.start();
        console.log('Capturing', volume.probeCount);
        await baker.captureGeometry({ validity: true, virtualOffset: true, visibilitySize: 8 });
        console.log('Relighting', volume.invalidProbeCount);
        await baker.bakeLighting({ bounces: 2, dilation: true });
        baker.destroy();

        // The centre of the hall is inside a slide bend. Exclude the ride from the
        // box projection so the surrounding walls see the roof instead of the tube lining.
        for (const render of hall.findComponents('render')) {
            for (const mi of render.meshInstances) {
                if (mi.material.name.startsWith('Ride')) mi.visible = false;
            }
        }
        const scene = app.scene;
        scene.skyboxIntensity = 6;

        // Capture the HDR room at the centre of the projection box and prefilter all
        // roughness levels once. No reflection cameras for the tiles at runtime.
        const cube = new pc.Texture(device, {
            width: 512, height: 512, cubemap: true, mipmaps: true, format: pc.PIXELFORMAT_RGBA16F
        });
        const rotations = [[0, 90, 0], [0, -90, 0], [-90, 0, 180], [90, 0, 180], [0, 180, 0], [0, 0, 0]];
        rotations.forEach((angles, face) => {
            const entity = new pc.Entity('Reflection');
            entity.addComponent('camera', {
                fov: 90,
                aspectRatioMode: pc.ASPECT_MANUAL,
                aspectRatio: 1,
                nearClip: 0.05,
                farClip: 80,
                toneMapping: pc.TONEMAP_NONE,
                gammaCorrection: pc.GAMMA_NONE,
                renderTarget: new pc.RenderTarget({ colorBuffer: cube, face, depth: true, origin: pc.RENDERTARGET_ORIGIN_TOP })
            });
            entity.setPosition(bounds.center);
            entity.setEulerAngles(...angles);
            app.root.addChild(entity);
        });
        await new Promise((resolve) => {
            app.once('frameend', resolve);
        });
        const atlas = pc.EnvLighting.generateAtlas(cube);
        const pixels = await atlas.read(0, 0, 512, 512, { immediate: true });
        const encode = (bytes) => {
            let str = '';
            for (let i = 0; i < bytes.length; i += 8192) str += String.fromCharCode(...bytes.subarray(i, i + 8192));
            return btoa(str);
        };
        return [encode(new Uint8Array(volume.serialize())), encode(pixels)];
    });
    if (invalid) throw new Error('WebGPU capture failed. Output files were left unchanged.');
    const folder = new URL('../../assets/meshlets/', import.meta.url);
    await writeFile(new URL('waterpark-probes.bin', folder), Buffer.from(result[0], 'base64'));
    await writeFile(new URL('waterpark-reflections.bin', folder), Buffer.from(result[1], 'base64'));
} finally {
    await browser.close();
}
