// @config
//
// Dynamic diffuse global illumination from a cache of the light on the surfaces of the scene
// (SurfaceCacheGiEffect, WebGPU only). The surfaces are divided into patches, which gather light by
// tracing rays through the scene, so the lit materials receive the light the surfaces around them
// bounce, seen by the camera or not. The lights, the time of day and the objects change freely.
//
// @flag WEBGL_DISABLED
// @flag WEBGPU_BARE_DISABLED

import {
    AppBase,
    AppOptions,
    Asset,
    AssetListLoader,
    AutoExposureEffect,
    CameraComponentSystem,
    CameraFrame,
    Color,
    ContainerHandler,
    DEVICETYPE_WEBGPU,
    DISPLAYFORMAT_HDR,
    DISPLAYFORMAT_LDR,
    Entity,
    FILLMODE_FILL_WINDOW,
    Keyboard,
    LightComponentSystem,
    MeshletComponentSystem,
    Mouse,
    PIXELFORMAT_RGBA16F,
    RESOLUTION_AUTO,
    RenderComponentSystem,
    ScriptComponentSystem,
    ScriptHandler,
    SHADOW_PCF3_32F,
    StandardMaterial,
    SurfaceCacheGiEffect,
    TEXTURETYPE_RGBP,
    TONEMAP_AGX,
    TONEMAP_LINEAR,
    TextureHandler,
    TouchDevice,
    Vec3,
    basisInitialize,
    createGraphicsDevice
} from 'playcanvas';
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';

/**
 * @import { ContainerResource } from 'playcanvas'
 */

import { data } from 'examples/context';

import { createBenchmark } from './benchmark.mjs';

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('application-canvas'));
window.focus();

// the textures of the Bistro are KTX2 / Basis compressed
basisInitialize({
    glueUrl: './assets/wasm/basis/basis.wasm.js',
    wasmUrl: './assets/wasm/basis/basis.wasm.wasm',
    fallbackUrl: './assets/wasm/basis/basis.js'
});

// a large scene, which is a local asset, not committed - see examples/assets/meshlets/README.md
const BISTRO_URL = './assets/meshlets/bistro-raw-ktx2.glb';

// the same scene and Sponza as streamed meshlets, local assets as well. Light bounces between them by the coarse
// proxies which are baked next to the meshlets
const MESHLET_URLS = {
    'bistro-meshlets': ['./assets/meshlets/bistro-v2-gi.glb'],
    'sponza-meshlets': ['./assets/meshlets/sponza_meshlets-gi.glb', './assets/meshlets/sponza_curtains-gi.glb']
};

// ?benchmark=1, see benchmark.mjs
const isBenchmark = new URLSearchParams(window.location.search).get('benchmark') === '1';

const device = await createGraphicsDevice(canvas, {
    deviceTypes: [DEVICETYPE_WEBGPU],

    // a 16 bit float canvas on displays which support HDR, LDR elsewhere. The benchmark compares
    // images, which are not to depend on the display
    displayFormat: isBenchmark ? DISPLAYFORMAT_LDR : DISPLAYFORMAT_HDR
});

const createOptions = new AppOptions();
createOptions.graphicsDevice = device;
createOptions.mouse = new Mouse(document.body);
createOptions.touch = new TouchDevice(document.body);
createOptions.keyboard = new Keyboard(window);

createOptions.componentSystems = [
    RenderComponentSystem,
    CameraComponentSystem,
    LightComponentSystem,
    MeshletComponentSystem,
    ScriptComponentSystem
];
createOptions.resourceHandlers = [ScriptHandler, TextureHandler, ContainerHandler];

const app = new AppBase(canvas);
app.init(createOptions);

app.setCanvasFillMode(FILLMODE_FILL_WINDOW);
app.setCanvasResolution(RESOLUTION_AUTO);

const resize = () => app.resizeCanvas();
window.addEventListener('resize', resize);
app.on('destroy', () => {
    window.removeEventListener('resize', resize);
});

// the sky lights the scenes through the cache, where the rays escape to it
const assets = {
    helipad: new Asset(
        'helipad-env-atlas',
        'texture',
        { url: './assets/cubemaps/helipad-env-atlas.png' },
        { type: TEXTURETYPE_RGBP, mipmaps: false }
    )
};
await new Promise((resolve) => {
    new AssetListLoader(Object.values(assets), app.assets).load(resolve);
});
app.scene.envAtlas = assets.helipad.resource;
app.scene.skyboxMip = 1;
app.scene.skyboxIntensity = 0.6;
app.scene.exposure = 1.0;

app.systems.meshlet.poolBytes = 1024 * 1024 * 1024;
app.systems.meshlet.texturePoolBytes = 512 * 1024 * 1024;
app.systems.meshlet.shadows = true;

// Camera + CameraControls
const cameraEntity = new Entity('Camera');
cameraEntity.addComponent('camera', {
    clearColor: new Color(0.15, 0.2, 0.3),
    farClip: 300,
    nearClip: 0.1
});
cameraEntity.addComponent('script');
const controls = cameraEntity.script.create(CameraControls);
controls.moveSpeed = 6;
app.root.addChild(cameraEntity);

// CameraFrame + SurfaceCacheGiEffect
const cameraFrame = new CameraFrame(app, cameraEntity.camera);
cameraFrame.rendering.renderFormats = [PIXELFORMAT_RGBA16F];
cameraFrame.taa.enabled = true;
cameraFrame.taa.jitter = 1;

const gi = new SurfaceCacheGiEffect(device);
cameraFrame.addEffect(gi);

// the light inside is a small part of that outside, so the exposure adapts to what the camera sees
const autoExposure = new AutoExposureEffect(device);
autoExposure.minEv = 0;
autoExposure.maxEv = 4;
cameraFrame.addEffect(autoExposure);

// a flashlight held by the camera, a narrow light of which nearly all the light in the dark is bounced
const flashlight = new Entity('Flashlight');
flashlight.addComponent('light', {
    type: 'spot',
    color: new Color(1, 0.96, 0.9),
    intensity: 12,
    range: 30,
    innerConeAngle: 8,
    outerConeAngle: 14,
    castShadows: true,
    shadowBias: 0.2,
    normalOffsetBias: 0.1
});
flashlight.setLocalPosition(0.2, -0.15, 0);
flashlight.setLocalEulerAngles(90, 0, 0);
cameraEntity.addChild(flashlight);

// Active scene root & lights
let sceneRoot = null;

/** @type {((time: number) => void)[]} */
const movers = [];

/**
 * The materials of the lamps of the active scene, with their intensity.
 *
 * @type {Map<StandardMaterial, number>}
 */
const lamps = new Map();

const createMat = (color, roughness = 0.9, metalness = 0) => {
    const mat = new StandardMaterial();
    mat.diffuse = new Color(color[0], color[1], color[2]);
    mat.gloss = 1 - roughness;
    mat.useMetalness = true;
    mat.metalness = metalness;
    mat.update();
    return mat;
};

const createEmissive = (color, intensity) => {
    const mat = createMat([0, 0, 0]);
    mat.emissive = new Color(color[0], color[1], color[2]);
    mat.emissiveIntensity = intensity;
    mat.update();
    lamps.set(mat, intensity);
    return mat;
};

const addPrimitive = (parent, name, type, pos, scale, mat, castShadows = true) => {
    const e = new Entity(name);
    e.addComponent('render', {
        type,
        material: mat,
        castShadows,
        receiveShadows: true
    });
    e.setLocalPosition(pos[0], pos[1], pos[2]);
    e.setLocalScale(scale[0], scale[1], scale[2]);
    parent.addChild(e);
    return e;
};

const focusCamera = (from, to) => {
    cameraEntity.setPosition(from[0], from[1], from[2]);
    cameraEntity.lookAt(new Vec3(to[0], to[1], to[2]));
    controls.focusPoint = new Vec3(to[0], to[1], to[2]);
};

// the sun of the active scene, oriented by the time of day around the yaw of the scene
/** @type {Entity|null} */
let sun = null;
let sunYaw = 0;
let sunIntensity = 2;
let skyIntensity = 0.6;
let sceneExposure = 1;

/**
 * Moves the sun to the time of day, dims it and the sky toward the night, and enables or disables
 * the lights and the lamps of the scene, to compare the sky light alone.
 */
const applyLighting = () => {
    if (!sun || !sceneRoot) return;
    const hour = data.get('data.timeOfDay');
    const lights = data.get('data.lights');

    // the sun rises at 6h, peaks at 70 degrees at noon, and sets at 18h
    const elevation = 70 * Math.sin((Math.PI * (hour - 6)) / 12);
    sun.setEulerAngles(90 - elevation, sunYaw + (hour - 12) * 15, 0);
    const day = Math.min(Math.max(elevation / 8, 0), 1);
    sun.light.intensity = sunIntensity * day;
    app.scene.skyboxIntensity = skyIntensity * (0.02 + 0.98 * Math.min(Math.max((elevation + 6) / 20, 0), 1));

    // the eyes adapt to the night
    app.scene.exposure = (2 - day) * sceneExposure * data.get('data.exposure');

    // darker than middle gray, for the shade to still look like it, and the night even more so
    autoExposure.compensation = -2.5 + 1.5 * day;
    cameraFrame.update();
    flashlight.enabled = data.get('data.flashlight');

    sceneRoot.findComponents('light').forEach((light) => {
        light.enabled = lights && (light.entity !== sun || elevation > 0);
    });
    lamps.forEach((intensity, material) => {
        material.emissiveIntensity = lights ? intensity * data.get('data.lamps') : 0;
        material.update();
    });
};

/** @type {Asset|null} */
let bistro = null;

/** @type {Map<StandardMaterial, number>} */
const bistroLamps = new Map();

/**
 * Loads the Bistro once, and instantiates it, keeping its point and spot lights but replacing its sun
 * with that of the example.
 *
 * @param {Entity} root - The scene root.
 */
const addBistro = (root) => {
    if (!bistro) {
        bistro = new Asset('bistro', 'container', { url: BISTRO_URL });
        bistro.once('error', (err) => {
            console.warn(
                `Surface cache GI example: failed to load ${BISTRO_URL} (local asset, see examples/assets/meshlets/README.md)`,
                err
            );
        });
        app.assets.add(bistro);
    }
    bistro.ready((asset) => {
        if (sceneRoot !== root) return;
        const instance = /** @type {ContainerResource} */ (asset.resource).instantiateRenderEntity({
            castShadows: true,
            receiveShadows: true
        });
        instance.findComponents('light').forEach((light) => {
            if (light.type === 'directional') light.entity.destroy();
        });

        // the lamps of the Bistro are made for a night without anything else, and would outshine the sun
        const materials = /** @type {ContainerResource} */ (asset.resource).materials;
        materials.forEach(({ resource }) => {
            // the export left the maps of the specular color black, with which nothing but metal would
            // reflect its surroundings
            if (resource.specularMap) {
                resource.specularMap = null;
                resource.update();
            }
            if (resource.emissiveMap || resource.emissive.r + resource.emissive.g + resource.emissive.b > 0) {
                bistroLamps.set(resource, bistroLamps.get(resource) ?? resource.emissiveIntensity * 0.1);
            }
        });
        bistroLamps.forEach((intensity, material) => lamps.set(material, intensity));
        root.addChild(instance);
        applyLighting();
    });
    app.assets.load(bistro);
};

/** @type {Map<string, Asset>} */
const meshletAssets = new Map();

/**
 * Loads a streamed meshlet asset once, and adds it to the scene. The geometry it holds which is not made
 * of meshlets, as it is transparent, renders as usual.
 *
 * @param {Entity} root - The scene root.
 * @param {string} url - The URL of the asset.
 */
const addMeshlets = (root, url) => {
    let asset = meshletAssets.get(url);
    if (!asset) {
        asset = new Asset(url, 'container', { url });
        asset.once('error', (err) => {
            console.warn(
                `Surface cache GI example: failed to load ${url} (local asset, see examples/assets/meshlets/README.md)`,
                err
            );
        });
        meshletAssets.set(url, asset);
        app.assets.add(asset);
    }
    asset.ready(() => {
        if (sceneRoot !== root) return;
        const entity = new Entity(url);
        entity.addComponent('meshlet', { asset });
        const resource = /** @type {ContainerResource} */ (asset.resource);
        if (resource.renders.some((render) => render.resource.meshes.length > 0)) {
            const instance = resource.instantiateRenderEntity({ skipBlendedShadowCasters: true });
            instance.findComponents('light').forEach((light) => light.entity.destroy());
            entity.addChild(instance);
        }
        root.addChild(entity);
        applyLighting();
    });
    app.assets.load(asset);
};

const buildScene = (sceneName) => {
    if (sceneRoot) {
        sceneRoot.destroy();
        sceneRoot = null;
    }

    // the glass of the Bistro refracts the scene
    cameraFrame.rendering.sceneColorMap = sceneName.startsWith('bistro');
    cameraFrame.update();

    // drop the light of the previous scene
    gi.reset();
    autoExposure.reset();
    skyIntensity = 0.6;
    sceneExposure = 1;
    movers.length = 0;
    lamps.clear();

    const root = new Entity(`Scene_${sceneName}`);
    app.root.addChild(root);
    sceneRoot = root;

    // Directional sun light, which the surfaces bounce
    sun = new Entity('Sun');
    sun.addComponent('light', {
        type: 'directional',
        color: new Color(1, 0.95, 0.85),
        intensity: 2.5,
        castShadows: true,
        shadowBias: 0.2,
        normalOffsetBias: 0.2,
        shadowResolution: 2048,
        shadowDistance: 60,
        shadowType: SHADOW_PCF3_32F
    });
    root.addChild(sun);

    if (sceneName === 'tunnel') {
        sunYaw = 25;
        sunIntensity = 2.5;

        const groundMat = createMat([0.45, 0.45, 0.45], 0.95);
        const stoneMat = createMat([0.6, 0.6, 0.6], 0.9);
        addPrimitive(root, 'Ground', 'plane', [0, 0, 0], [60, 1, 60], groundMat, false);

        const [w, h, l, t] = [2.5, 3, 16, 0.4];
        addPrimitive(root, 'TunnelLeft', 'box', [-w / 2 - t / 2, h / 2, 0], [t, h, l], stoneMat);
        addPrimitive(root, 'TunnelRight', 'box', [w / 2 + t / 2, h / 2, 0], [t, h, l], stoneMat);
        addPrimitive(root, 'TunnelRoof', 'box', [0, h + t / 2, 0], [w + 2 * t, t, l], stoneMat);

        focusCamera([0, 1.6, 6], [0, 1.4, -8]);
    } else if (sceneName === 'atrium') {
        // a sunlit courtyard surrounded by covered corridors, which only bounced light reaches
        sunYaw = 30;
        sunIntensity = 3;

        const stone = createMat([0.75, 0.7, 0.6]);
        const floorMat = createMat([0.6, 0.58, 0.55]);
        const red = createMat([0.75, 0.08, 0.06]);
        const blue = createMat([0.08, 0.15, 0.7]);
        const yellow = createMat([0.85, 0.7, 0.1]);

        const half = 12;
        const height = 9;
        const t = 0.4;
        addPrimitive(root, 'Ground', 'plane', [0, 0, 0], [60, 1, 60], floorMat, false);
        addPrimitive(root, 'WallN', 'box', [0, height / 2, -half], [2 * half + t, height, t], stone);
        addPrimitive(root, 'WallS', 'box', [0, height / 2, half], [2 * half + t, height, t], stone);
        addPrimitive(root, 'WallW', 'box', [-half, height / 2, 0], [t, height, 2 * half], stone);
        addPrimitive(root, 'WallE', 'box', [half, height / 2, 0], [t, height, 2 * half], stone);

        // corridor roofs on four sides, leaving the center open to the sky
        const corridor = 4;
        const roofY = 4;
        const inner = half - corridor;
        addPrimitive(root, 'RoofN', 'box', [0, roofY, -half + corridor / 2], [2 * half, t, corridor], stone);
        addPrimitive(root, 'RoofS', 'box', [0, roofY, half - corridor / 2], [2 * half, t, corridor], stone);
        addPrimitive(root, 'RoofW', 'box', [-half + corridor / 2, roofY, 0], [corridor, t, 2 * inner], stone);
        addPrimitive(root, 'RoofE', 'box', [half - corridor / 2, roofY, 0], [corridor, t, 2 * inner], stone);

        // columns along the inner edge of the corridors, with banners between some of them
        for (let i = -inner; i <= inner; i += 4) {
            addPrimitive(root, 'Col', 'box', [i, roofY / 2, -inner], [0.6, roofY, 0.6], stone);
            addPrimitive(root, 'Col', 'box', [i, roofY / 2, inner], [0.6, roofY, 0.6], stone);
            addPrimitive(root, 'Col', 'box', [-inner, roofY / 2, i], [0.6, roofY, 0.6], stone);
            addPrimitive(root, 'Col', 'box', [inner, roofY / 2, i], [0.6, roofY, 0.6], stone);
        }
        for (let i = -inner + 2; i < inner; i += 8) {
            addPrimitive(root, 'BannerRed', 'box', [i, 2.6, -inner], [3, 2.2, 0.08], red);
            addPrimitive(root, 'BannerBlue', 'box', [-inner, 2.6, i], [0.08, 2.2, 3], blue);
        }

        // a few objects in the sunlit courtyard
        addPrimitive(root, 'Plinth', 'box', [0, 0.5, 0], [3, 1, 3], yellow);
        addPrimitive(root, 'Sphere', 'sphere', [0, 2, 0], [2, 2, 2], stone);

        focusCamera([-10, 1.7, 10], [-10, 1.7, -6]);
    } else if (sceneName === 'gallery') {
        // a windowless room, lit by emissive panels only. One of them moves
        sunIntensity = 0;

        const white = createMat([0.8, 0.8, 0.8]);
        const dark = createMat([0.6, 0.58, 0.55]);
        const [w, h, l, t] = [12, 4, 16, 0.4];
        addPrimitive(root, 'Floor', 'box', [0, -t / 2, 0], [w + 2 * t, t, l + 2 * t], dark);
        addPrimitive(root, 'Ceiling', 'box', [0, h + t / 2, 0], [w + 2 * t, t, l + 2 * t], white);
        addPrimitive(root, 'WallL', 'box', [-w / 2 - t / 2, h / 2, 0], [t, h, l + 2 * t], white);
        addPrimitive(root, 'WallR', 'box', [w / 2 + t / 2, h / 2, 0], [t, h, l + 2 * t], white);
        addPrimitive(root, 'WallN', 'box', [0, h / 2, -l / 2 - t / 2], [w, h, t], white);
        addPrimitive(root, 'WallS', 'box', [0, h / 2, l / 2 + t / 2], [w, h, t], white);
        addPrimitive(root, 'Divider', 'box', [-2.5, h / 2, -1], [7, h, t], white);

        addPrimitive(root, 'PanelWarm', 'box', [-4, h - 0.05, -5], [2, 0.1, 1], createEmissive([1, 0.55, 0.2], 14));
        addPrimitive(
            root,
            'TubeBlue',
            'box',
            [w / 2 - 0.1, 2, -3],
            [0.06, 2.4, 0.06],
            createEmissive([0.15, 0.4, 1], 60)
        );
        const bar = addPrimitive(
            root,
            'BarPink',
            'box',
            [0, 1.6, 4],
            [0.1, 0.1, 2],
            createEmissive([1, 0.15, 0.5], 40)
        );
        movers.push((time) => bar.setLocalPosition(Math.sin(time * 0.6) * 4, 1.6, 3));

        addPrimitive(root, 'Plinth', 'box', [2.5, 0.5, 0], [1, 1, 1], white);
        addPrimitive(root, 'Sphere', 'sphere', [2.5, 1.6, 0], [1.2, 1.2, 1.2], white);
        addPrimitive(root, 'Block', 'box', [-3.5, 0.75, 3], [1.5, 1.5, 1.5], white);

        focusCamera([4.5, 1.8, 7], [-0.5, 1.4, -2]);
    } else if (sceneName === 'bistro' || sceneName === 'bistro-meshlets') {
        sunYaw = -120;
        sunIntensity = 3;
        // the ground receives about 6 times as much light from the sun as from a clear sky
        skyIntensity = 1.4;
        sun.light.shadowDistance = 100;
        sun.light.numCascades = 4;
        if (sceneName === 'bistro') {
            addBistro(root);
        } else {
            MESHLET_URLS[sceneName].forEach((url) => addMeshlets(root, url));
        }
        focusCamera([-14, 4, 8], [2, 2, -2]);
    } else if (sceneName === 'sponza-meshlets') {
        // the sun shines into the courtyard, and only bounced light reaches the galleries around it
        sunYaw = 100;
        sunIntensity = 4;
        skyIntensity = 1.4;
        sceneExposure = 2.5;
        sun.light.shadowDistance = 60;
        sun.light.numCascades = 4;
        MESHLET_URLS[sceneName].forEach((url) => addMeshlets(root, url));
        focusCamera([-9, 1.7, 0], [6, 3, 0]);
    } else {
        // 'room': open-fronted Cornell-style room (red left, green right, white elsewhere)
        sunYaw = -35;
        sunIntensity = 1.5;

        const groundMat = createMat([0.4, 0.4, 0.4], 0.95);
        const white = createMat([0.8, 0.8, 0.8], 0.9);
        const red = createMat([0.8, 0.1, 0.08], 0.9);
        const green = createMat([0.1, 0.7, 0.12], 0.9);
        const matte = createMat([0.9, 0.9, 0.9], 1.0);
        const glossy = createMat([0.9, 0.9, 0.9], 0.2);

        addPrimitive(root, 'Ground', 'plane', [0, 0, 0], [60, 1, 60], groundMat, false);

        const [cx, cy, cz] = [0, 2.5, -8];
        const [sx, sy, sz] = [10, 5, 10];
        const t = 0.2;

        addPrimitive(root, 'Floor', 'box', [cx, t / 2, cz], [sx, t, sz], white);
        addPrimitive(root, 'Ceiling', 'box', [cx, sy + t / 2, cz], [sx, t, sz], white);
        addPrimitive(root, 'BackWall', 'box', [cx, cy, cz - sz / 2 - t / 2], [sx, sy, t], white);
        addPrimitive(root, 'LeftWall', 'box', [cx - sx / 2 - t / 2, cy, cz], [t, sy, sz], red);
        addPrimitive(root, 'RightWall', 'box', [cx + sx / 2 + t / 2, cy, cz], [t, sy, sz], green);
        addPrimitive(root, 'Block', 'box', [cx - 2, 1.25, cz - 1.5], [2, 2.5, 2], white);

        addPrimitive(root, 'SphereMatte', 'sphere', [cx + 1, 0.7, cz + 1], [1.4, 1.4, 1.4], matte);
        addPrimitive(root, 'SphereGlossy', 'sphere', [cx + 3, 0.5, cz + 2.5], [1, 1, 1], glossy);
        addPrimitive(root, 'SphereOutside', 'sphere', [cx, 0.7, cz + sz / 2 + 2], [1.4, 1.4, 1.4], matte);

        // Interior omni fill light
        const point = new Entity('RoomOmni');
        point.addComponent('light', {
            type: 'omni',
            color: new Color(1, 0.95, 0.85),
            intensity: 1.2,
            range: 15,
            castShadows: true,
            shadowBias: 0.4,
            normalOffsetBias: 0.4,
            shadowResolution: 1024
        });
        point.setLocalPosition(cx, sy - 0.8, cz);
        root.addChild(point);

        // a wall which moves through the room, and the light with it
        const slider = addPrimitive(
            root,
            'Slider',
            'box',
            [cx + 2, 1.5, cz - 2],
            [0.2, 3, 3],
            createMat([0.15, 0.25, 0.8])
        );
        movers.push((time) => slider.setLocalPosition(cx + 2 + Math.sin(time * 0.5) * 2, 1.7, cz - 2));

        focusCamera([cx, 2.5, cz + 13], [cx, 1.5, cz]);
    }

    applyLighting();
};

// ACES darkens the shadows, and with them most of the indirect light, much more than AgX. Both
// compress the light to the range of an LDR display, so HDR output only scales it by the exposure
const defaultTonemapping = (hdr) => (hdr ? TONEMAP_LINEAR : TONEMAP_AGX);

// Default observer data
data.set('data', {
    scene: 'room',
    hdr: device.isHdr,
    hdrSupported: device.isHdr,
    lights: true,
    lamps: 1,
    flashlight: false,
    animate: true,
    timeOfDay: 10,
    exposure: 1.5,
    // the benchmark compares images, so needs them to have the same exposure
    autoExposure: !isBenchmark,
    tonemapping: defaultTonemapping(device.isHdr),
    enabled: true,
    debugMode: 'none',
    intensity: gi.intensity,
    bounce: gi.bounce,
    bounceAllocation: gi.bounceAllocation,
    patchSize: gi.patchSize,
    rays: gi.rays,
    guiding: gi.guiding,
    history: gi.history,
    downsample: gi.downsample,
    denoiseSteps: gi.denoiseSteps
});

const settings = [
    'enabled',
    'debugMode',
    'intensity',
    'bounce',
    'bounceAllocation',
    'patchSize',
    'rays',
    'guiding',
    'history',
    'downsample',
    'denoiseSteps'
];

// the format of the canvas is fixed, but its range can be limited to that of an LDR display
const applyHdr = () => {
    if (device.isHdr) {
        // internals of the WebGPU device, the engine has no API to change this
        const { canvasConfig, gpuContext } = /** @type {any} */ (device);
        canvasConfig.toneMapping.mode = data.get('data.hdr') ? 'extended' : 'standard';
        gpuContext.configure(canvasConfig);
    }
};

const applyData = () => {
    for (const name of settings) {
        gi[name] = data.get(`data.${name}`);
    }
    // the debug views show values, which are to stay comparable
    autoExposure.enabled = data.get('data.autoExposure') && data.get('data.debugMode') === 'none';
    cameraFrame.rendering.toneMapping = data.get('data.tonemapping');
    cameraFrame.update();
};

data.on('*:set', (path, value) => {
    if (path === 'data.scene') {
        buildScene(value);
    } else if (path === 'data.hdr') {
        applyHdr();
        data.set('data.tonemapping', defaultTonemapping(value));
    } else if (
        path === 'data.timeOfDay' ||
        path === 'data.exposure' ||
        path === 'data.lights' ||
        path === 'data.lamps' ||
        path === 'data.flashlight'
    ) {
        applyLighting();
    } else {
        applyData();
    }
});

let time = 0;
app.on('update', (dt) => {
    if (data.get('data.animate')) {
        time += dt;
        movers.forEach((move) => move(time));
    }
});

app.start();

buildScene(data.get('data.scene'));
applyData();

if (isBenchmark) {
    Object.assign(window, { giBenchmark: createBenchmark({ app, gi, cameraFrame, camera: cameraEntity, data }) });
}

export { app };
