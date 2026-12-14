// @config
//
// Tidal, an abandoned indoor water park. Right drag and WASD to explore. Press 1–5 for viewpoints.
// GPU-driven meshlets, virtual sun shadows, volumetric lighting and baked light probes.
// Press G to compare the probes with the room's uniform environment lighting.
//
// @flag WEBGL_DISABLED
// @flag WEBGPU_BARE_DISABLED

import {
    ADDRESS_CLAMP_TO_EDGE,
    AppBase,
    AppOptions,
    Asset,
    AssetListLoader,
    BinaryHandler,
    CUBEPROJ_BOX,
    CameraComponentSystem,
    CameraFrame,
    Color,
    ContainerHandler,
    DISPLAYFORMAT_HDR,
    Entity,
    FILLMODE_FILL_WINDOW,
    JsonHandler,
    Keyboard,
    LIGHTFALLOFF_INVERSESQUARED,
    LIGHTSHAPE_RECT,
    Layer,
    LightComponentSystem,
    MeshletShadowDemand,
    MeshletComponentSystem,
    Mouse,
    PIXELFORMAT_RGBA8,
    ProbeVolume,
    RenderComponentSystem,
    RESOLUTION_AUTO,
    SHADOW_PCSS_32F,
    SSAOTYPE_COMBINE,
    TONEMAP_ACES,
    TONEMAP_NONE,
    ScriptComponentSystem,
    ScriptHandler,
    TEXTUREPROJECTION_EQUIRECT,
    TEXTURETYPE_RGBP,
    Texture,
    TextureHandler,
    TouchDevice,
    Vec3,
    basisInitialize,
    createGraphicsDevice
} from 'playcanvas';
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';
import { Water } from 'playcanvas/scripts/esm/water.mjs';

import { CamcorderEffect } from 'examples/assets/scripts/misc/camcorder.mjs';
import { deviceType } from 'examples/context';

import { waterLevel } from './settings.mjs';

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('application-canvas'));
window.focus();

const params = new URLSearchParams(location.search);
// streamed textures are KTX2 / Basis
basisInitialize({
    glueUrl: './assets/wasm/basis/basis.wasm.js',
    wasmUrl: './assets/wasm/basis/basis.wasm.wasm',
    fallbackUrl: './assets/wasm/basis/basis.js'
});

const assets = {
    model: new Asset('Tidal', 'container', { url: './assets/meshlets/waterpark.glb' }),
    luts: new Asset('Area light LUTs', 'json', { url: './assets/json/area-light-luts.json' }),
    probes: new Asset('Indirect light', 'binary', { url: './assets/meshlets/waterpark-probes.bin' }),
    reflection: new Asset('Hall reflection', 'binary', { url: './assets/meshlets/waterpark-reflections.bin' }),
    ripples: new Asset('Ripples', 'texture', { url: './assets/textures/normal-map.png' })
};

const device = await createGraphicsDevice(canvas, {
    deviceTypes: [deviceType],
    antialias: false,
    displayFormat: params.get('hdr') === '0' ? undefined : DISPLAYFORMAT_HDR
});
device.maxPixelRatio = Math.min(window.devicePixelRatio, 2);

const createOptions = new AppOptions();
createOptions.graphicsDevice = device;
createOptions.mouse = new Mouse(document.body);
createOptions.keyboard = new Keyboard(window);
createOptions.touch = new TouchDevice(document.body);
createOptions.componentSystems = [
    CameraComponentSystem,
    LightComponentSystem,
    RenderComponentSystem,
    ScriptComponentSystem,
    MeshletComponentSystem
];
createOptions.resourceHandlers = [BinaryHandler, ContainerHandler, JsonHandler, ScriptHandler, TextureHandler];

const app = new AppBase(canvas);
app.init(createOptions);

app.setCanvasFillMode(FILLMODE_FILL_WINDOW);
app.setCanvasResolution(RESOLUTION_AUTO);

const resize = () => app.resizeCanvas();
window.addEventListener('resize', resize);
app.on('destroy', () => {
    window.removeEventListener('resize', resize);
});

const assetListLoader = new AssetListLoader(Object.values(assets), app.assets);
await new Promise((resolve, reject) => {
    assetListLoader.load(error => (error ? reject(error) : resolve()));
});

app.systems.meshlet.poolBytes = 256 * 1024 * 1024;
app.systems.meshlet.occlusion = true;
const hall = new Entity('Tidal');
hall.addComponent('meshlet', { asset: assets.model });
app.root.addChild(hall);

// The probes and the box-projected reflection share the bounds of the original hall.
// They are baked from the full resolution source before it is converted to meshlets.
const volume = ProbeVolume.deserialize(device, assets.probes.resource);
volume.enabled = params.get('gi') !== '0';
volume.visibility = true;
volume.leakReduction = true;
volume.reflectionOcclusion = false;
volume.shSharpening = true;
const reflection = new Texture(device, {
    name: 'Tidal reflections',
    width: 512,
    height: 512,
    format: PIXELFORMAT_RGBA8,
    type: TEXTURETYPE_RGBP,
    projection: TEXTUREPROJECTION_EQUIRECT,
    addressU: ADDRESS_CLAMP_TO_EDGE,
    addressV: ADDRESS_CLAMP_TO_EDGE,
    mipmaps: false,
    levels: [new Uint8Array(assets.reflection.resource)]
});
app.systems.meshlet.whenPlayable().then(() => {
    for (const director of app.systems.meshlet.directors) {
        for (const material of director.world.litMaterials) {
            volume.applyToMaterial(material);
            if (params.get('reflections') !== '0') {
                material.envAtlas = reflection;
                material.reflectivity = 1.6;
                material.cubeMapProjectionBox = volume.aabb;
                material.cubeMapProjection = CUBEPROJ_BOX;
            }
            material.update();
        }
    }
});
app.on('destroy', () => {
    volume.destroy();
    reflection.destroy();
});

const camera = new Entity('Camera');
camera.addComponent('camera', {
    clearColor: new Color(1.6, 1.95, 2.2),
    nearClip: 0.12,
    farClip: 100,
    fov: 63
});
camera.addComponent('script');
app.root.addChild(camera);
app.systems.meshlet.camera = camera.camera;
const controls = /** @type {CameraControls} */ (camera.script.create(CameraControls));
controls.moveSpeed = 4;
controls.moveFastSpeed = 12;
controls.moveSlowSpeed = 1;
// Keep a little smoothing for mouse input without a long glide after release.
controls.rotateDamping = 0.94;
controls.moveDamping = 0.94;
controls.zoomDamping = 0.94;
const views = [
    [new Vec3(-5.8, 1.78, 18.4), new Vec3(0, 3.65, -3)],
    [new Vec3(8.6, 4.6, 14), new Vec3(-3, 3.7, -2)],
    [new Vec3(-4, 7.4, -17), new Vec3(1, 2.3, 2)],
    [new Vec3(-8.95, 1.48, 16), new Vec3(-7.55, 1.65, 5)],
    [new Vec3(-13, 1.68, 19), new Vec3(-12, 2, -3)]
];
const camcorder = new CamcorderEffect(device, camera.camera.camera, params);
app.on('destroy', () => camcorder.destroy());
const selectView = (index) => {
    const [eye, target] = views[index] ?? views[0];
    camcorder.cut = true;
    controls.reset(target, eye);
};
selectView(Number(params.get('view')) - 1);
const onKey = (event) => {
    if (event.code === 'KeyG' && !event.repeat) volume.enabled = !volume.enabled;
    if (['1', '2', '3', '4', '5'].includes(event.key)) selectView(Number(event.key) - 1);
};
window.addEventListener('keydown', onKey);
app.on('destroy', () => window.removeEventListener('keydown', onKey));

app.scene.ambientLight = new Color(0.23, 0.35, 0.4);
// Long strip lights give the wet gallery floors sharp reflections even under the arcade.
const luts = assets.luts.resource;
app.setAreaLightLuts(luts.LTC_MAT_1, luts.LTC_MAT_2);
app.scene.lighting.areaLightsEnabled = true;
app.scene.lighting.shadowsEnabled = false;
app.scene.lighting.cookiesEnabled = false;
for (const side of [-1, 1]) {
    for (const z of [-24, -18, -12, 0, 12, 18, 24]) {
        if (side < 0 && z === 18) continue;
        const lamp = new Entity('Gallery strip');
        lamp.addComponent('light', {
            type: 'omni',
            shape: LIGHTSHAPE_RECT,
            color: new Color(0.75, 0.95, 1),
            intensity: 2.1,
            range: 14,
            falloffMode: LIGHTFALLOFF_INVERSESQUARED
        });
        lamp.setPosition(side * 12.9, 6.18, z);
        lamp.setLocalScale(0.26, 1, 3.16);
        app.root.addChild(lamp);
    }
}

const sun = new Entity('Sun');
sun.addComponent('light', {
    type: 'directional',
    color: new Color(1, 0.88, 0.68),
    intensity: 4.2,
    castShadows: false
});
const angle = (name, fallback) => {
    const value = Number(params.get(name) ?? fallback);
    return Number.isFinite(value) ? value : fallback;
};
sun.setEulerAngles(angle('pitch', 29), angle('yaw', -146), 0);
app.root.addChild(sun);
sun.light.shadowType = SHADOW_PCSS_32F;
sun.light.penumbraSize = 0.015;
sun.light.penumbraFalloff = 1;
sun.light.shadowBlockerSamples = 4;
sun.light.shadowSamples = 8;

const demand = new MeshletShadowDemand(device, camera.camera.camera, sun.light.light, 0, 512, 32, 1, 'virtual');
app.systems.meshlet.group.shadowDemand = demand;
demand.casters.virtual.temporal = true;

const frame = new CameraFrame(app, camera.camera);
frame.rendering.samples = 1;
frame.rendering.toneMapping = device.isHdr ? TONEMAP_NONE : TONEMAP_ACES;
if (params.get('tape') !== '0') {
    frame.addEffect(camcorder);
}
frame.taa.enabled = true;
frame.bloom.intensity = 0.035;
frame.vignette.intensity = 0.32;
frame.vignette.inner = 0.48;
frame.vignette.outer = 1.16;
frame.grading.enabled = true;
frame.grading.saturation = 0.88;
frame.grading.contrast = 1.04;
frame.grading.tint.set(0.96, 0.99, 1);
Object.assign(frame.ssao, {
    type: SSAOTYPE_COMBINE,
    radius: 1.2,
    intensity: 0.85,
    power: 1.6,
    randomize: true,
    samples: 16,
    scale: 1
});

// Fog requests its own receivers in the same virtual atlas as the visible surfaces.
if (params.get('fog') !== '0') {
    Object.assign(frame.volumetricFog, {
        light: sun.light,
        enabled: true,
        density: 0.016,
        heightBase: 0,
        heightFalloff: 0.045,
        anisotropy: 0.45,
        intensity: 0.83,
        ambientColor: new Color(0.46, 0.74, 0.76),
        ambientIntensity: 0.055,
        maxDistance: 65,
        steps: 48,
        scale: 0.5
    });
}
frame.update();

if (params.get('water') !== '0') {
    const layer = new Layer({ name: 'Pool' });
    app.scene.layers.insert(layer, app.scene.layers.getTransparentIndex(app.scene.layers.getLayerByName('World')) + 1);
    camera.camera.layers = [...camera.camera.layers, layer.id];
    const pool = new Entity('Pool');
    pool.addComponent('render', { type: 'plane', layers: [layer.id], castShadows: false });
    pool.setLocalPosition(0, waterLevel, 0);
    pool.setLocalScale(16, 1, 38);
    app.root.addChild(pool);
    pool.addComponent('script');
    pool.script.create(Water, {
        properties: {
            cameraEntity: camera,
            lightEntity: sun,
            normalMap: assets.ripples.resource,
            reflectionSource: 'planar',
            refraction: false,
            opacity: 0.96,
            fresnelPower: 3.5,
            clipBias: 0.01,
            depthEffects: false,
            shallowColor: new Color(0.09, 0.42, 0.41),
            deepColor: new Color(0.02, 0.2, 0.26),
            rippleTiling: 0.18,
            rippleSpeed: 0.018,
            bumpiness: 0.12,
            distortion: 0.024,
            waves: true,
            waveAmplitude: 0.005,
            swellAmplitude: 0.003
        }
    });
    // Water creates its planar camera on the first update.
    app.once('framerender', () => {
        const mirror = app.systems.camera.cameras.find(c => c !== camera.camera);
        if (mirror) {
            // A single-sample CameraFrame supplies linear depth for two-phase culling in the mirror too.
            const reflectionFrame = new CameraFrame(app, mirror);
            reflectionFrame.rendering.samples = 1;
            reflectionFrame.update();
            app.systems.meshlet.cameras = [camera.camera, mirror];

            // Water replaces its target on the next update after a resize. Release the passes
            // referencing the old texture before that happens, then bind the new target.
            const resizeMirror = device.on('resizecanvas', () => {
                if (reflectionFrame.enabled) {
                    reflectionFrame.enabled = false;
                    app.once('framerender', () => {
                        reflectionFrame.enabled = true;
                    });
                }
            });
            app.on('destroy', () => resizeMirror.off());
        }
    });
}
app.start();
