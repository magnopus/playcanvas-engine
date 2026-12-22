// @config
//
// OpenPBR Shader Playground Copyright 2024 Adobe. All rights reserved.
// Press 1–8 for the USD cameras or 9 for the fitted title view. Drag to orbit or use WASD and right drag to fly.
// OpenPBR meshlets. See assets/meshlets/README.md.
//
// @flag WEBGL_DISABLED
// @flag WEBGPU_BARE_DISABLED
// @flag HIDDEN

import {
    ADDRESS_CLAMP_TO_EDGE,
    AppBase,
    AppOptions,
    Asset,
    AssetListLoader,
    BinaryHandler,
    CameraComponentSystem,
    CameraFrame,
    Color,
    ContainerHandler,
    DISPLAYFORMAT_HDR,
    Entity,
    EnvLighting,
    FILLMODE_KEEP_ASPECT,
    FILTER_LINEAR,
    JsonHandler,
    Keyboard,
    LIGHTFALLOFF_INVERSESQUARED,
    LIGHTSHAPE_RECT,
    LIGHTSHAPE_SPHERE,
    LightComponentSystem,
    MESHLET_COLOR_MODE,
    MeshletComponentSystem,
    Mouse,
    PIXELFORMAT_RGBA8,
    Quat,
    RESOLUTION_AUTO,
    RenderComponentSystem,
    SSAOTYPE_COMBINE,
    ScriptComponentSystem,
    ScriptHandler,
    TONEMAP_ACES2,
    TONEMAP_AGX,
    TONEMAP_AGX_PUNCHY,
    TONEMAP_LINEAR,
    Texture,
    TextureHandler,
    TouchDevice,
    Vec3,
    basisInitialize,
    createGraphicsDevice
} from 'playcanvas';
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';

import { data, deviceType } from 'examples/context';

import { readPlaygroundMaterials } from './materials.mjs';

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('application-canvas'));
const params = new URLSearchParams(location.search);
const base = './assets/meshlets/openpbr/';
basisInitialize({
    glueUrl: './assets/wasm/basis/basis.wasm.js',
    wasmUrl: './assets/wasm/basis/basis.wasm.wasm',
    fallbackUrl: './assets/wasm/basis/basis.js'
});

const device = await createGraphicsDevice(canvas, {
    deviceTypes: [deviceType],
    antialias: false,
    displayFormat: params.get('hdr') === '0' ? undefined : DISPLAYFORMAT_HDR
});
device.maxPixelRatio = Math.min(window.devicePixelRatio, 2);
const options = new AppOptions();
options.graphicsDevice = device;
options.mouse = new Mouse(document.body);
options.keyboard = new Keyboard(window);
options.touch = new TouchDevice(document.body);
options.componentSystems = [
    CameraComponentSystem,
    LightComponentSystem,
    RenderComponentSystem,
    ScriptComponentSystem,
    MeshletComponentSystem
];
options.resourceHandlers = [BinaryHandler, ContainerHandler, JsonHandler, ScriptHandler, TextureHandler];
const app = new AppBase(canvas);
app.init(options);
// All eight USD film gates are 4:3. Fit the full frame on wide and portrait displays.
app.setCanvasResolution(RESOLUTION_AUTO, 1200, 900);
app.setCanvasFillMode(FILLMODE_KEEP_ASPECT);
Object.assign(canvas.style, { position: 'absolute', inset: '0', margin: 'auto' });

const assets = {
    sky: new Asset('Sky visibility', 'binary', { url: `${base}sky.bin` }),
    model: new Asset('Playground', 'container', { url: `${base}playground.glb` }),
    rig: new Asset('USD rig', 'json', { url: `${base}rig.json` }),
    dome: new Asset('Bonifacio', 'texture', { url: `${base}dome.hdr` }, { mipmaps: false }),
    luts: new Asset('Area light LUTs', 'json', { url: './assets/json/area-light-luts.json' })
};
const loader = new AssetListLoader(Object.values(assets), app.assets);
await new Promise((resolve, reject) => {
    loader.load((error) => (error ? reject(error) : resolve()));
});
/**
 * @typedef {{position: number[], rotation: number[]}} Transform
 * @typedef {Transform & {width: number, height: number, focalLength: number, clipping: number[], focus: number}} Shot
 * @typedef {Transform & {name: string, kind: string, color: number[], intensity: number, exposure: number, radius: number, width: number, height: number}} Emitter
 */
const rig = /** @type {{cameras: Shot[], lights: Emitter[], dome: Transform}} */ (assets.rig.resource);
const system = app.systems.meshlet;
system.poolBytes = 768 * 1024 * 1024;
// Stream full-resolution tiles only where the projected footprint warrants them.
system.maxFineTextureSize = 4096;
system.texturePoolBytes = (Number(params.get('texPool')) || 3072) * 1024 * 1024;
system.rasterMode = params.get('raster') === 'hybrid' ? 'hybrid' : 'hardware';
// Each world sees the four rectangular emitters and six cube faces for the LED.
system.group?.setShadowViewBudget(10);
system.shadows = true;
system.occlusion = true;
const skyBytes = /** @type {ArrayBuffer} */ (assets.sky.resource);
const [width, height, depth, x, y, z, step] = new Float32Array(skyBytes, 0, 7);
if (skyBytes.byteLength !== 28 + width * height * depth * 8) throw new Error('Invalid sky volume');
const sky = {
    origin: new Float32Array([x, y, z]),
    control: new Float32Array([step, Math.min(1, Math.max(0, Number(params.get('sky') ?? 1) || 0))]),
    texture: new Texture(device, {
        name: 'Meshlet sky visibility',
        width,
        height,
        depth: depth * 2,
        volume: true,
        format: PIXELFORMAT_RGBA8,
        mipmaps: false,
        minFilter: FILTER_LINEAR,
        magFilter: FILTER_LINEAR,
        addressU: ADDRESS_CLAMP_TO_EDGE,
        addressV: ADDRESS_CLAMP_TO_EDGE,
        addressW: ADDRESS_CLAMP_TO_EDGE,
        levels: [new Uint8Array(skyBytes, 28)]
    })
};
app.on('destroy', () => sky.texture.destroy());
/** @typedef {{ meshlets: { openPbrMaterials: object[], skyVisibility: typeof sky }[], data: { gltf: { extras: { openPBR: { sourceMetersPerUnit: number } } } } }} PlaygroundContainer */
const container = /** @type {typeof assets.model.resource & PlaygroundContainer} */ (assets.model.resource);
container.meshlets[0].openPbrMaterials = readPlaygroundMaterials(container.data.gltf);
container.meshlets[0].skyVisibility = sky;
const model = new Entity('Shader Playground');
model.addComponent('meshlet', { asset: assets.model, castShadows: true });
app.root.addChild(model);

const env = assets.dome.resource;
app.scene.skybox = EnvLighting.generateSkyboxCubemap(env);
// Preview lighting only. Keep this independent of directional visibility and exposure.
const skyIntensity = Number(params.get('skyboxIntensity') ?? 0.5);
app.scene.skyboxIntensity = Number.isFinite(skyIntensity) ? Math.min(2, Math.max(0, skyIntensity)) : 0.5;
const lighting = EnvLighting.generateLightingSource(env);
app.scene.envAtlas = EnvLighting.generateAtlas(lighting);
lighting.destroy();
// USD gives dome-to-world. PlayCanvas uploads an inverse matrix, but WGSL
// multiplies the direction on the left, transposing it back. Supply world-to-dome.
// The shader's X flip already matches OpenEXR longitude (+Z at the centre).
app.scene.skyboxRotation = new Quat().setFromEulerAngles(new Vec3(rig.dome.rotation)).invert();
const luts = /** @type {{LTC_MAT_1: number[], LTC_MAT_2: number[]}} */ (assets.luts.resource);
app.setAreaLightLuts(luts.LTC_MAT_1, luts.LTC_MAT_2);
app.scene.lighting.areaLightsEnabled = true;
app.scene.lighting.shadowAtlasResolution = 4096;
const { sourceMetersPerUnit } = container.data.gltf.extras.openPBR;
for (const light of rig.lights) {
    const sphere = light.kind === 'SphereLight';
    const entity = new Entity(light.name);
    // UsdLux normalize divides by the transformed surface area in stage units.
    // The exported dimensions are already in metres. LTC integrates the solid angle.
    const areaM2 = sphere ? 4 * Math.PI * light.radius ** 2 : light.width * light.height;
    const sourceArea = areaM2 / sourceMetersPerUnit ** 2;
    const intensity = (light.intensity * 2 ** light.exposure) / sourceArea;
    entity.addComponent('light', {
        type: sphere ? 'omni' : 'spot',
        shape: sphere ? LIGHTSHAPE_SPHERE : LIGHTSHAPE_RECT,
        color: new Color(light.color).gamma(),
        // Undo the legacy gamma curve for sub-unit intensities in Light._updateLinearColor.
        intensity: intensity < 1 ? intensity ** (1 / 2.2) : intensity,
        range: 8,
        innerConeAngle: 64,
        outerConeAngle: 78,
        falloffMode: LIGHTFALLOFF_INVERSESQUARED,
        castShadows: true,
        shadowBias: 0.1,
        normalOffsetBias: 0.002
    });
    entity.setPosition(new Vec3(light.position));
    entity.setEulerAngles(new Vec3(light.rotation));
    // USD emits down -Z, PlayCanvas down -Y.
    entity.rotateLocal(90, 0, 0);
    if (sphere) {
        const diameter = 2 * light.radius;
        entity.setLocalScale(diameter, diameter, diameter);
    } else {
        entity.setLocalScale(light.width, 1, light.height);
    }
    app.root.addChild(entity);
}

const camera = new Entity('Render camera');
camera.addComponent('camera', { nearClip: 0.2 });
camera.addComponent('script');
app.root.addChild(camera);
const cc = /** @type {CameraControls} */ (camera.script.create(CameraControls));
cc.moveSpeed = 0.5;
cc.moveFastSpeed = 2;
cc.moveSlowSpeed = 0.1;
const frame = new CameraFrame(app, camera.camera);
frame.rendering.samples = 1;
// Capture linear opaque colour for the meshlet transmission pass before compositing.
frame.rendering.sceneColorMap = true;
// Display presets affect the output transform only. Keep the authored dome and
// the linear transmission grabs identical across all three looks.
const sdrPresets = new Map([
    ['aces', TONEMAP_ACES2],
    ['agx', TONEMAP_AGX],
    ['punchy', TONEMAP_AGX_PUNCHY]
]);
const tone = params.get('tone') ?? 'aces';
const curve = sdrPresets.has(tone) ? tone : 'aces';
const preset = sdrPresets.get(curve) ?? TONEMAP_ACES2;
// Linear preserves highlights above SDR white on the float canvas.
frame.rendering.toneMapping = device.isHdr ? TONEMAP_LINEAR : preset;
frame.taa.enabled = true;
Object.assign(frame.ssao, {
    type: SSAOTYPE_COMBINE,
    radius: 0.08,
    intensity: 0.9,
    power: 1.5,
    samples: 16,
    randomize: true
});
// Bloom is filtered in linear scene units before exposure.
Object.assign(frame.bloom, {
    threshold: 0.25,
    intensity: 0.1,
    highQuality: true
});
// Keep the centre sharp and let the colour channels separate slightly at the edges.
frame.fringing.intensity = 7.3;
// Approximate the OpenPBR title image from screen landmarks in the 1280 x 720
// reference. Keep its horizontal framing on narrower canvases.
const titleView = {
    position: [0.343, 0.188, 0.947],
    rotation: [-6.65, 24.26, 0],
    width: 1280,
    height: 720,
    focalLength: 1312,
    focus: 1.08,
    clipping: [0.2, 100]
};
const shots = [...rig.cameras, titleView];
const shot = Math.max(1, Math.min(shots.length, parseInt(params.get('camera') ?? '9', 10) || 1));
const selectCamera = (index) => {
    const view = shots[index - 1];
    camera.camera.horizontalFov = view === titleView;
    const aperture = camera.camera.horizontalFov ? view.width : view.height;
    camera.camera.farClip = view.clipping[1];
    camera.camera.fov = (2 * Math.atan(aperture / (2 * view.focalLength)) * 180) / Math.PI;
    frame.update();
    const eye = new Vec3(view.position);
    camera.setPosition(eye);
    camera.setEulerAngles(new Vec3(view.rotation));
    cc.reset(camera.forward.clone().mulScalar(view.focus).add(eye), eye);
};
selectCamera(shot);
app.scene.exposure = 1.48;
data.set('data', {
    shot: String(shot),
    exposure: app.scene.exposure,
    output: device.isHdr ? 'HDR · Linear' : 'SDR',
    tone: curve,
    bloom: frame.bloom.intensity,
    bloomThreshold: frame.bloom.threshold,
    fringing: frame.fringing.intensity,
    skyboxIntensity: app.scene.skyboxIntensity,
    sky: sky.control[1],
    clusters: false
});
data.on('data.skyboxIntensity:set', (value) => {
    app.scene.skyboxIntensity = Number(value);
});
data.on('data.sky:set', (value) => {
    sky.control[1] = Number(value);
});
data.on('data.shot:set', (value) => selectCamera(Number(value)));
data.on('data.tone:set', (value) => {
    const selected = sdrPresets.get(value);
    if (!device.isHdr && selected !== undefined) {
        frame.rendering.toneMapping = selected;
        frame.update();
    }
});
data.on('data.exposure:set', (value) => {
    app.scene.exposure = value;
});
data.on('data.bloom:set', (value) => {
    frame.bloom.intensity = value;
    frame.update();
});
data.on('data.bloomThreshold:set', (value) => {
    frame.bloom.threshold = value;
    frame.update();
});
data.on('data.fringing:set', (value) => {
    frame.fringing.intensity = value;
    frame.update();
});
app.on('framerender', () => {
    const mode = data.get('data.clusters') ? MESHLET_COLOR_MODE.MESHLET : MESHLET_COLOR_MODE.LIT;
    for (const director of system.directors) {
        if (director.world.finalized) director.world.setColorMode(mode);
    }
});
const onKey = (event) => {
    if (/^[1-9]$/.test(event.key)) {
        if (data.get('data.shot') === event.key) selectCamera(Number(event.key));
        else data.set('data.shot', event.key);
    }
};
const resize = () => app.resizeCanvas();
window.addEventListener('keydown', onKey);
window.addEventListener('resize', resize);
app.on('destroy', () => {
    window.removeEventListener('keydown', onKey);
    window.removeEventListener('resize', resize);
    frame.destroy();
});
app.start();
