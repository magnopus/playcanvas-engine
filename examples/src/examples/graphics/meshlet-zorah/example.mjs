// @config
//
// The Zorah courtyard (NVIDIA RTX Kit sample geometry) as streamed meshlets (WebGPU only). The
// export carries geometry only, no textures, so the look comes from the lighting: a shadowed sun,
// an HDRI sky for ambient light, SSAO, and a stone / foliage / metal palette picked from the
// material names. Fly with WASD and mouse look; Shift/Ctrl changes speed. Needs a local bake, see
// examples/assets/meshlets/README.md.
//
// @flag WEBGL_DISABLED
// @flag WEBGPU_BARE_DISABLED
// @flag HIDDEN

// URL parameters:
//   ?scene=all|<name>|default  manifest in the bake folder: scene.<name>.json, or scene.json for
//                              `default` (default: all)
//   ?pool=<MiB>                geometry budget override
//   ?tint=0                    leave the materials as baked (white)
//   ?mountains=A,B,E|all       background terrain pieces to keep (default none)
//   ?view=start                begin at the manifest's start pose instead of the hero view
//   ?scale=<0.25..1>           scene render scale, TAA upscales to the output (default 0.6)
//   ?ssao=0                    start with SSAO off
//   ?taa=0                     start with TAA off (SSAO keeps one sampling pattern): repeatable
//                              frames for A/B screenshots and benchmarks
//   ?raster=hardware           rasterize every cluster in hardware (default: hybrid, small clusters in
//                              software where the device has the atomic-vec2u-min-max feature)
//   ?vsmRaster=hardware        rasterize virtual shadow pages with indexed draws (default: compute)
//   ?stencil=1                 give the scene target a stencil buffer and gate the hybrid raster's
//                              lit resolve by stencil, not by an EQUAL depth test
//   ?cache=0                   do not keep fetched bytes in an OPFS cache
//   ?cacheGiB=<n>              the cache's size limit (default 20; the whole scene is about 45)
//   ?prefetch=0                do not download geometry around the camera into the cache ahead of use
//   ?textures=0                skip the streamed textures, geometry only
//   ?threshold=<px>            DAG LOD error threshold in pixels (default 1)
//   ?minTriangle=<px>          solids stop refining below this triangle size (default 1.5, 0 = off)
//   ?worldMeshlets=<millions>  most meshlets per world (default 12); smaller splits into more worlds
//   ?basisWorkers=<n>          texture transcode workers (default min(cores - 1, 8))

import {
    ADDRESS_CLAMP_TO_EDGE,
    ADDRESS_REPEAT,
    AppBase,
    AppOptions,
    Asset,
    AssetListLoader,
    BLEND_NORMAL,
    ByteCache,
    CameraComponentSystem,
    CameraFrame,
    Color,
    ContainerHandler,
    EnvLighting,
    Entity,
    FILLMODE_FILL_WINDOW,
    FILTER_NEAREST,
    Keyboard,
    LightComponentSystem,
    MeshletComponentSystem,
    MeshletShadowDemand,
    OpfsByteStore,
    Mouse,
    PIXELFORMAT_RGBA8,
    Picker,
    Quat,
    RenderComponentSystem,
    RESOLUTION_AUTO,
    SSAOTYPE_COMBINE,
    SSAOTYPE_NONE,
    SHADOW_PCSS_32F,
    ScriptComponentSystem,
    TEXTURELOCK_READ,
    TEXTURETYPE_RGBE,
    TONEMAP_ACES2,
    TONEMAP_NONE,
    Texture,
    TextureHandler,
    TouchDevice,
    Vec3,
    basisInitialize,
    createGraphicsDevice,
    math
} from 'playcanvas';
import { CameraControls } from 'playcanvas/scripts/esm/camera-controls.mjs';

import { data, deviceType } from 'examples/context';

import { runLoadBenchmark, startLoadProbe } from './load-benchmark.mjs';

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('application-canvas'));
window.focus();

const params = new URLSearchParams(location.search);

// streamed textures are KTX2 / Basis
basisInitialize({
    glueUrl: './assets/wasm/basis/basis.wasm.js',
    wasmUrl: './assets/wasm/basis/basis.wasm.wasm',
    fallbackUrl: './assets/wasm/basis/basis.js',
    numWorkers: Number(params.get('basisWorkers')) || Math.min(navigator.hardwareConcurrency - 1, 8) || 4
});
const sceneDir = (params.get('dir') ?? 'zorah').replace(/[^\w.-]/g, '');
const sceneName = params.get('scene');
const manifestFile = sceneName === 'default' ? 'scene.json' : `scene.${(sceneName ?? 'all').replace(/[^\w.-]/g, '')}.json`;
const manifestUrl = new URL(`./assets/meshlets/${sceneDir}/${manifestFile}`, document.baseURI);
const response = await fetch(manifestUrl);
if (!response.ok) {
    throw new Error(
        `Cannot load Zorah (${response.status}) from ${manifestUrl.pathname}; see assets/meshlets/README.md.`
    );
}
const scene = await response.json();
if (scene.version !== 1 || !scene.entities?.length) {
    throw new Error('Invalid Zorah scene manifest.');
}

// The NVIDIA sample's own camera (zorah_main_public.v2.cfg): a view down the courtyard into the low
// warm light
const HERO = { position: [55.34, 6.45, 0.32], target: [46.38, 5.8, 0.53] };

// Zorah's neutral stone-terrace HDRI, shipped with the examples. The intensity scales the sky, and
// the sun light with it.
const HDRI = {
    url: './assets/hdri/pizzo_pernice_4k.hdr',
    intensity: 1.2,
    sunLuminance: 20
};

const device = await createGraphicsDevice(canvas, {
    deviceTypes: [deviceType],
    antialias: false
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
options.resourceHandlers = [ContainerHandler, TextureHandler];

const app = new AppBase(canvas);
app.init(options);

// ?benchmark=load: records the load timeline, see load-benchmark.mjs
const loadProbe = params.get('benchmark') === 'load' ? startLoadProbe(app, params) : null;

// Fetched bytes are kept in an OPFS cache, so a reload, or a page that left the pool, reads them from
// disk. While the network is idle the geometry around the camera is downloaded into it too. The whole
// scene is about 45 GB (5 of it the containers). The default keeps the most visible third of the pages,
// which covers over 90% of what other views across the scene need.
if (params.get('cache') !== '0' && OpfsByteStore.isSupported()) {
    // ?cacheChunk=<KiB> sets the storage granularity (default 256); a larger chunk is fewer file
    // operations per read, but a cold fetch is widened to whole chunks
    const chunkKiB = Number(params.get('cacheChunk')) || 256;
    const byteCache = new ByteCache(new OpfsByteStore(`zorah-${chunkKiB}`), {
        maxBytes: (Number(params.get('cacheGiB')) || 20) * 1024 * 1024 * 1024,
        chunkSize: chunkKiB * 1024,
        // whole files (the containers, the HDRI) are stored as one value each rather than as
        // chunks, so a container is read back in one read instead of ~80
        maxFileBytes: 1024 * 1024
    });
    app.loader.byteCache = byteCache;
    app.systems.meshlet.byteCache = byteCache;
    if (params.get('prefetch') !== '0') app.systems.meshlet.prefetchBytes = Infinity;
    // ask the browser not to evict it under storage pressure
    navigator.storage.persist?.().catch(() => {});
}
app.setCanvasFillMode(FILLMODE_FILL_WINDOW);
app.setCanvasResolution(RESOLUTION_AUTO);
const resize = () => app.resizeCanvas();
window.addEventListener('resize', resize);
app.on('destroy', () => window.removeEventListener('resize', resize));

// the manifests' budgets only cover the bake's size, too little for the larger scenes
const defaultPoolMiB = sceneName === 'default' ? (scene.meshletPoolMiB ?? 4096) : 16384;
app.systems.meshlet.poolBytes = (Number(params.get('pool')) || defaultPoolMiB) * 1024 * 1024;
app.systems.meshlet.texturePoolBytes = (Number(params.get('texPool')) || 2048) * 1024 * 1024;
app.systems.meshlet.maxFineTextureSize = Number(params.get('maxTex')) || 4096;
// ?worldMeshlets=<millions> splits the scene into worlds of at most that many meshlets: each
// world has its own page pool, which one storage buffer caps at the device limit (2 GB)
if (params.get('worldMeshlets')) {
    app.systems.meshlet.maxWorldMeshlets = Number(params.get('worldMeshlets')) * 1024 * 1024;
}
// growing a pool of gigabytes stalls frames for hundreds of milliseconds: take it all at load
app.systems.meshlet.preallocatePagePool = params.get('prealloc') !== '0';
app.systems.meshlet.occlusion = true;
app.systems.meshlet.cssPixels = true;
// Zorah's solids are dense enough that error alone draws most of them with triangles far smaller
// than a pixel. Stopping at a triangle size instead pays for one error threshold for everything,
// finer than the solids' default of four times the foliage's, which keeps near surfaces crisp.
app.systems.meshlet.bucketThresholdScales = [1, 1, 1];
app.systems.meshlet.deferRebuildWhileLoading = true;
// the experimental software rasterizer for small clusters; ?raster=hardware turns it off
app.systems.meshlet.rasterMode = params.get('raster') === 'hardware' ? 'hardware' : 'hybrid';

// Manifest model URLs are relative to assets/meshlets, not the manifest directory.
const assetBase = new URL('../', manifestUrl);
const assets = new Map();
for (const entry of scene.entities) {
    for (const model of entry.models) {
        const url = new URL(model.url, assetBase).href;
        if (!assets.has(url)) {
            assets.set(url, new Asset(model.name, 'container', { url }));
        }
    }
}
const hdriAsset = new Asset('hdri', 'texture', { url: HDRI.url }, { mipmaps: false });
await new Promise((resolve, reject) => {
    new AssetListLoader([...assets.values(), hdriAsset], app.assets).load((error) => {
        if (error) reject(error);
        else resolve();
    });
});

/**
 * Splits an RGBE equirect into the sky and its sun: a copy with every texel's luminance clamped,
 * which takes the sun disk out of it, and the direction, colour and irradiance of the light the
 * clamp removed. The directional light supplies the sun, so in the env-atlas the disk would light
 * everything a second time (three quarters of this HDRI's energy is in it).
 *
 * @param {Texture} source - The RGBE equirect.
 * @param {number} maxLuminance - The luminance to clamp to.
 * @returns {{ sky: Texture, toSun: Vec3, color: Color, irradiance: number }} The clamped copy, and
 * the removed light: its direction, its colour normalized to a maximum of 1, and its irradiance.
 */
const splitSun = (source, maxLuminance) => {
    const src = source.lock({ mode: TEXTURELOCK_READ });
    source.unlock();
    const dst = new Uint8Array(src);
    const { width, height } = source;
    const removed = [0, 0, 0];
    const toSun = new Vec3();
    for (let y = 0; y < height; y++) {
        // texel rows run from straight up to straight down, columns around atan(x, z)
        const elevation = (0.5 - (y + 0.5) / height) * Math.PI;
        const solidAngle = Math.cos(elevation) * (Math.PI / height) * ((2 * Math.PI) / width);
        for (let x = 0; x < width; x++) {
            const i = (y * width + x) * 4;
            const e = dst[i + 3];
            if (!e) continue;
            const f = 2 ** (e - 136);
            const lum = (0.2126 * dst[i] + 0.7152 * dst[i + 1] + 0.0722 * dst[i + 2]) * f;
            if (lum <= maxLuminance) continue;

            // the light above the clamp, weighted by the texel's solid angle
            const cut = (1 - maxLuminance / lum) * f * solidAngle;
            removed[0] += dst[i] * cut;
            removed[1] += dst[i + 1] * cut;
            removed[2] += dst[i + 2] * cut;
            const azimuth = (((x + 0.5) / width) * 2 - 1) * Math.PI;
            const weight = (lum - maxLuminance) * solidAngle;
            toSun.x += Math.cos(elevation) * Math.sin(azimuth) * weight;
            toSun.y += Math.sin(elevation) * weight;
            toSun.z += Math.cos(elevation) * Math.cos(azimuth) * weight;

            const k = (maxLuminance / lum) * f;
            const r = dst[i] * k,
                g = dst[i + 1] * k,
                b = dst[i + 2] * k;
            const exponent = Math.floor(Math.log2(Math.max(r, g, b))) + 1;
            const scale = 256 / 2 ** exponent;
            dst[i] = r * scale;
            dst[i + 1] = g * scale;
            dst[i + 2] = b * scale;
            dst[i + 3] = exponent + 128;
        }
    }
    // the skybox and the env-atlas look the equirect up with x mirrored
    toSun.x = -toSun.x;
    const peak = Math.max(...removed);
    return {
        sky: new Texture(device, {
            name: 'hdri-sky',
            width,
            height,
            format: PIXELFORMAT_RGBA8,
            type: TEXTURETYPE_RGBE,
            addressU: ADDRESS_REPEAT,
            addressV: ADDRESS_CLAMP_TO_EDGE,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST,
            mipmaps: false,
            levels: [dst]
        }),
        toSun: toSun.normalize(),
        color: new Color(removed[0] / peak, removed[1] / peak, removed[2] / peak),
        irradiance: 0.2126 * removed[0] + 0.7152 * removed[1] + 0.0722 * removed[2]
    };
};

// The HDRI is the visible sky, sun disk included, and lights the scene through its env-atlas in
// place of a flat ambient, without its sun. The sun light replaces that, in the disk's direction
// and colour. A surface lit by the disk would receive albedo * irradiance / pi, and the light gives
// albedo * intensity, so its intensity is the irradiance / pi, at the sky's scale.
const hdri = hdriAsset.resource;
const SUN = splitSun(hdri, HDRI.sunLuminance);
app.scene.skybox = EnvLighting.generateSkyboxCubemap(hdri);
const lightingSource = EnvLighting.generateLightingSource(SUN.sky);
app.scene.envAtlas = EnvLighting.generateAtlas(lightingSource);
lightingSource.destroy();
SUN.sky.destroy();
app.scene.skyboxIntensity = HDRI.intensity;
app.scene.ambientLight = new Color(0, 0, 0);
app.on('destroy', () => {
    app.scene.skybox?.destroy();
    app.scene.envAtlas?.destroy();
});

/**
 * Small deterministic variation per material name, so neighbouring parts that share a base
 * colour still read as separate pieces.
 *
 * @param {string} name - Material name.
 * @returns {number} A value in [-1, 1].
 */
const nameJitter = (name) => {
    let h = 2166136261;
    for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
    return ((h >>> 0) % 2001) / 1000 - 1;
};

// [pattern, linear base colour, metallic, roughness, jitter]; the first match wins. Everything
// else is limestone. These are an art-directed guess from the names: the export has no textures.
const PALETTE = [
    [/Mirror|Emissive|Glass|StainedGlass|WaterMID/i, null],
    [/Gold|Gilt/i, [0.8, 0.5, 0.12], 1, 0.28, 0.1],
    [/Copper|RoofOxid/i, [0.1, 0.28, 0.22], 0.6, 0.5, 0.1],
    [/Mountains/i, [0.22, 0.19, 0.16], 0, 1, 0.1],
    [
        /Bush|Leaves|Leaf|Grass|Hedge|Flower|Plant|Palm|Dryopteris|Dypsis|Howea|Strelitzia|Moss/i,
        [0.045, 0.11, 0.03],
        0,
        0.7,
        0.35
    ],
    [/Bark|Trunk|Root|Branch|Stem|Firewood|Wood/i, [0.1, 0.065, 0.04], 0, 0.85, 0.2],
    [/Soil|Dirt|Dry|Mud/i, [0.07, 0.05, 0.035], 0, 1, 0.15],
    [/Metal|Iron|Grate|Rail|Gate|Frame|Lamp|Armour|Spitzer|Jensen/i, [0.035, 0.035, 0.04], 0.85, 0.42, 0.1],
    [/DarkGrey/i, [0.06, 0.06, 0.065], 0, 0.35, 0.05],
    [/StoneFloor|Tile|Floor/i, [0.26, 0.21, 0.16], 0, 0.75, 0.08],
    [/Marble/i, [0.42, 0.4, 0.37], 0, 0.3, 0.05],
    [/Roof|Ceiling|Cupola|Dome/i, [0.24, 0.19, 0.14], 0, 0.7, 0.12],
    [/Candle|Incense|Tarp|Awning|Cloth|Banner|Cape|Ribbon|Kite|Flag/i, [0.4, 0.09, 0.07], 0, 0.9, 0.3]
];
const HIDDEN = /EasyFog|Subuvreflections/i;
const LIMESTONE = [0.3, 0.245, 0.18];

/**
 * Writes the palette into a resource's baked material table, before the world uploads it.
 *
 * @param {object} resource - The container's meshlet resource and glTF data.
 * @param {object} resource.meshlets - Parsed meshlet resources.
 * @param {object} resource.data - The parsed glTF.
 */
const tintMaterials = (resource) => {
    const meshlet = resource.meshlets?.[0];
    const table = meshlet?.materialTable;
    const materials = resource.data?.materials;
    // record layout (MATERIAL_RECORD): rgba base colour at 0, metallic at 8, roughness at 9
    if (!table || !materials || materials.length < meshlet.materialCount) {
        console.warn('Zorah: cannot tint', {
            table: !!table,
            materials: materials?.length,
            count: meshlet?.materialCount
        });
        return;
    }
    const f32 = new Float32Array(table.buffer, table.byteOffset, table.length);
    for (let i = 0; i < meshlet.materialCount; i++) {
        const name = materials[i]?.name ?? '';
        const record = i * 32;
        // fog and reflection cards are effects for the sample's own renderer, and draw as opaque
        // white sheets here: alpha 0 under an alpha mask discards them
        if (HIDDEN.test(name)) {
            f32[record + 3] = 0;
            table[record + 11] |= 2; // MATERIAL_FLAG_ALPHA_MASK
            continue;
        }
        const hit = PALETTE.find(([pattern]) => pattern.test(name));
        if (hit && !hit[1]) continue;
        const [, color = LIMESTONE, metallic = 0, roughness = 0.8, jitter = 0.08] = hit ?? [];
        // decals sit on other surfaces, so they take the surface colour exactly
        const k = /Decal/i.test(name) ? 1 : 1 + jitter * nameJitter(name);
        f32[record] = color[0] * k;
        f32[record + 1] = color[1] * k;
        f32[record + 2] = color[2] * k;
        f32[record + 8] = metallic;
        f32[record + 9] = roughness;
    }
};
// The background terrain tiles (MI_Mountains_Background_<L>1) are dropped by default, as they do
// not fit the pool next to the courtyard and the HDRI supplies the horizon. ?mountains=all keeps all
// but the F1 tiles, whose surface cuts through the courtyard.
const mountainParam = (params.get('mountains') ?? 'none').toUpperCase();
const keepMountains = new Set((mountainParam === 'ALL' ? 'A,B,C,D,E,G' : mountainParam).split(','));
for (const asset of assets.values()) {
    const resource = asset.resource.meshlets?.[0];
    const materials = asset.resource.data?.materials;
    if (!resource || !materials) continue;
    const letters = resource.primitives.map((p) =>
        /Mountains_Background_([A-Z])/i.exec(materials[p.materialIndex]?.name ?? '')?.[1]?.toUpperCase()
    );
    resource.instances = resource.instances.filter((primIndex) => {
        const letter = letters[primIndex];
        return !letter || keepMountains.has(letter);
    });
}
// ?textures=0 drops the streamed textures before the worlds are built, to measure geometry alone:
// no texture arrays are created or fetched, and every material slot is marked absent so the
// shading falls back to the material factors (the palette below then applies)
if (params.get('textures') === '0') {
    for (const asset of assets.values()) {
        const meshlet = asset.resource.meshlets?.[0];
        if (!meshlet?.textureManifest) continue;
        meshlet.textureManifest = null;
        const table = meshlet.materialTable;
        if (!table) continue;
        // record layout (MATERIAL_RECORD): flags at 11 with slot-present bits 8-11, slot words 12-15
        for (let record = 0; record < table.length; record += 32) {
            table[record + 11] &= ~0xF00;
            for (let s = 0; s < 4; s++) table[record + 12 + s] = 0xFFFF; // MATERIAL_SLOT_ABSENT
        }
    }
}
if (params.get('tint') !== '0') {
    const forceTint = params.get('tint') === '1';
    for (const asset of assets.values()) {
        const hasTextures = Boolean(asset.resource.meshlets?.[0]?.textureManifest?.arrays?.length);
        if (forceTint || !hasTextures) tintMaterials(asset.resource);
    }
}

/**
 * The blended surfaces draw through the ordinary renderer with the export's bare glTF material,
 * an opaque white. Fog and reflection cards are dropped, and untextured water and glass get a
 * translucent look.
 *
 * @param {Entity} root - The instantiated render entity.
 */
const styleInlineSurfaces = (root) => {
    const seen = new Set();
    for (const render of root.findComponents('render')) {
        const instances = render.meshInstances;
        if (instances.length && instances.every((mi) => HIDDEN.test(mi.material.name))) {
            render.enabled = false;
            continue;
        }
        for (const { material } of instances) {
            if (seen.has(material)) continue;
            seen.add(material);
            const water = /Water/i.test(material.name);
            if (!water && !/Glass/i.test(material.name)) continue;
            // a bake that keeps inline surfaces' textures (stained glass) brings its own look
            if (material.diffuseMap) continue;
            material.diffuse = water ? new Color(0.02, 0.12, 0.15) : new Color(0.7, 0.8, 0.85);
            material.metalness = 0;
            material.gloss = 0.95;
            material.opacity = water ? 0.75 : 0.25;
            material.blendType = BLEND_NORMAL;
            material.depthWrite = false;
            material.update();
        }
    }
};

/**
 * @param {Entity} entity - The entity to place.
 * @param {object} transform - The manifest transform.
 * @param {[number, number, number]} transform.position - Local position.
 * @param {[number, number, number, number]} transform.rotation - Local quaternion.
 * @param {[number, number, number]} transform.scale - Local scale.
 */
function setTransform(entity, transform) {
    entity.setLocalPosition(...transform.position);
    entity.setLocalRotation(...transform.rotation);
    entity.setLocalScale(...transform.scale);
}

const entities = new Map();
for (const entry of scene.entities) {
    if (entities.has(entry.id)) {
        throw new Error(`Duplicate Zorah entity ${entry.id}.`);
    }
    const entity = new Entity(entry.name);
    setTransform(entity, entry);
    entities.set(entry.id, entity);
    for (const model of entry.models) {
        const asset = assets.get(new URL(model.url, assetBase).href);
        const child = new Entity(model.name);
        setTransform(child, model);
        child.enabled = model.visible;
        child.addComponent('meshlet', { asset, castShadows: model.shadowCaster });
        // Blended surfaces remain inline for the ordinary sorted forward renderer.
        if (asset.resource.renders.some((render) => render.resource.meshes.length > 0)) {
            const inline = asset.resource.instantiateRenderEntity({ skipBlendedShadowCasters: true });
            styleInlineSurfaces(inline);
            child.addChild(inline);
        }
        entity.addChild(child);
    }
}
for (const entry of scene.entities) {
    const parent = entry.parentId === null ? app.root : entities.get(entry.parentId);
    if (!parent) {
        throw new Error(`Missing Zorah parent ${entry.parentId}.`);
    }
    parent.addChild(entities.get(entry.id));
}

// Virtual pages supply the sun's visibility, without a static map or cascades.
const sun = new Entity('Sun');
sun.addComponent('light', {
    type: 'directional',
    color: SUN.color,
    intensity: (SUN.irradiance / Math.PI) * HDRI.intensity,
    castShadows: false
});
// a directional light shines down its local -Y, so +Y points at the sun
sun.setRotation(sun.getRotation().setFromDirections(Vec3.UP, SUN.toSun));
app.root.addChild(sun);
const sunLight = sun.light;
if (params.get('pcss') === '1') {
    sunLight.shadowType = SHADOW_PCSS_32F;
    // Angular radius of the sun in radians for linear contact hardening.
    sunLight.penumbraSize = Math.max(0, Number(params.get('penumbra') ?? 0.00465) || 0);
    sunLight.penumbraFalloff = Math.max(1, Number(params.get('falloff')) || 1);
    sunLight.shadowBlockerSamples = Math.min(64, Math.max(0, Number(params.get('blockers') ?? 16) | 0));
    sunLight.shadowSamples = Math.min(64, Math.max(1, Number(params.get('samples') ?? 16) | 0));
}

const camera = new Entity('Camera');
camera.addComponent('camera', {
    clearColor: new Color(0.45, 0.6, 0.8),
    fov: 60,
    nearClip: 0.05,
    farClip: scene.farClip
});
camera.addComponent('script');
app.root.addChild(camera);
const controls = /** @type {CameraControls} */ (camera.script.create(CameraControls));
Object.assign(controls, { moveSpeed: 4, moveFastSpeed: 20, moveSlowSpeed: 1 });

/**
 * @param {number[]} position - Eye position.
 * @param {number[]} target - Point to look at.
 */
const lookFrom = (position, target) => {
    const eye = new Vec3(...position);
    camera.setPosition(eye);
    camera.lookAt(new Vec3(...target));
    controls.reset(new Vec3(...target), eye);
};
if (params.get('view') === 'start') {
    // look along the start pose's forward axis
    const start = new Vec3(...scene.start.position);
    const forward = new Quat(...(scene.start.rotation ?? [0, 0, 0, 1])).transformVector(new Vec3(0, 0, -10));
    lookFrom(scene.start.position, start.clone().add(forward).toArray());
} else {
    lookFrom(HERO.position, HERO.target);
}

// CameraFrame supplies the scene-depth attachment the two-phase occlusion reads, and the
// compose-pass effects that stand in for the missing material detail.
// Virtual lighting is the default. Explicit diagnostic modes isolate the earlier passes.
const casterMode = params.get('shadowCasters');
const diagnostic = casterMode === 'levels' || casterMode === 'compare' || casterMode === 'bounds' || casterMode === 'levelBounds' ||
    casterMode === 'raster' || casterMode === 'rasterSphere'
    ? casterMode : casterMode === '1';
const probeCasters = diagnostic || (params.get('shadowDemand') === '1' ? false : 'virtual');
const shadowDemand = (probeCasters || params.get('shadowDemand') === '1') && device.isWebGPU
    ? new MeshletShadowDemand(
        device, camera.camera.camera, sunLight.light, Number(params.get('shadowdist')) || 0,
        params.get('shadowSlots') === '192' ? 192 : 512,
        params.get('shadowUpdates') === '64' ? 64 : 32,
        params.get('shadowPitch') === '2' ? 2 : 1,
        probeCasters
    )
    : null;
if (shadowDemand) {
    app.systems.meshlet.group.shadowDemand = shadowDemand;
    // ?vsmRaster=hardware rasterizes the shadow pages with indexed draws instead of the compute raster
    if (shadowDemand.casters?.raster && params.get('vsmRaster') === 'hardware') shadowDemand.casters.raster.rasterMode = 'hardware';
    if (shadowDemand.casters?.virtual) {
        shadowDemand.casters.virtual.enabled = params.get('shadows') !== '0';
        shadowDemand.casters.virtual.temporal = params.get('pcssTemporal') === '1';
    }
}

const cameraFrame = new CameraFrame(app, camera.camera);
cameraFrame.rendering.samples = 1;
// ?stencil=1: a stencil buffer, which gates the hybrid raster's lit resolve by stencil
cameraFrame.rendering.stencil = params.get('stencil') === '1';
if (cameraFrame.rendering.stencil && app.systems.meshlet.group) app.systems.meshlet.group.swShadeMode = 'stencil';
// an HDR canvas takes the scene values as they are, tone mapping would clip them
cameraFrame.rendering.toneMapping = device.isHdr ? TONEMAP_NONE : TONEMAP_ACES2;
cameraFrame.bloom.enabled = false;
const taaOn = params.get('taa') !== '0';
cameraFrame.taa.enabled = taaOn;
// transmissive glass (Bistro) refracts the scene colour: without the grab it samples the engine's
// pink missing-texture substitute. A manifest without glass skips the per-frame copy.
cameraFrame.rendering.sceneColorMap = !!scene.sceneColorMap;
// The scene renders at a fraction of the output and TAA accumulates the jittered frames back to full
// resolution, so the meshlet raster, the lit shading and the HZB all run on fewer pixels (the DAG
// cut measures against the scaled scene target too). ?scale=1 renders at full resolution, as does
// the scene with TAA off: nothing else upscales it.
const renderScale = math.clamp(parseFloat(params.get('scale') ?? '0.6') || 0.6, 0.25, 1);
cameraFrame.rendering.renderTargetScale = taaOn ? renderScale : 1;
cameraFrame.taa.upscale = taaOn && renderScale < 1;
cameraFrame.rendering.sharpness = taaOn && renderScale < 1 ? 0.5 : 0;
// SSAO in combine mode: the meshlet material does not sample the AO texture the 'lighting' mode
// relies on. A lower power than the default keeps the carving's creases from crushing to black.
const ssaoOn = params.get('ssao') !== '0';
const SSAO = { radius: 0.6, intensity: 0.6, power: 1.5 };
Object.assign(cameraFrame.ssao, {
    type: ssaoOn ? SSAOTYPE_COMBINE : SSAOTYPE_NONE,
    ...SSAO,
    // a new sampling pattern each frame, which TAA averages away: the fixed per-pixel noise
    // otherwise survives the blur as a pattern on the carving
    randomize: taaOn,
    samples: 16,
    scale: 1
});
cameraFrame.update();
app.on('destroy', () => cameraFrame.destroy());

// orbit pivot: the world point under the screen centre, picked once when an orbit drag starts.
// The pick runs from postrender, as meshlet draw args are cleared at the end of each frame.
const picker = new Picker(app, Math.round(device.width * 0.5), Math.round(device.height * 0.5), true);
const pivotTarget = new Vec3();
let pickRequested = false;
let pickInFlight = false;
window.addEventListener('pointerdown', (e) => {
    if (e.button === 0 || e.button === 1) pickRequested = true;
});
app.on('destroy', () => picker.destroy());
app.on('postrender', () => {
    if (!pickRequested || pickInFlight) return;
    pickRequested = false;
    pickInFlight = true;
    picker.prepare(camera.camera, app.scene, [app.scene.layers.getLayerByName('World')]);
    picker
        .getWorldPointAsync(picker.width * 0.5, picker.height * 0.5)
        .then((point) => {
            if (point) {
                pivotTarget.copy(point);
                controls.focusPoint = pivotTarget;
            }
        })
        .finally(() => {
            pickInFlight = false;
        });
});

data.set('data', {
    threshold: Number(params.get('threshold')) || 1,
    minTriangle: Number(params.get('minTriangle') ?? 1.5) || 0,
    sunIntensity: sun.light.intensity,
    skyIntensity: app.scene.skyboxIntensity,
    shadows: params.get('shadows') !== '0',
    ssao: ssaoOn,
    ssaoRadius: SSAO.radius,
    ssaoIntensity: SSAO.intensity,
    ssaoPower: SSAO.power,
    taa: taaOn,
    renderScale,
    occlusion: true,
    occlusionAdmission: true,
    teleport: 'hero',
    stats: '',
    statsRoots: '',
    statsDemand: '',
    statsPressure: '',
    statsPages: '',
    statsDisk: ''
});
app.systems.meshlet.dagPixelThreshold = data.get('data.threshold');
app.systems.meshlet.minTrianglePixels = data.get('data.minTriangle');

data.on('data.threshold:set', (/** @type {number} */ value) => {
    app.systems.meshlet.dagPixelThreshold = value;
});
data.on('data.minTriangle:set', (/** @type {number} */ value) => {
    app.systems.meshlet.minTrianglePixels = value;
});
data.on('data.sunIntensity:set', (/** @type {number} */ value) => {
    sun.light.intensity = value;
});
data.on('data.skyIntensity:set', (/** @type {number} */ value) => {
    app.scene.skyboxIntensity = value;
});
data.on('data.shadows:set', (/** @type {boolean} */ value) => {
    if (shadowDemand?.casters?.virtual) shadowDemand.casters.virtual.enabled = value;
});
data.on('data.ssao:set', (/** @type {boolean} */ value) => {
    cameraFrame.ssao.type = value ? SSAOTYPE_COMBINE : SSAOTYPE_NONE;
    cameraFrame.update();
});
for (const key of ['Radius', 'Intensity', 'Power']) {
    data.on(`data.ssao${key}:set`, (/** @type {number} */ value) => {
        cameraFrame.ssao[key.toLowerCase()] = value;
        cameraFrame.update();
    });
}
// upscaling is part of the TAA resolve, so without TAA a reduced scale is a bilinear stretch
const applyResolution = () => {
    const taa = data.get('data.taa');
    const scale = taa ? data.get('data.renderScale') : 1;
    cameraFrame.taa.enabled = taa;
    cameraFrame.ssao.randomize = taa;
    cameraFrame.taa.upscale = taa && scale < 1;
    cameraFrame.rendering.renderTargetScale = scale;
    cameraFrame.rendering.sharpness = scale < 1 ? 0.5 : 0;
    cameraFrame.update();
};
data.on('data.taa:set', applyResolution);
data.on('data.renderScale:set', applyResolution);
data.on('data.occlusion:set', (/** @type {boolean} */ value) => {
    app.systems.meshlet.occlusion = value;
});
data.on('data.occlusionAdmission:set', (/** @type {boolean} */ value) => {
    app.systems.meshlet.occlusionAdmission = value;
});
data.on('data.teleport:set', (/** @type {string} */ name) => {
    if (name === 'hero') {
        lookFrom(HERO.position, HERO.target);
        return;
    }
    const spot = scene.teleports?.find((t) => t.name === name);
    if (!spot) return;
    // keep looking along the current heading from the new spot
    const forward = camera.forward.clone();
    lookFrom(spot.position, new Vec3(...spot.position).add(forward).toArray());
});

// Budget readout, once a second, summed over the meshlet worlds. It shows which limit a coarse
// view is running into: instances the root budget rejected (missing), the cut's index demand
// against the budget (LOD pressure coarsens everything), or pages still streaming in. Occlusion
// does not reduce the first two: roots are admitted, and demand counted, before the occlusion test.
const count = (/** @type {number} */ n) =>
    n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)}k` : `${n}`;
const sum3 = (/** @type {number[]} */ a) => a[0] + a[1] + a[2];
let statsAt = 0;
app.on('update', () => {
    const time = performance.now();
    if (time - statsAt < 1000) return;
    statsAt = time;
    const budget = {
        worlds: 0,
        admitted: 0,
        rejected: 0,
        rejectedInstances: 0,
        unready: 0,
        candidates: 0,
        subpixel: 0,
        occluded: 0,
        demand: 0,
        capacity: 0,
        ceiling: 0,
        pressure: 1,
        drawn: 0,
        resident: 0,
        slots: 0,
        missing: 0,
        rootShortfall: 0
    };
    for (const director of app.systems.meshlet.directors) {
        const view = director.views?.values().next().value;
        if (!view) continue;
        const roots = view.lastRoots;
        budget.worlds++;
        budget.admitted += sum3(roots.admitted);
        budget.rejected += sum3(roots.rejected);
        budget.rejectedInstances += roots.rejectedInstances;
        budget.unready += roots.unready;
        budget.candidates += roots.candidates;
        budget.subpixel += roots.subpixel;
        budget.occluded += roots.occluded;
        budget.demand += view.lastDemand ? sum3(view.lastDemand.indices) : 0;
        budget.capacity += view.indexTotal();
        budget.ceiling += view.indexShare > 0 ? view.indexShare : director.world.indexCeiling;
        budget.pressure = Math.max(budget.pressure, director.budget.pressureScale);
        budget.drawn += view.renderedMeshlets ?? 0;
        budget.resident += director.residency?.residentPages ?? 0;
        budget.slots += director.world.poolSlots ?? 0;
        budget.missing += director.residency?.lastMissingWanted ?? 0;
        budget.rootShortfall += director.residency?.rootShortfallPages ?? 0;
    }
    const threshold = app.systems.meshlet.dagPixelThreshold;
    data.set(
        'data.statsRoots',
        `admitted ${count(budget.admitted)} idx, rejected ${count(budget.rejected)} idx ` +
            `(${budget.rejectedInstances} instances missing), unready ${budget.unready}, skipped as occluded ${budget.occluded}`
    );
    data.set(
        'data.statsDemand',
        `cut ${count(budget.demand)} of ${count(budget.ceiling)} idx ` +
            `(${(budget.demand / Math.max(budget.ceiling, 1)).toFixed(2)}x), buffers ${count(budget.capacity)}`
    );
    data.set(
        'data.statsPressure',
        `${budget.pressure.toFixed(2)}x (error ${(threshold * budget.pressure).toFixed(1)} px of ${threshold})`
    );
    data.set(
        'data.statsPages',
        `${count(budget.resident)} of ${count(budget.slots)} resident, ${budget.missing} missing, ` +
            `${budget.rootShortfall} root short`
    );
    const cache = app.systems.meshlet.byteCache;
    const { active, sceneBytes } = app.systems.meshlet.prefetchStatus;
    const gb = (/** @type {number} */ n) => (n / 1e9).toFixed(1);
    data.set(
        'data.statsDisk',
        cache ? `${gb(cache.totalBytes)} GB stored of ${sceneBytes ? gb(sceneBytes) : '?'} GB${active ? ', downloading' : ''}` : 'off'
    );
    const shadowStats = shadowDemand ? ` | ${shadowDemand.label}` : '';
    data.set(
        'data.stats',
        `${count(budget.drawn)} meshlets drawn, ${count(budget.candidates)} instances in view ` +
            `(${count(budget.subpixel)} too small), ${budget.worlds} worlds${shadowStats}`
    );
});

app.start();

if (loadProbe) {
    runLoadBenchmark({ app, probe: loadProbe, params, deviceType });
}
