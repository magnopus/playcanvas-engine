import { Debug } from '../../core/debug.js';
import { Color } from '../../core/math/color.js';
import { Mat4 } from '../../core/math/mat4.js';
import { BUFFERUSAGE_COPY_DST, FILTER_NEAREST, PIXELFORMAT_RG32F } from '../../platform/graphics/constants.js';
import { RenderTarget } from '../../platform/graphics/render-target.js';
import { Texture } from '../../platform/graphics/texture.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { ShaderPass } from '../shader-pass.js';
import { MESHLET_BUCKET_COUNT, MESHLET_BUCKET_MASKED, MESHLET_COLOR_MODE, MESHLET_SW_MAX_RECORDS } from './constants.js';
import { FramePassMeshletCompute } from './frame-pass-meshlet-compute.js';
import { MeshletCullShaders } from './meshlet-cull-shaders.js';
import { MeshletDirector, MESHLET_DIRECTOR_SETTINGS } from './meshlet-director.js';
import { MeshletHzb } from './meshlet-hzb.js';
import { RenderPassMeshletDraw } from './render-pass-meshlet-draw.js';
import { MAX_CONCURRENT_FETCHES, MeshletFetchScheduler } from './streaming/meshlet-fetch-scheduler.js';
import { MeshletPrefetcher } from './streaming/meshlet-prefetcher.js';

/**
 * @import { ByteCache } from '../../platform/net/byte-cache.js'
 * @import { Compute } from '../../platform/graphics/compute.js'
 * @import { CameraComponent } from '../../framework/components/camera/component.js'
 * @import { ForwardRenderer } from '../renderer/forward-renderer.js'
 * @import { FrameGraph } from '../frame-graph.js'
 * @import { FramePass } from '../../platform/graphics/frame-pass.js'
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { Layer } from '../layer.js'
 * @import { LayerComposition } from '../composition/layer-composition.js'
 * @import { MeshInstance } from '../mesh-instance.js'
 * @import { MeshletTranscodeFn } from './textures/meshlet-ktx2.js'
 * @import { MeshletShadowDemand } from './meshlet-shadow-demand.js'
 * @import { MeshletView } from './meshlet-view.js'
 */

/**
 * Per-camera state the group shares across its worlds: one HZB, and one pass of each kind that
 * covers every world's view of the camera.
 *
 * @ignore
 */
class MeshletGroupCamera {
    /** @type {MeshletHzb} */
    hzb;

    /** @type {RenderPassMeshletDraw} */
    drawPass1;

    /** @type {RenderPassMeshletDraw} */
    drawPass2;

    /** @type {RenderPassMeshletDraw} */
    solidPass;

    /** @type {RenderPassMeshletDraw} */
    transmissionPass;

    /** @type {RenderTarget|null} - Shared by the two sequential transmission layers. */
    exitTarget = null;

    /** @type {FramePassMeshletCompute} */
    hzbMipsPass;

    /** @type {FramePassMeshletCompute} */
    cullPhase2Pass;

    /** @type {MeshletView[]} - this frame's views of the camera, one per world that has content. */
    views = [];

    /** @type {boolean} - any view culls two-phase this frame (they all decide alike). */
    useOcclusion = false;

    /** @type {boolean} - passes already emitted this frame (render-action path). */
    passesAdded = false;

    /**
     * Whether this frame's views rasterize small clusters in software (hybrid raster mode, see
     * MeshletDirector#rasterMode): the software raster passes and the visibility buffer resolves
     * are part of the frame. Every view of the camera decides alike.
     *
     * @type {boolean}
     */
    swActive = false;

    /**
     * The software pixel resolves render in passes of their own (MeshletVisExport1/2) rather
     * than at the start of the draw passes, so the GPU profiler times them apart. Only while the
     * profiler details passes: the extra pass boundaries cost a store and load of the targets
     * (Apple M3 Max at 3024x1594: no measurable difference on the Zorah hero view, about 0.5 ms
     * on a light scene), so take the hybrid raster's fixed cost from runs without pass detail.
     *
     * @type {boolean}
     */
    swSplit = false;

    /** @type {string} - the pass layout key a CameraFrame last built (see {@link passKey}). */
    builtKey = '';

    /**
     * The visibility buffer: one 64-bit word per pixel of the scene target, written by the
     * software rasterizer (see meshlet-sw-raster-wgsl.js) and read by the resolves.
     *
     * @type {StorageBuffer|null}
     */
    visBuffer = null;

    visWidth = 0;

    visHeight = 0;

    /** @type {FramePassMeshletCompute} - clears the visibility buffer and rasterizes phase 1. */
    swRasterPass1;

    /** @type {RenderPassMeshletDraw} - the phase-1 resolves, when split. */
    exportPass1;

    /** @type {RenderPassMeshletDraw} - the phase-2 resolves, when split. */
    exportPass2;

    /** @type {GraphicsDevice} */
    device;

    /** @type {ForwardRenderer|null} */
    renderer;

    /** @type {CameraComponent|null} @private */
    _cameraComponent = null;

    /** @private */
    _swViewProj = new Mat4();

    /** @private */
    _swProjection = new Mat4();

    /**
     * Width, height, front-face sign and phase, one per phase (uniforms land at dispatch).
     *
     * @private
     */
    _swViewport = [new Float32Array(4), new Float32Array(4)];

    /**
     * The scene depth of 1/w: x + y / w (the resolves take a per-view copy carrying their
     * world's SWRASTER tint flag).
     *
     * @private
     */
    _swDepth = new Float32Array(4);

    /** @type {Compute[]} @private */
    _swComputes = [];

    /**
     * Scratch of MeshletDirectorGroup#buildCameraPasses: the passes ahead of the scene's opaque
     * layers, those between the opaque and transparent halves, and the camera clear.
     *
     * @ignore
     */
    _passesBefore = [];

    /** @ignore */
    _passesMiddle = [];

    /** @ignore */
    _clears = { clearColor: false, clearDepth: false, clearStencil: false };

    /**
     * How the lit resolves find their pixels: 'stencil' gates them by stencil when the target
     * has a stencil buffer and by the exported depth otherwise; 'depth' always by the depth (see
     * MeshletView#setSwShade). Set from MeshletDirectorGroup#swShadeMode.
     *
     * @type {string}
     */
    shadeMode = 'depth';

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {ForwardRenderer|null} renderer - The forward renderer.
     */
    constructor(device, renderer) {
        this.device = device;
        this.renderer = renderer;
        this.hzb = new MeshletHzb(device);
        this.drawPass1 = new RenderPassMeshletDraw(device, renderer, 'MeshletDrawPhase1');
        this.drawPass2 = new RenderPassMeshletDraw(device, renderer, 'MeshletDrawPhase2');
        this.solidPass = new RenderPassMeshletDraw(device, renderer, 'MeshletSolidTransmission');
        this.transmissionPass = new RenderPassMeshletDraw(device, renderer, 'MeshletTransmission');
        this.exportPass1 = new RenderPassMeshletDraw(device, renderer, 'MeshletVisExport1');
        this.exportPass2 = new RenderPassMeshletDraw(device, renderer, 'MeshletVisExport2');
        // the frame graph merges a pass with the next one rendering to the same target, which
        // would time both under one name: a callback between them keeps them apart
        this.exportPass1.onAfter = this.exportPass2.onAfter = () => {};
        this.hzbMipsPass = new FramePassMeshletCompute(device, 'MeshletHzbMips', () => this.hzb.buildMips());
        this.swRasterPass1 = new FramePassMeshletCompute(device, 'MeshletSwRaster1', () => this._swRaster(1));
        // every world's phase 2 reads the same pyramid, built once from all of their phase-1 draws
        this.cullPhase2Pass = new FramePassMeshletCompute(device, 'MeshletCullPhase2', () => {
            for (const view of this.views) {
                if (view.useOcclusion && view.culler) view.culler.dispatchPhase2();
            }
            if (this.swActive) this._swRaster(2);
        });
    }

    destroy() {
        this.hzb.destroy();
        this.drawPass1.destroy();
        this.drawPass2.destroy();
        for (const pass of [this.solidPass, this.transmissionPass]) {
            pass.beforePasses[0]?.destroy();
        }
        this.exitTarget?.destroyTextureBuffers();
        this.exitTarget?.destroy();
        this.solidPass.destroy();
        this.transmissionPass.destroy();
        this.exportPass1.destroy();
        this.exportPass2.destroy();
        this.hzbMipsPass.destroy();
        this.swRasterPass1.destroy();
        this.cullPhase2Pass.destroy();
        this.visBuffer?.destroy();
        this.visBuffer = null;
        this.views = [];
    }

    /**
     * Capture the nearest solid exit or the farthest thin back face and its instance ID.
     * The exit draw uses the same hardware ranges and jitter as its shading draw.
     *
     * @param {RenderPassMeshletDraw} pass - Forward transmission draw.
     * @param {boolean} thin - Whether the layer contains thin walls.
     */
    setupExit(pass, thin) {
        if (!this.exitTarget) {
            const colorBuffer = new Texture(this.device, {
                name: 'MeshletExitDistance',
                width: 1,
                height: 1,
                format: PIXELFORMAT_RG32F,
                mipmaps: false,
                minFilter: FILTER_NEAREST,
                magFilter: FILTER_NEAREST
            });
            this.exitTarget = new RenderTarget({ colorBuffer, depth: true });
        }
        let exit = /** @type {RenderPassMeshletDraw} */ (pass.beforePasses[0]);
        if (!exit) {
            exit = new RenderPassMeshletDraw(this.device, pass.renderer, 'MeshletExit');
            // gather() repopulates this array in place, including after streaming rebuilds.
            exit.meshInstances = pass.meshInstances;
            exit.layerRenderSteps[0].meshInstances = pass.meshInstances;
            exit.sceneTextures = [];
            const info = ShaderPass.get(this.device).allocate(thin ? 'meshlet_thin_exit' : 'meshlet_solid_exit', { isForward: true });
            info.defines.set('MESHLET_EXIT', '');
            if (thin) info.defines.set('MESHLET_THIN', '');
            exit.shaderPass = info.index;
            pass.beforePasses.push(exit);
        }
        exit.setup(pass.cameraComponent, this.exitTarget);
        exit.resizeSource = pass.renderTarget;
        exit.scaleX = 0.5;
        exit.scaleY = 0.5;
        exit.setClearColor(Color.BLACK);
        exit.setClearDepth(1);
        exit.depthStencilOps.storeDepth = false;
        for (const mi of pass.meshInstances) mi.setParameter('meshletExitMap', this.exitTarget.colorBuffer);
    }

    /**
     * The layout of the passes this frame needs: a CameraFrame caches its pass chain, so a
     * change rebuilds it.
     *
     * @type {string}
     */
    get passKey() {
        // the occlusion passes rebuild it through the director (see _setupOcclusion)
        return `${this.swActive}_${this.swSplit}_${this.solidPass.meshInstances.length > 0}_${this.transmissionPass.meshInstances.length > 0}`;
    }

    /**
     * Rasterizes one phase of every software view's clusters into the visibility buffer, and
     * points their resolves at it. Phase 1 (from {@link swRasterPass1}, before the phase-1 draw)
     * first sizes the buffer to the scene target and clears it; phase 2 (after the phase-2 cull)
     * adds to it. Both use the view-projection the forward passes draw this frame with, jitter
     * included, so the software and hardware pixels line up exactly.
     *
     * @param {number} phase - 1 or 2.
     * @private
     */
    _swRaster(phase) {
        const cameraComponent = this._cameraComponent;
        if (!this.swActive || !cameraComponent || !this.renderer) return;
        const device = this.device;
        const target = this.drawPass1.renderTarget ?? null;
        const width = target ? target.width : device.width;
        const height = target ? target.height : device.height;

        if (phase === 1) {
            if (!this.visBuffer || this.visWidth !== width || this.visHeight !== height) {
                // last frame's submission holds its own reference to the old buffer
                this.visBuffer?.destroy();
                this.visBuffer = new StorageBuffer(device, Math.max(width * height, 1) * 8, BUFFERUSAGE_COPY_DST);
                this.visWidth = width;
                this.visHeight = height;
            }
            device.getCommandEncoder().clearBuffer(this.visBuffer.impl.buffer, 0, this.visBuffer.byteSize);

            const camera = cameraComponent.camera;
            this.renderer.getCameraViewProjection(camera, target, this._swViewProj, this._swProjection);
            // ndc depth = (m10 z + m14) / (m11 z + m15) for view z; as a function of 1/w (w = m11 z + m15)
            const m = this._swProjection.data;
            this._swDepth[0] = m[10] / m[11];
            this._swDepth[1] = m[14] - m[10] * m[15] / m[11];
            for (const viewport of this._swViewport) {
                viewport[0] = width;
                viewport[1] = height;
                viewport[2] = target?.flipY ? -1 : 1;
            }
            this._swViewport[1][3] = 2;
            this._swViewport[0][3] = 1;

            // the lit resolves' gate, now that the target is known
            const stencil = (this.shadeMode === 'stencil' || this.shadeMode === 'auto') && !!(target ?? device.backBuffer)?.stencil;
            for (const view of this.views) {
                if (!view.swRaster || !view.swResolveInstances) continue;
                const info = view._swVisInfo;
                info[0] = width;
                info[1] = height;
                info[2] = view.swWorldBase;
                info[3] = view.recordCapacity;
                // the depth parameters, the tint of this world's colour mode, the front-face sign
                const depth = view._swVisDepth;
                depth[0] = this._swDepth[0];
                depth[1] = this._swDepth[1];
                depth[2] = view.world.colorMode === MESHLET_COLOR_MODE.SWRASTER ? 1 : 0;
                depth[3] = target?.flipY ? -1 : 1;
                for (const mi of view.swResolveInstances) {
                    mi.setParameter('meshletVisBuffer', this.visBuffer);
                    mi.setParameter('meshletVisInfo', info);
                    mi.setParameter('meshletVisDepth', depth);
                    mi.setParameter('meshletVisCounters', view.countersBuffer);
                }
                if (view.swLit) view.setSwShade(stencil);
            }
        }

        const computes = this._swComputes;
        computes.length = 0;
        for (const view of this.views) {
            if (!view.swRaster || !view.culler) continue;
            if (phase === 2 && !view.useOcclusion) continue;
            const drawSlot = view.culler.encodeSwRaster(phase, this.visBuffer, this._swViewProj.data, this._swViewport[phase - 1],
                this._swDepth, view.swWorldBase, computes);
            // a phase without software clusters skips its full-screen resolves
            if (drawSlot >= 0) view.setSwResolveDraw(phase, drawSlot);
        }
        if (computes.length) device.computeDispatch(computes, `MeshletSwRaster${phase}`);
    }

    /**
     * Collects the views of every world for this frame and points the draw passes at their
     * mesh instances: phase-1 buckets in one pass, phase-2 buckets in the other.
     *
     * @param {MeshletDirector[]} directors - The group's directors.
     * @param {CameraComponent} cameraComponent - The camera.
     */
    gather(directors, cameraComponent) {
        const views = this.views;
        views.length = 0;
        this._cameraComponent = cameraComponent;
        let useOcclusion = false;
        let swActive = false;
        let recordBase = 0;
        for (const director of directors) {
            const view = director.views.get(cameraComponent);
            if (!view) continue;
            views.push(view);
            useOcclusion ||= view.useOcclusion;
            // each software view's records take the next range of the visibility buffer payload
            if (view.swRaster) {
                swActive = true;
                view.swWorldBase = recordBase;
                recordBase += view.recordCapacity;
            }
        }
        // MeshletDirector#_swRasterAllowed keeps the views within the payload before their cull
        // is encoded; only a view created later in the same frame can push the sum over, which
        // loses this frame's software clusters - the next frame decides on hardware
        if (recordBase > MESHLET_SW_MAX_RECORDS) {
            Debug.warnOnce(`MeshletDirectorGroup: ${recordBase} records exceed the visibility buffer payload (${MESHLET_SW_MAX_RECORDS}); software clusters are not drawn this frame.`);
            swActive = false;
        }
        this.useOcclusion = useOcclusion;
        this.swActive = swActive;
        if (!swActive && this.visBuffer) {
            // back on hardware: the last frame using it has been submitted
            this.visBuffer.destroy();
            this.visBuffer = null;
            this.visWidth = this.visHeight = 0;
        }
        const profiler = this.device.gpuProfiler;
        this.swSplit = swActive && !!profiler?.enabled && !!profiler.passDetail;

        const mis1 = this.drawPass1.meshInstances;
        const mis2 = this.drawPass2.meshInstances;
        const solid = this.solidPass.meshInstances;
        solid.length = 0;
        const transmission = this.transmissionPass.meshInstances;
        transmission.length = 0;
        const exp1 = this.swSplit ? this.exportPass1.meshInstances : mis1;
        const exp2 = this.swSplit ? this.exportPass2.meshInstances : mis2;
        mis1.length = 0;
        mis2.length = 0;
        this.exportPass1.meshInstances.length = 0;
        this.exportPass2.meshInstances.length = 0;
        // the software pixels' resolves (or the lit modes' depth exports) first: phase 1's draws
        // first in its pass, so the hardware clusters early-z against the depth it exports
        if (swActive) {
            for (const view of views) {
                if (!view.swRaster) continue;
                const first = view.ensureSwResolve();
                exp1.push(first[0]);
                if (view.useOcclusion) exp2.push(first[1]);
            }
        }
        for (const view of views) {
            // a view not shading lit software pixels leaves the stencil alone, as in hardware
            if (!swActive || !view.swRaster || !view.swLit) view.setBucketStencil(null);
        }
        for (const view of views) {
            const mis = view.meshInstances;
            // Replay the masked hardware ranges with complementary surface filters.
            // Opaque depth and the HZB must never include a transmissive foreground.
            const world = view.world;
            if ((world.hasSolidTransmission || world.hasThinTransmission) && world.colorMode === MESHLET_COLOR_MODE.LIT) {
                for (let i = MESHLET_BUCKET_MASKED; i < mis.length; i += MESHLET_BUCKET_COUNT) {
                    if (i >= MESHLET_BUCKET_COUNT && !view.useOcclusion) break;
                    const mi = mis[i];
                    if (useOcclusion) mi.setParameter('meshletTransmissionDepth', this.hzb.texture);
                    if (this.exitTarget) mi.setParameter('meshletExitMap', this.exitTarget.colorBuffer);
                    if (world.hasSolidTransmission) solid.push(mi);
                    if (world.hasThinTransmission) transmission.push(mi);
                }
            }
            for (let i = 0; i < MESHLET_BUCKET_COUNT; i++) mis1.push(mis[i]);
            if (view.useOcclusion) {
                for (let i = MESHLET_BUCKET_COUNT; i < MESHLET_BUCKET_COUNT * 2; i++) mis2.push(mis[i]);
            }
        }
        // the lit resolves last, shading what the hardware clusters left of the exported pixels
        if (swActive) {
            for (const view of views) {
                if (!view.swRaster) continue;
                const last = view.swResolveLast;
                if (!last) continue;
                mis1.push(last[0]);
                if (view.useOcclusion) mis2.push(last[1]);
            }
        }
    }
}

/**
 * Drives several meshlet worlds as one pipeline. A single {@link MeshletWorld} keeps every
 * meshlet record, object row and per-pair bit of its scene resident in one buffer each, so a
 * large enough scene outgrows what the browser can allocate or WebGPU can bind. The group splits
 * the scene across worlds, one {@link MeshletDirector} each, and shares everything that does not
 * scale with the content:
 *
 * - one fetch scheduler, so the concurrency cap and request priorities span every world
 * - one set of compiled cull shaders
 * - per camera, one HZB and one draw pass per phase. Every world's phase-1 cull is encoded back
 *   to back ahead of the frame graph (each tests against last frame's pyramid); a single phase-1
 *   pass draws them all; the pyramid is built once from that depth plus the scene's opaque
 *   layers; then every world's phase-2 cull runs against it before one phase-2 draw.
 *
 * Each world still has its own page pool, residency, LOD budget controller, index budget and
 * shadow views. The renderer talks to the group alone - it registers itself as the renderer's
 * `meshletDirector` and emits every pass - even when there is one world; the component system
 * assigns resources to the worlds.
 *
 * @ignore
 */
class MeshletDirectorGroup {
    /** @type {GraphicsDevice} */
    device;

    /** @type {ForwardRenderer|null} */
    renderer = null;

    /** @type {MeshletDirector[]} - one per world; never empty. */
    directors = [];

    /** @type {MeshletFetchScheduler} */
    fetchScheduler = new MeshletFetchScheduler();

    /** @type {MeshletPrefetcher} */
    prefetcher = new MeshletPrefetcher(this.fetchScheduler);

    /** @type {MeshletShadowDemand|null} - Optional shadow pass installed before CameraFrame setup. */
    shadowDemand = null;

    /** @type {MeshletCullShaders} */
    cullShaders;

    /**
     * Cap on requests in flight while any world is fast-loading (see
     * {@link MeshletDirector#fastLoad}). Defaults to 64.
     *
     * @type {number}
     */
    fastLoadConcurrentFetches = 64;

    /** @type {Map<CameraComponent, MeshletGroupCamera>} @private */
    _cameras = new Map();

    /** @type {number} @private */
    _maxConcurrentFetches = MAX_CONCURRENT_FETCHES;

    /** @private */
    _shadowViewBudget = null;

    /**
     * Settings applied to every director, including ones created later. Mirrors the director
     * properties of the same names.
     *
     * @private
     */
    _settings = {
        ...MESHLET_DIRECTOR_SETTINGS,
        bucketThresholdScales: MESHLET_DIRECTOR_SETTINGS.bucketThresholdScales.slice(),
        bucketRootMinScales: MESHLET_DIRECTOR_SETTINGS.bucketRootMinScales.slice(),
        cameras: /** @type {CameraComponent[]} */ ([]),
        transcode: /** @type {MeshletTranscodeFn|null} */ (null)
    };

    /** @type {{ layer: Layer|null, color: Color|null, hoverColor: Color|null }} @private */
    _outline = { layer: null, color: null, hoverColor: null };

    /**
     * @param {GraphicsDevice} device - The graphics device.
     */
    constructor(device) {
        this.device = device;
        this.cullShaders = new MeshletCullShaders(device);
        this.resize(1);
    }

    destroy() {
        if (this.renderer && this.renderer.meshletDirector === this) {
            this.renderer.meshletDirector = null;
        }
        this.directors.forEach(d => d.destroy());
        this.directors = [];
        this._cameras.forEach(c => c.destroy());
        this._cameras.clear();
        this.shadowDemand?.destroy();
        this.prefetcher.destroy();
        this.fetchScheduler.clear();
        this.cullShaders.destroy();
    }

    /**
     * Sets the number of worlds. New directors take the group's settings; surplus ones are
     * destroyed with their worlds.
     *
     * @param {number} count - World count, at least 1.
     */
    resize(count) {
        count = Math.max(count, 1);
        while (this.directors.length > count) {
            this.directors.pop().destroy();
        }
        while (this.directors.length < count) {
            const director = new MeshletDirector(this);
            this._applySettings(director);
            if (this._shadowViewBudget !== null) {
                director.shadowBudgetCascades = this._shadowViewBudget;
                director.shadowRenderer.maxShadowViews = this._shadowViewBudget;
            }
            if (this._outline.layer) {
                director.setOutlineLayer(this._outline.layer, this._outline.color, this._outline.hoverColor);
            }
            this.directors.push(director);
        }
    }

    /**
     * @param {MeshletDirector} director - The director to configure.
     * @private
     */
    _applySettings(director) {
        const settings = this._settings;
        for (const name of Object.keys(settings)) director[name] = settings[name];
    }

    /**
     * @param {string} name - Setting name.
     * @param {*} value - New value.
     * @private
     */
    _set(name, value) {
        this._settings[name] = value;
        for (const director of this.directors) director[name] = value;
    }

    /** @type {number} */
    set dagPixelThreshold(value) {
        this._set('dagPixelThreshold', value);
    }

    get dagPixelThreshold() {
        return this._settings.dagPixelThreshold;
    }

    /** @type {boolean} */
    set occlusionEnabled(value) {
        this._set('occlusionEnabled', !!value);
    }

    get occlusionEnabled() {
        return this._settings.occlusionEnabled;
    }

    /** @type {boolean} */
    set occlusionAdmission(value) {
        this._set('occlusionAdmission', !!value);
    }

    get occlusionAdmission() {
        return this._settings.occlusionAdmission;
    }

    /** @type {number} */
    set occludedThresholdScale(value) {
        this._set('occludedThresholdScale', value);
    }

    get occludedThresholdScale() {
        return this._settings.occludedThresholdScale;
    }

    /** @type {number} */
    set minTrianglePixels(value) {
        this._set('minTrianglePixels', value);
    }

    get minTrianglePixels() {
        return this._settings.minTrianglePixels;
    }

    /** @type {number} */
    set minTriangleMaxError(value) {
        this._set('minTriangleMaxError', value);
    }

    get minTriangleMaxError() {
        return this._settings.minTriangleMaxError;
    }

    /** @type {CameraComponent[]} */
    set cameras(value) {
        this._set('cameras', value ?? []);
    }

    get cameras() {
        return this._settings.cameras;
    }

    /** @type {CameraComponent|null} */
    set cameraComponent(camera) {
        this.cameras = camera ? [camera] : [];
    }

    get cameraComponent() {
        return this._settings.cameras[0] ?? null;
    }

    /**
     * Reserve the same shadow views in every world, including worlds created on rebuild.
     * Configure before finalizing the scene.
     *
     * @param {number} count - Shadow views per world, including individual cube faces.
     */
    setShadowViewBudget(count) {
        this._shadowViewBudget = count;
        for (const director of this.directors) {
            director.shadowBudgetCascades = count;
            director.shadowRenderer.maxShadowViews = count;
        }
    }

    /** @type {boolean} */
    set shadowsEnabled(value) {
        this._set('shadowsEnabled', !!value);
    }

    get shadowsEnabled() {
        return this._settings.shadowsEnabled;
    }

    /** @type {number} */
    set shadowThresholdScale(value) {
        this._set('shadowThresholdScale', value);
    }

    get shadowThresholdScale() {
        return this._settings.shadowThresholdScale;
    }

    /** @type {number} */
    set rootMinPixels(value) {
        this._set('rootMinPixels', value);
    }

    get rootMinPixels() {
        return this._settings.rootMinPixels;
    }

    /**
     * See {@link MeshletDirector#rootHysteresis}.
     *
     * @type {number}
     */
    set rootHysteresis(value) {
        this._set('rootHysteresis', value);
    }

    get rootHysteresis() {
        return this._settings.rootHysteresis;
    }

    /**
     * See {@link MeshletDirector#bucketThresholdScales}. Assign a new array to change it.
     *
     * @type {number[]}
     */
    set bucketThresholdScales(value) {
        this._set('bucketThresholdScales', [...value]);
    }

    get bucketThresholdScales() {
        return this._settings.bucketThresholdScales;
    }

    /**
     * See {@link MeshletDirector#bucketRootMinScales}. Assign a new array to change it.
     *
     * @type {number[]}
     */
    set bucketRootMinScales(value) {
        this._set('bucketRootMinScales', [...value]);
    }

    get bucketRootMinScales() {
        return this._settings.bucketRootMinScales;
    }

    /** @type {boolean} */
    set cssPixels(value) {
        this._set('cssPixels', !!value);
    }

    get cssPixels() {
        return this._settings.cssPixels;
    }

    /**
     * Specular occlusion (SPECOCC_*) of every world's lit materials: SPECOCC_AO or
     * SPECOCC_GLOSSDEPENDENT darken reflections and specular where the camera's SSAO occludes the
     * ambient light, so pair them with {@link SSAOTYPE_LIGHTING}. Defaults to SPECOCC_AO.
     *
     * @type {number}
     */
    set specularOcclusion(value) {
        this._set('specularOcclusion', value);
    }

    get specularOcclusion() {
        return this._settings.specularOcclusion;
    }

    /** @type {number} */
    set shadowRootMinPixels(value) {
        this._set('shadowRootMinPixels', value);
    }

    get shadowRootMinPixels() {
        return this._settings.shadowRootMinPixels;
    }

    /** @type {boolean} */
    set shadowMatchCameraLod(value) {
        this._set('shadowMatchCameraLod', value);
    }

    get shadowMatchCameraLod() {
        return this._settings.shadowMatchCameraLod;
    }

    /**
     * How the hybrid raster mode's lit resolves find the software pixels the hardware clusters
     * did not cover (experimental, for A/B). 'depth' (the default) re-exports the depth and tests
     * it EQUAL, and leaves the stencil alone. 'stencil' ('auto' is an alias) gates them by
     * stencil where the camera's target has a stencil buffer, else by the depth: it takes the
     * target's stencil over, leaving it zero on every meshlet pixel (see
     * MeshletView#setSwShade), so a camera whose stencil the application uses must not use it.
     *
     * @type {string}
     * @ignore
     */
    swShadeMode = 'depth';

    /**
     * See {@link MeshletDirector#rasterMode}.
     *
     * @type {string}
     * @ignore
     */
    set rasterMode(value) {
        this._set('rasterMode', value === 'hybrid' ? 'hybrid' : 'hardware');
    }

    get rasterMode() {
        return this._settings.rasterMode;
    }

    /**
     * See {@link MeshletDirector#swRasterMaxPixels}.
     *
     * @type {number}
     * @ignore
     */
    set swRasterMaxPixels(value) {
        this._set('swRasterMaxPixels', Math.max(0, +value || 0));
    }

    get swRasterMaxPixels() {
        return this._settings.swRasterMaxPixels;
    }

    /** @type {boolean} */
    set fastLoad(value) {
        this._set('fastLoad', !!value);
    }

    get fastLoad() {
        return this._settings.fastLoad;
    }

    /** @type {MeshletTranscodeFn|null} */
    set transcode(value) {
        this._set('transcode', value);
    }

    get transcode() {
        return this._settings.transcode;
    }

    /**
     * Cap on sidecar requests in flight - geometry shards and texture containers across every
     * streamed resource of every world. Defaults to 16. Requests beyond it wait in priority
     * order (root shards, pages, texture tails, fine mips) instead of piling into the browser's
     * request pool, which fails them outright once it overflows.
     *
     * @type {number}
     */
    set maxConcurrentFetches(value) {
        this._maxConcurrentFetches = Math.max(1, value | 0);
        this._applyFetchConcurrency();
    }

    get maxConcurrentFetches() {
        return this._maxConcurrentFetches;
    }

    /**
     * Persistent cache for streamed sidecar bytes - geometry pages and texture regions - or null
     * for none. Ranges whose bytes are all stored load without a request, so re-entering a scene
     * streams from local storage; fetched ranges are widened to the cache's chunk boundaries and
     * stored. The cache assumes sidecar URLs are versioned (their content never changes).
     *
     * @type {ByteCache|null}
     */
    set byteCache(value) {
        this.fetchScheduler.byteCache = value;
    }

    get byteCache() {
        return this.fetchScheduler.byteCache;
    }

    /**
     * The shared scheduler loads fast while any world is fast-loading.
     *
     * @ignore
     */
    _applyFetchConcurrency() {
        const fast = this.directors.some(d => !!d.residency?.fastLoad);
        this.fetchScheduler.maxConcurrent = fast ?
            Math.max(this._maxConcurrentFetches, this.fastLoadConcurrentFetches) :
            this._maxConcurrentFetches;
    }

    /**
     * Whether every world's content is playable (see {@link MeshletDirector#playable}). A world
     * with nothing built has nothing to wait for.
     *
     * @type {boolean}
     */
    get playable() {
        return this.directors.every(d => !d.world.finalized || d.playable);
    }

    /**
     * The camera state shared by every world's view of a camera, created on first use.
     *
     * @param {CameraComponent} cameraComponent - The camera.
     * @returns {MeshletGroupCamera} The shared state.
     * @private
     */
    _cameraState(cameraComponent) {
        let state = this._cameras.get(cameraComponent);
        if (!state) {
            state = new MeshletGroupCamera(this.device, this.renderer);
            this._cameras.set(cameraComponent, state);
        }
        return state;
    }

    /**
     * The HZB every world's view of a camera culls against. Directors call this while setting
     * up their views each frame.
     *
     * @param {CameraComponent} cameraComponent - The camera.
     * @returns {MeshletHzb} The shared pyramid.
     * @ignore
     */
    hzbFor(cameraComponent) {
        return this._cameraState(cameraComponent).hzb;
    }

    /**
     * Registers this group with the forward renderer, which ticks it each frame and inserts its
     * passes into the frame graph.
     *
     * @param {ForwardRenderer} renderer - The renderer (app.renderer).
     */
    bindRenderer(renderer) {
        this.renderer = renderer;
        renderer.meshletDirector = this;
        for (const director of this.directors) director.renderer = renderer;
    }

    /**
     * Gives every world a consecutive range of the group's instance index space - the index a
     * pick returns and {@link setOutlined} takes. Call after the worlds rebuild.
     */
    assignInstanceOffsets() {
        let offset = 0;
        for (const director of this.directors) {
            const world = director.world;
            if (world.instanceOffset !== offset) {
                world.instanceOffset = offset;
                world._pickRecords = null;
            }
            offset += world.finalized ? world.instanceCount : 0;
        }
    }

    /**
     * Per-frame tick, called by the forward renderer before the frame graph is built. Each world
     * runs its streaming update and encodes its phase-1 cull, one after another; the shared
     * per-camera passes are then pointed at this frame's views.
     *
     * @param {LayerComposition} [comp] - The layer composition.
     */
    update(comp) {
        for (const director of this.directors) {
            director.update(comp);
            // with occlusion off nothing asks for the camera's HZB, so the state is made here
            for (const cameraComponent of director.views.keys()) this._cameraState(cameraComponent);
        }

        const camera = this._cameras.keys().next().value;
        this.prefetcher.update(this.directors, camera?.entity?.getPosition() ?? null);

        this.shadowDemand?.casters?.dispatch(this.directors);
        this._cameras.forEach((state, cameraComponent) => {
            state.passesAdded = false;
            state.shadeMode = this.swShadeMode;
            state.gather(this.directors, cameraComponent);
            // a CameraFrame caches the pass chain it splices the meshlet passes into
            if (state.builtKey && state.builtKey !== state.passKey) {
                state.builtKey = '';
                cameraComponent.camera?.framePasses?.forEach((pass) => {
                    if ('layersDirty' in pass) pass.layersDirty = true;
                });
            }
            // no world has a view of this camera any more
            if (!state.views.length) {
                state.destroy();
                this._cameras.delete(cameraComponent);
            }
        });
    }

    /**
     * See {@link MeshletDirector#updateShadowLights}.
     *
     * @param {LayerComposition} comp - The layer composition.
     */
    updateShadowLights(comp) {
        for (const director of this.directors) director.updateShadowLights(comp);
    }

    /**
     * See {@link MeshletDirector#updateShadows}.
     */
    updateShadows() {
        for (const director of this.directors) director.updateShadows();
    }

    /** @type {MeshInstance[]} - every world's mesh instances (shader-update sweep). */
    get allMeshInstances() {
        const mis = [];
        for (const director of this.directors) mis.push(...director.allMeshInstances);
        return mis;
    }

    /**
     * See {@link MeshletDirector#isLightLayer}.
     *
     * @param {Layer} layer - The layer to test.
     * @returns {boolean} True for the meshlet light layer.
     */
    isLightLayer(layer) {
        return this.directors.some(d => d.isLightLayer(layer));
    }

    /**
     * See {@link MeshletDirector#preparePicking}. Pick ids are reserved globally, so the worlds'
     * mappings never collide.
     *
     * @param {CameraComponent} cameraComponent - The camera being picked through.
     * @param {Map<number, object>} mapping - Picker id -> object map.
     * @param {RenderTarget|null} [renderTarget] - The pick target.
     * @returns {MeshInstance[]} Instances to draw into the pick buffer.
     */
    preparePicking(cameraComponent, mapping, renderTarget = null) {
        const mis = [];
        for (const director of this.directors) mis.push(...director.preparePicking(cameraComponent, mapping, renderTarget));
        return mis;
    }

    /**
     * See {@link MeshletDirector#wantsSceneDepth}.
     *
     * @param {CameraComponent} cameraComponent - The camera.
     * @returns {boolean} True when the frame should render the scene depth.
     */
    wantsSceneDepth(cameraComponent) {
        if (this.shadowDemand && this.shadowDemand.camera === cameraComponent.camera) return true;
        return this.directors.some(d => d.wantsSceneDepth(cameraComponent));
    }

    /**
     * See {@link MeshletDirector#setOutlineLayer}.
     *
     * @param {Layer|null} layer - The outline renderer's layer, or null to unregister.
     * @param {Color|null} [color] - Selection outline colour.
     * @param {Color|null} [hoverColor] - Hover outline colour.
     */
    setOutlineLayer(layer, color = null, hoverColor = null) {
        this._outline = { layer: layer ?? null, color, hoverColor };
        for (const director of this.directors) director.setOutlineLayer(layer, color, hoverColor);
    }

    /**
     * Selects instances for outlining, by group-wide instance index (see
     * {@link assignInstanceOffsets}); each world takes the indices in its range.
     *
     * @param {number[]|Set<number>} instanceIndices - Instance indices.
     * @param {boolean} [outlined] - True to add, false to remove. Defaults to true.
     */
    setOutlined(instanceIndices, outlined = true) {
        for (const director of this.directors) director.setOutlined(instanceIndices, outlined);
    }

    /**
     * See {@link MeshletDirector#setHovered}.
     *
     * @param {number[]|Set<number>} instanceIndices - Instance indices.
     * @param {boolean} [hovered] - True to add, false to remove. Defaults to true.
     */
    setHovered(instanceIndices, hovered = true) {
        for (const director of this.directors) director.setHovered(instanceIndices, hovered);
    }

    /**
     * See {@link MeshletDirector#clearOutlines}.
     *
     * @param {boolean} [hover] - Clear the hover state rather than the selection.
     */
    clearOutlines(hover = false) {
        for (const director of this.directors) director.clearOutlines(hover);
    }

    /**
     * The CameraFrame variant of {@link buildCameraPasses}. A camera with frame passes never
     * reaches the render-action path - the renderer schedules its `framePasses` and returns - so
     * the meshlet passes are handed to {@link FramePassCameraFrame} instead, which splices them
     * around its own scene pass and owns their order: `before` runs ahead of the scene's opaque
     * layers (phase 1 also takes over the clear), `middle` between the opaque and transparent
     * halves. The shared passes cover every world.
     *
     * @param {CameraComponent} cameraComponent - The camera being set up.
     * @param {RenderTarget} renderTarget - The CameraFrame's scene render target.
     * @param {boolean} clears - True when this camera's first pass should clear.
     * @param {boolean} [sceneColorMap] - A linear colour grab follows the opaque scene.
     * @returns {{ before: FramePass[], middle: FramePass[], afterGrab: FramePass[] }|null} Passes to splice, or null
     * when no world drives this camera.
     */
    buildCameraFramePasses(cameraComponent, renderTarget, clears, sceneColorMap = false) {
        const state = this._cameras.get(cameraComponent);
        if (!state || !state.views.length) {
            return null;
        }
        const lightLayer = this._lightLayer();
        const camera = cameraComponent.camera;
        const before = [];
        const middle = [];
        this._addCameraPasses(state, cameraComponent, renderTarget, lightLayer, {
            clearColor: clears && camera.clearColorBuffer,
            clearDepth: clears && camera.clearDepthBuffer,
            clearStencil: clears && camera.clearStencilBuffer
        }, before, middle);
        if (this.shadowDemand && this.shadowDemand.camera === camera) middle.push(this.shadowDemand);
        // the render-action path is not going to run for this camera
        state.passesAdded = true;
        state.builtKey = state.passKey;
        const afterGrab = [];
        if (sceneColorMap && !camera.shaderPassInfo) {
            for (const pass of [state.solidPass, state.transmissionPass]) {
                if (!pass.meshInstances.length) continue;
                const shaders = ShaderPass.get(this.device);
                const opaque = shaders.allocate('meshlet_opaque', { isForward: true });
                state.drawPass1.shaderPass = opaque.index;
                state.drawPass2.shaderPass = opaque.index;
                const thin = pass === state.transmissionPass;
                const name = `meshlet_${thin ? 'thin' : 'solid'}${state.useOcclusion ? '_depth' : ''}`;
                const info = shaders.allocate(name, { isForward: true });
                info.defines.set('MESHLET_TRANSMISSION', '');
                if (thin) info.defines.set('MESHLET_THIN', '');
                if (state.useOcclusion) info.defines.set('MESHLET_TRANSMISSION_DEPTH', '');
                pass.shaderPass = info.index;
                pass.setup(cameraComponent, renderTarget, lightLayer);
                state.setupExit(pass, thin);
                afterGrab.push(pass);
            }
        }
        return { before, middle, afterGrab };
    }

    /**
     * Sets up a camera's meshlet passes for this frame's target and collects them in order:
     * the phase-1 software raster and draw (with the camera clear), and, with occlusion, the
     * HZB, the phase-2 cull (and software raster) and draw. With split software resolves, each
     * phase's resolve pass comes first and takes the clear.
     *
     * @param {MeshletGroupCamera} state - The camera's state.
     * @param {CameraComponent} cameraComponent - The camera.
     * @param {RenderTarget|null} renderTarget - The scene target.
     * @param {Layer|null} lightLayer - The light layer.
     * @param {{ clearColor: boolean, clearDepth: boolean, clearStencil: boolean }} clears - The
     * camera clear, done by the first phase-1 pass.
     * @param {FramePass[]} before - Receives the passes ahead of the scene's opaque layers.
     * @param {FramePass[]} middle - Receives the passes between the opaque and transparent halves.
     * @private
     */
    _addCameraPasses(state, cameraComponent, renderTarget, lightLayer, clears, before, middle) {
        state.drawPass1.shaderPass = null;
        state.drawPass2.shaderPass = null;
        if (state.swActive) before.push(state.swRasterPass1);
        if (state.swSplit) {
            state.exportPass1.setup(cameraComponent, renderTarget, lightLayer, clears);
            state.drawPass1.setup(cameraComponent, renderTarget, lightLayer);
            before.push(state.exportPass1);
        } else {
            state.drawPass1.setup(cameraComponent, renderTarget, lightLayer, clears);
        }
        before.push(state.drawPass1);
        if (state.useOcclusion) {
            middle.push(state.hzb.mip0Pass, state.hzbMipsPass, state.cullPhase2Pass);
            if (state.swSplit) {
                state.exportPass2.setup(cameraComponent, renderTarget, lightLayer);
                middle.push(state.exportPass2);
            }
            state.drawPass2.setup(cameraComponent, renderTarget, lightLayer);
            middle.push(state.drawPass2);
        }
    }

    /**
     * Called by the forward renderer while building the frame graph, in place of the camera
     * block's single main render pass. Emits the meshlet-aware pass order:
     *
     *   draw P1 (owns the camera clear) -> opaque scene passes (load) ->
     *   [HZB -> cull P2 -> draw P2] -> transparent scene passes (load)
     *
     * Meshlet depth is laid down first so scene opaque early-z-culls against it (and scene
     * geometry composites correctly with meshlets), the HZB sees meshlet and scene occluders,
     * and phase-2 disocclusion draws land before transparents and UI. One phase-1 draw covers
     * every world, as do the HZB build and the phase-2 draw; every world's phase-2 cull runs
     * between them.
     *
     * @param {FrameGraph} frameGraph - The frame graph being built.
     * @param {LayerComposition} layerComposition - The layer composition.
     * @param {RenderTarget|null} renderTarget - The block's render target.
     * @param {number} startIndex - First render action index of the block.
     * @param {number} endIndex - Last render action index of the block.
     * @param {CameraComponent} cameraComponent - The camera of the block.
     * @returns {boolean} True when the group emitted the block's passes; false leaves the
     * renderer's default path (no world drives this camera, passes already emitted this frame, or
     * non-full-viewport clears).
     */
    buildCameraPasses(frameGraph, layerComposition, renderTarget, startIndex, endIndex, cameraComponent) {
        const state = this._cameras.get(cameraComponent);
        if (!state || !state.views.length || state.passesAdded) {
            return false;
        }
        if (!cameraComponent.camera.fullSizeClearRect) {
            Debug.warnOnce('MeshletDirectorGroup: camera does not clear the full viewport; meshlet draws fall back to post-scene ordering (incorrect compositing with scene geometry).');
            return false;
        }
        state.passesAdded = true;

        const renderActions = layerComposition._renderActions;
        const renderer = this.renderer;
        const lightLayer = this._lightLayer();

        // meshlet P1 draws first and owns the camera clear; the scene passes load on top
        const firstAction = renderActions[startIndex];
        // per-camera scratch: this path runs every frame
        const { _passesBefore: before, _passesMiddle: middle, _clears: clears } = state;
        before.length = 0;
        middle.length = 0;
        clears.clearColor = firstAction.clearColor;
        clears.clearDepth = firstAction.clearDepth;
        clears.clearStencil = firstAction.clearStencil;
        this._addCameraPasses(state, cameraComponent, renderTarget, lightLayer, clears, before, middle);
        for (const pass of before) frameGraph.addPass(pass);

        // split the block at its first transparent render action
        let splitIndex = endIndex + 1;
        for (let j = startIndex; j <= endIndex; j++) {
            if (renderActions[j].transparent) {
                splitIndex = j;
                break;
            }
        }
        if (splitIndex > startIndex) {
            renderer.addMainRenderPass(frameGraph, layerComposition, renderTarget, startIndex, splitIndex - 1, true);
        }
        for (const pass of middle) frameGraph.addPass(pass);
        if (splitIndex <= endIndex) {
            renderer.addMainRenderPass(frameGraph, layerComposition, renderTarget, splitIndex, endIndex, true);
        }
        return true;
    }

    /**
     * @returns {Layer|null} The layer whose lights shade the meshlet draws.
     * @private
     */
    _lightLayer() {
        for (const director of this.directors) {
            if (director._lightLayer) return director._lightLayer;
        }
        return null;
    }
}

export { MeshletDirectorGroup };
