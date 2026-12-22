import { expect } from 'chai';

import { dressComputeDevice, makeMeshletResource } from './meshlet-test-utils.mjs';
import { Mat4 } from '../../../src/core/math/mat4.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { Preprocessor } from '../../../src/core/preprocessor.js';
import { planWorlds } from '../../../src/framework/components/meshlet/meshlet-world-planner.js';
import { PIXELFORMAT_DEPTH } from '../../../src/platform/graphics/constants.js';
import { RenderTarget } from '../../../src/platform/graphics/render-target.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { WebgpuReadbackPool } from '../../../src/platform/graphics/webgpu/webgpu-readback-pool.js';
import { Camera } from '../../../src/scene/camera.js';
import { LAYERID_WORLD, SHADOW_PCF3_32F, SHADOW_PCSS_32F } from '../../../src/scene/constants.js';
import { GraphNode } from '../../../src/scene/graph-node.js';
import { Light } from '../../../src/scene/light.js';
import { StandardMaterial } from '../../../src/scene/materials/standard-material.js';
import { MESHLET_BUCKET_COUNT, MESHLET_BUCKET_MASKED, MESHLET_COUNTER, MESHLET_COUNTER_U32S, SHADOW_PROBE_COUNTER, SHADOW_RASTER as R } from '../../../src/scene/meshlet/constants.js';
import { MeshletDirectorGroup } from '../../../src/scene/meshlet/meshlet-director-group.js';
import { MESHLET_DIRECTOR_SETTINGS } from '../../../src/scene/meshlet/meshlet-director.js';
import { OpenPBRMaterial } from '../../../src/scene/meshlet/meshlet-openpbr-material.js';
import { MeshletShadowDemand } from '../../../src/scene/meshlet/meshlet-shadow-demand.js';
import { MeshletVirtualShadow } from '../../../src/scene/meshlet/meshlet-virtual-shadow.js';
import ltc from '../../../src/scene/shader-lib/wgsl/chunks/lit/frag/ltc.js';
import { createApp } from '../../app.mjs';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

const BASE_URL = 'http://meshlets.test/';

describe('MeshletDirectorGroup', function () {

    let app;
    let device;
    let group;
    let renderer;
    let layer;
    let comp;
    let cameraComponent;
    let savedFetch;
    let savedRead;
    let savedWarn;

    const makeCameraComponent = (renderTarget = null) => {
        const node = new GraphNode();
        node.setPosition(0, 5, 20);
        const camera = new Camera(device);
        camera.node = node;
        return { camera, entity: node, fov: 45, renderTarget, framePasses: undefined };
    };

    beforeEach(function () {
        jsdomSetup();
        app = createApp();
        device = app.graphicsDevice;
        dressComputeDevice(device);
        // no network and no GPU readbacks: root loads and demand reads stay pending
        savedFetch = globalThis.fetch;
        globalThis.fetch = () => new Promise(() => {});
        savedRead = WebgpuReadbackPool.prototype.read;
        WebgpuReadbackPool.prototype.read = () => new Promise(() => {});
        savedWarn = console.warn;
        console.warn = () => {};

        renderer = {
            meshletDirector: null,
            calls: [],
            addMainRenderPass(...args) {
                this.calls.push(['main', args[3], args[4], args[5]]);
            }
        };
        group = new MeshletDirectorGroup(device);
        group.bindRenderer(renderer);
        layer = { id: LAYERID_WORLD };
        cameraComponent = makeCameraComponent();
        comp = { cameras: [cameraComponent], getLayerById: id => (id === LAYERID_WORLD ? layer : null) };
    });

    afterEach(function () {
        group.destroy();
        globalThis.fetch = savedFetch;
        WebgpuReadbackPool.prototype.read = savedRead;
        console.warn = savedWarn;
        app.destroy();
        app = null;
        device = null;
        jsdomTeardown();
    });

    // finalizes `worlds` worlds of one streamed resource each and runs a frame
    const finalizeStreamed = (worlds = 1) => {
        group.resize(worlds);
        for (const director of group.directors) {
            director.world.addStreamedResource(makeMeshletResource(device), null, BASE_URL);
            director.finalize();
        }
        group.assignInstanceOffsets();
        group.update(comp);
    };

    it('partitions interleaved shaders into separate draws sharing one camera HZB', function () {
        const resources = Array.from({ length: 3 }, () => makeMeshletResource(device, { materialFlags: 0 }));
        resources[1].openPbrMaterials = [{ specular_ior: 1.7 }];
        const groups = resources.map(resource => ({ resource, components: [] }));
        const { plans } = planWorlds(groups, { poolBytes: 0, texturePoolBytes: 0 }, Infinity, [], []);
        expect(plans.map(p => p.groups.length)).to.deep.equal([2, 1]);
        group.setShadowViewBudget(10);
        group.resize(plans.length);
        group.occlusionEnabled = true;
        const depthBuffer = new Texture(device, { width: 64, height: 64, format: PIXELFORMAT_DEPTH });
        const rt = new RenderTarget({ depthBuffer });
        cameraComponent.renderTarget = rt;
        group.directors.forEach((director, i) => {
            expect(director.shadowRenderer.maxShadowViews).to.equal(10);
            for (const { resource } of plans[i].groups) {
                director.world.addStreamedResource(resource, null, BASE_URL);
            }
            director.finalize();
        });
        group.assignInstanceOffsets();
        group.update(comp);
        const [standard, openPbr] = group.directors.map(d => d.world);
        expect(standard.litMaterials[0]).to.be.instanceOf(StandardMaterial);
        expect(openPbr.litMaterials[0]).to.be.instanceOf(OpenPBRMaterial);
        expect(openPbr.litMaterials[0]).not.to.be.instanceOf(StandardMaterial);
        for (const [world, scale] of [[standard, '16.0'], [openPbr, '1.0']]) {
            for (const material of [...world.litMaterials, ...Object.values(world.litResolveMaterials)]) {
                expect(material.getDefine('MESHLET_ANISOTROPY')).to.equal(world === openPbr);
                const defines = ['LIT_AREA_LIGHT_RADIANCE', 'LIT_LTC_PERCEPTUAL_ROUGHNESS']
                .filter(name => material.getDefine(name))
                .map(name => `#define ${name}\n`).join('');
                const shader = Preprocessor.run(defines + ltc);
                expect(shader).to.include(`const areaDiffuseScale: f32 = ${scale};`);
                expect(shader.includes('saturate(1.0 - gloss)')).to.equal(world === openPbr);
            }
        }
        expect(openPbr.litMaterials[0].getParameter('materialTable').data).to.equal(openPbr.openPbrBuffer);
        const state = group._cameras.get(cameraComponent);
        const views = group.directors.map(d => d.views.get(cameraComponent));
        for (const view of views) {
            expect(view.useOcclusion).to.equal(true);
            expect(view.hzb).to.equal(state.hzb);
        }
        for (const pass of [state.drawPass1, state.drawPass2]) {
            expect(pass.meshInstances.map(mi => mi.material)).to.deep.equal([...standard.litMaterials, ...openPbr.litMaterials]);
        }
        rt.destroy();
        depthBuffer.destroy();
    });

    it('replays only masked indirect ranges for solid and thin transmission after the grab', function () {
        const director = group.directors[0];
        for (const thin of [false, true]) {
            const resource = makeMeshletResource(device, { materialFlags: 0 });
            resource.openPbrMaterials = [{ transmission_weight: 1, geometry_thin_walled: thin }];
            director.world.addStreamedResource(resource, null, BASE_URL);
        }
        group.occlusionEnabled = true;
        const depthBuffer = new Texture(device, { width: 64, height: 64, format: PIXELFORMAT_DEPTH });
        const colorBuffer = new Texture(device, { width: 64, height: 64 });
        const rt = new RenderTarget({ colorBuffer, depthBuffer });
        cameraComponent.renderTarget = rt;
        director.finalize();
        group.assignInstanceOffsets();
        group.update(comp);
        expect(director.world.indexWorst[MESHLET_BUCKET_MASKED]).to.be.greaterThan(0);
        expect(director.world.indexWorst[0]).to.equal(0);
        const state = group._cameras.get(cameraComponent);
        const draws = director.views.get(cameraComponent).meshInstances;
        const passes = group.buildCameraFramePasses(cameraComponent, rt, false, true);
        expect(passes.afterGrab).to.deep.equal([state.solidPass, state.transmissionPass]);
        expect(state.solidPass.shaderPass).not.to.equal(state.transmissionPass.shaderPass);
        for (const pass of passes.afterGrab) {
            expect(pass.meshInstances).to.deep.equal([draws[MESHLET_BUCKET_MASKED], draws[MESHLET_BUCKET_COUNT + MESHLET_BUCKET_MASKED]]);
            expect(pass.meshInstances[0].getParameter('meshletTransmissionDepth').data).to.equal(state.hzb.texture);
            const exit = pass.beforePasses[0];
            expect(exit.meshInstances).to.equal(pass.meshInstances);
            expect(exit.renderTarget).to.equal(state.exitTarget);
            expect(exit.resizeSource).to.equal(rt);
            expect(exit.depthStencilOps.clearDepth).to.equal(true);
            expect(pass.meshInstances[0].getParameter('meshletExitMap').data).to.equal(state.exitTarget.colorBuffer);
            expect(pass.depthStencilOps.clearDepth).to.equal(false);
        }
        const fallback = group.buildCameraFramePasses(cameraComponent, rt, false, false);
        expect(fallback.afterGrab).to.deep.equal([]);
        expect(state.drawPass1.shaderPass).to.equal(null);
        expect(state.drawPass2.shaderPass).to.equal(null);
        rt.destroy();
        colorBuffer.destroy();
        depthBuffer.destroy();
    });

    it('registers with the renderer and hands every director its settings, including later ones', function () {
        expect(renderer.meshletDirector).to.equal(group);
        expect(group.directors).to.have.lengthOf(1);
        const first = group.directors[0];
        for (const name of Object.keys(MESHLET_DIRECTOR_SETTINGS)) {
            expect(first[name], name).to.deep.equal(MESHLET_DIRECTOR_SETTINGS[name]);
        }
        group.dagPixelThreshold = 5;
        group.bucketThresholdScales = [2, 2, 2];
        group.occlusionEnabled = false;
        group.resize(2);
        for (const director of group.directors) {
            expect(director.group).to.equal(group);
            expect(director.renderer).to.equal(renderer);
            expect(director.fetchScheduler).to.equal(group.fetchScheduler);
            expect(director.cullShaders).to.equal(group.cullShaders);
            expect(director.dagPixelThreshold).to.equal(5);
            expect(director.bucketThresholdScales).to.deep.equal([2, 2, 2]);
            expect(director.occlusionEnabled).to.equal(false);
        }
    });

    it('emits the meshlet-aware camera block: phase 1 with the clear, opaque, then transparent', function () {
        finalizeStreamed(2);
        const views = group.directors.map(d => d.views.get(cameraComponent));
        const state = group._cameras.get(cameraComponent);
        const frameGraph = {
            passes: [],
            addPass(pass) {
                this.passes.push(pass);
            }
        };
        const renderActions = [
            { clearColor: true, clearDepth: true, clearStencil: false, transparent: false },
            { transparent: false },
            { transparent: true },
            { transparent: true }
        ];
        const emitted = group.buildCameraPasses(frameGraph, { _renderActions: renderActions }, null, 0, 3, cameraComponent);
        expect(emitted).to.equal(true);
        expect(frameGraph.passes, 'one phase-1 draw for every world').to.deep.equal([state.drawPass1]);
        expect(renderer.calls, 'opaque 0..1 then transparent 2..3, both stripped of clears').to.deep.equal([['main', 0, 1, true], ['main', 2, 3, true]]);
        expect(state.drawPass1.colorOps.clear).to.equal(true);
        expect(state.drawPass1.depthStencilOps.clearDepth).to.equal(true);
        expect(state.drawPass1.depthStencilOps.clearStencil).to.equal(false);
        expect(state.drawPass1.meshInstances).to.deep.equal(views.flatMap(v => v.meshInstances.slice(0, MESHLET_BUCKET_COUNT)));
        expect(state.drawPass1.layerRenderSteps[0].layer).to.equal(layer);

        expect(group.buildCameraPasses(frameGraph, { _renderActions: renderActions }, null, 0, 3, cameraComponent), 'once per frame').to.equal(false);
        expect(group.buildCameraPasses(frameGraph, { _renderActions: renderActions }, null, 0, 3, makeCameraComponent()), 'not our camera').to.equal(false);
    });

    it('lights independent meshlet draws even when the borrowed layer has no meshes', function () {
        finalizeStreamed();
        const state = group._cameras.get(cameraComponent);
        const target = new Texture(device, { width: 64, height: 64 });
        const rt = new RenderTarget({ colorBuffer: target, depth: false });
        Object.assign(layer, {
            hasClusteredLights: true,
            meshInstances: [],
            getLightIdHash: () => 1,
            clusteredLightsSet: new Set()
        });
        group.buildCameraFramePasses(cameraComponent, rt, true);
        const allocator = app.renderer.worldClustersAllocator;
        const regular = { layer };
        const meshlets = state.drawPass1.layerRenderSteps[0];
        allocator.reset();
        allocator.request(regular);
        allocator.request(meshlets);
        allocator.upload(app.scene.lighting);
        expect(regular.lightClusters).to.equal(null);
        expect(meshlets.lightClusters).to.exist;
        expect(allocator.count).to.equal(1);

        layer.meshInstances.push({});
        allocator.upload(app.scene.lighting);
        expect(regular.lightClusters).to.equal(meshlets.lightClusters);
        expect(allocator.count).to.equal(1);
        rt.destroy();
        target.destroy();
    });

    it('collects shadow demand once after the final opaque draw across worlds', function () {
        group.occlusionEnabled = false;
        finalizeStreamed(2);
        const state = group._cameras.get(cameraComponent);
        const target = new Texture(device, { width: 64, height: 64 });
        const rt = new RenderTarget({ colorBuffer: target, depth: false });
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300);
        group.shadowDemand = demand;
        expect(group.wantsSceneDepth(cameraComponent)).to.equal(true);
        expect(group.wantsSceneDepth(makeCameraComponent())).to.equal(false);
        expect(group.buildCameraFramePasses(cameraComponent, rt, true).middle).to.deep.equal([demand]);
        state.useOcclusion = true;
        const passes = group.buildCameraFramePasses(cameraComponent, rt, true);
        expect(passes.middle.slice(-2)).to.deep.equal([state.drawPass2, demand]);
        rt.destroy();
        target.destroy();
    });

    it('projects jittered receiver rays at the current depth resolution and handles missing depth', function () {
        const camera = cameraComponent.camera;
        const sun = new GraphNode();
        const demand = new MeshletShadowDemand(device, camera, sun, 300);
        group.shadowDemand = demand;
        demand.execute();
        expect(demand.skipped).to.equal(1);

        camera.fov = 90;
        camera.aspectRatio = 2;
        const projection = Camera.applyShaderProjectionTransform(camera.projectionMatrix, new Mat4(), false, true);
        projection.data[8] += 0.01;
        const viewProjection = new Mat4().mul2(projection, camera.viewMatrix);
        camera._storeShaderMatrices(viewProjection, 0.01, 0, 1);
        const depth = new Texture(device, { width: 200, height: 100 });
        camera.framePasses = [{ sceneDepthTexture: depth }];
        demand.execute();
        expect(demand.rayX[0]).to.be.closeTo(2, 1e-4);
        expect(demand.rayX[2]).to.be.closeTo(0.02, 1e-4);
        expect(demand.rayY[2]).to.be.closeTo(1, 1e-4);
        expect(demand.rayY[3]).to.equal(-20);
        expect(demand.settings[0]).to.be.closeTo(64 / 50, 1e-4);
        depth.destroy();
    });

    it('limits fog demand to the shadow range and consumes it for just one frame', function () {
        const camera = cameraComponent.camera;
        const demand = new MeshletShadowDemand(device, camera, new GraphNode(), 65, 512, 32, 1, 'virtual');
        group.shadowDemand = demand;
        const depth = new Texture(device, { width: 1280, height: 720 });
        camera.framePasses = [{ sceneDepthTexture: depth }];
        camera.farClip = 100;
        demand.fogDistance = 250;
        demand.execute();
        expect(demand.fogParams[0]).to.equal(65);
        expect(demand.fogParams[1]).to.equal(2);
        demand.execute();
        expect(demand.fogParams[0]).to.equal(0);
        depth.destroy();
    });

    it('tracks the camera far plane and shares active levels with virtual lighting', function () {
        const camera = cameraComponent.camera;
        const light = new Light(device, true);
        light._node = new GraphNode();
        const demand = new MeshletShadowDemand(device, camera, light, 0, 512, 32, 1, 'virtual');
        group.shadowDemand = demand;
        expect(demand.sun).to.equal(light._node);
        expect(demand.casters.virtual.light).to.equal(light);
        const depth = new Texture(device, { width: 1280, height: 720 });
        camera.framePasses = [{ sceneDepthTexture: depth }];
        camera.farClip = 1000;
        demand.execute();
        const virtual = demand.casters.virtual;
        const levels = virtual.settings[3];
        expect(virtual.settings[1]).to.equal(1000);
        camera.farClip = 60000;
        demand.execute();
        expect(virtual.settings[1]).to.equal(60000);
        expect(demand.settings[3], 'sky clear in reciprocal view depth').to.equal(Math.fround(1 / 60000));
        expect(virtual.settings[3]).to.be.above(levels);
        expect(virtual.settings[3]).to.equal(demand.settings[2]);
        demand.distance = 300;
        demand.execute();
        expect(virtual.settings[1]).to.equal(300);
        expect(virtual.settings[3]).to.be.below(levels);
        depth.destroy();
        light.destroy();
    });

    it('switches virtual PCSS on the light without invalidating resident pages', function () {
        device.textureFloatFilterable = true;
        const light = new Light(device, true);
        const probe = {
            sun: new GraphNode(), right: new Float32Array(3), up: new Float32Array(3), direction: new Vec3()
        };
        const virtual = new MeshletVirtualShadow(device, { casterBounds: new Float32Array(4) }, { reset() {} });
        virtual.light = light;
        const material = new StandardMaterial();
        virtual.update(probe, []);
        virtual.bind(material, probe);
        const epoch = virtual.settings[2];
        expect(material.getDefine('MESHLET_VIRTUAL_PCSS')).to.equal(false);
        light.shadowType = SHADOW_PCSS_32F;
        virtual.update(probe, []);
        expect(material.getDefine('MESHLET_VIRTUAL_PCSS')).to.equal(true);
        expect(material.getDefine('MESHLET_PCSS_TEMPORAL')).to.equal(false);
        virtual.temporal = true;
        expect(material.getDefine('MESHLET_PCSS_TEMPORAL')).to.equal(true);
        const added = new StandardMaterial();
        virtual.bind(added, probe);
        expect(added.getDefine('MESHLET_PCSS_TEMPORAL')).to.equal(true);
        virtual.temporal = false;
        expect(added.getDefine('MESHLET_PCSS_TEMPORAL')).to.equal(false);
        expect(material.getDefine('MESHLET_PCSS_TEMPORAL')).to.equal(false);
        const params = material.getParameter('virtualSoftParams').data;
        light.shadowSamples = 8;
        light.shadowBlockerSamples = 4;
        light.penumbraSize = 0.125;
        light.penumbraFalloff = 2;
        expect([...params]).to.deep.equal([8, 4, 0.125, 2]);
        light.shadowBlockerSamples = 0;
        expect(params[1]).to.equal(0);
        light.shadowType = SHADOW_PCF3_32F;
        virtual.update(probe, []);
        expect(material.getDefine('MESHLET_VIRTUAL_PCSS')).to.equal(false);
        expect(virtual.settings[2]).to.equal(epoch);
        virtual.destroy();
        added.destroy();
        material.destroy();
        light.destroy();
    });

    it('replays receiver readbacks in order and skips failed samples', function () {
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300);
        group.shadowDemand = demand;
        const [first, second, third] = demand.queue;
        demand.pending = 3;
        first.counts[0] = 7;
        third.counts[0] = 20;
        demand.complete(third, false);
        demand.complete(second, true);
        expect(demand.samples).to.equal(0);
        demand.complete(first, false);
        expect(demand).to.include({ pending: 0, samples: 2, skipped: 1, totalFallback: 7, totalPixels: 27 });
    });

    it('refines virtual casters against the requesting eye as well as the shadow texel pitch', function () {
        finalizeStreamed();
        const director = group.directors[0];
        director.priorityProjScale = 800;
        director.pixelScale = 1.5;
        director.dagPixelThreshold = 2;
        director.shadowThresholdScale = 4;
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 1, 1, true);
        group.shadowDemand = demand;
        const probe = demand.casters;
        // Exercise traversal without allocating a WebGPU atlas on the null device.
        probe.virtual = { update() {}, publish() {}, destroy() {} };
        const counts = demand.queue[0].counts;
        counts[0] = 1;
        demand.cache.update(counts, 0, 0);
        const eye = cameraComponent.entity.getPosition().clone();
        probe.enqueue(demand.cache, eye);
        eye.set(10, 10, 10);
        probe.dispatch(group.directors);
        const culler = probe.views.get(director).culler;
        expect(culler.priorityOrigin).to.deep.equal(cameraComponent.entity.getPosition());
        expect(culler.priorityProjScale).to.equal(800);
        expect(culler.cameraLodThreshold).to.equal(3 * director.budget.pressureScale);
        expect(culler.dagPixelThreshold).to.equal(8);

        // A dense page must still be able to escape the geometry limit. The first
        // retry preserves quality, the next relaxes both LOD tests together.
        for (let retry = 1; retry <= 2; retry++) {
            demand.cache.reject(0, demand.cache.tickets[0]);
            demand.cache.update(counts, 0, 0);
            probe.enqueue(demand.cache, eye);
            probe.dispatch(group.directors);
            expect(culler.cameraLodThreshold).to.equal(3 * director.budget.pressureScale * retry);
            expect(culler.orthoScale).to.equal(64 / retry);
        }
    });

    it('replays only scheduled tiles, with signed coordinates and borders, once per world', function () {
        finalizeStreamed(2);
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 1, 1, true);
        group.shadowDemand = demand;
        const probe = demand.casters;
        const calls = [];
        device.computeDispatch = (chain, name) => calls.push(name);
        const counts = demand.queue[0].counts;
        counts[1023] = 4;
        counts[1024] = 2;
        demand.cache.update(counts, 0, 0);
        probe.enqueue(demand.cache, cameraComponent.entity.getPosition());
        demand.cache.update(counts, 0, 0);
        probe.enqueue(demand.cache, cameraComponent.entity.getPosition());
        probe.dispatch(group.directors);
        expect(calls).to.deep.equal(['MeshletCasterTraversal', 'MeshletCasterOverlap', 'MeshletCasterTraversal', 'MeshletCasterOverlap']);
        const view = probe.views.get(group.directors[0]);
        expect(view.indexBuffer).to.equal(null);
        expect(view.recordsBuffer).to.equal(null);
        expect(view.culler.cameraLodThreshold).to.equal(0);
        const cull = view.culler.meshletCull;
        expect(cull.getParameter('shadowCount')).to.equal(1);
        expect([...cull.getParameter('shadowTiles[0]').slice(0, 4)]).to.deep.equal([-0.96875, -0.96875, 1, 64]);
        expect(cull.shader.definition.cshader).to.include('touchesTile');
        expect(cull.shader.definition.cshader).not.to.include('records[recordIndex]');
        expect(view.culler.rootAdmit[0].shader.definition.cshader).not.to.include('atomicMax(&requests');
        expect(group.cullShaders.meshletCull.definition.cshader).not.to.include('touchesTile');
        probe.dispatch(group.directors);
        expect([...cull.getParameter('shadowTiles[0]').slice(0, 4)]).to.deep.equal([1.9375, 1.9375, 2, 32]);
        demand.cache.update(counts, 0, 0);
        probe.enqueue(demand.cache, cameraComponent.entity.getPosition());
        calls.length = 0;
        probe.dispatch(group.directors);
        expect(calls).to.deep.equal([]);
        expect(probe.totals.samples).to.equal(1);
    });

    it('splits sparse dirty levels into independent cuts sharing scratch and freezes the reference', function () {
        finalizeStreamed();
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 32, 1, 'compare');
        group.shadowDemand = demand;
        const probe = demand.casters;
        const calls = [];
        device.computeDispatch = (chain, name) => calls.push(name);
        const counts = demand.queue[0].counts;
        counts[7 * 1024] = 12;
        counts[1] = 9;
        counts[0] = 16;
        demand.cache.update(counts, 0, 0);
        probe.enqueue(demand.cache, cameraComponent.entity.getPosition());
        demand.cache.reset();
        probe.dispatch(group.directors);
        expect(calls).to.deep.equal([
            'MeshletCasterTraversal', 'MeshletCasterOverlap',
            'MeshletCasterTraversal', 'MeshletCasterOverlap',
            'MeshletCombinedTraversal', 'MeshletCombinedOverlap'
        ]);
        const view = probe.views.get(group.directors[0]);
        const cuts = probe.cullers.get(view);
        expect(cuts.map(c => c.orthoScale)).to.deep.equal([64, 0.5, 64]);
        expect(cuts.map(c => c.meshletCull.getParameter('shadowCount'))).to.deep.equal([2, 1, 3]);
        expect(cuts.every(c => c.view === view)).to.equal(true);
        expect(view.visBitsBuffer).not.to.equal(view.world.dummyBits);
        expect(cuts[0].meshletCull.shader.definition.cshader).to.include('atomicOr(&visBits');
    });

    it('pairs projected and sphere overlap on one selection with distinct cross-level claims', function () {
        finalizeStreamed();
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 32, 1, 'levelBounds');
        group.shadowDemand = demand;
        const probe = demand.casters;
        const calls = [];
        device.computeDispatch = (chain, name) => calls.push(name);
        const counts = demand.queue[0].counts;
        counts[1024] = 4;
        counts[0] = 2;
        demand.cache.update(counts, 0, 0);
        probe.enqueue(demand.cache, cameraComponent.entity.getPosition());
        probe.dispatch(group.directors);
        const passes = ['MeshletCasterTraversal', 'MeshletSphereOverlap', 'MeshletCasterOverlap'];
        expect(calls).to.deep.equal([...passes, ...passes]);
        const view = probe.views.get(group.directors[0]);
        expect(view.sphereBitsBuffer).not.to.equal(view.visBitsBuffer);
        for (const culler of probe.cullers.get(view)) {
            const projected = culler.meshletCull;
            const sphere = culler.meshletCullPhase2;
            expect(projected.getParameter('selectedMeshlets')).to.equal(sphere.getParameter('selectedMeshlets'));
            expect(projected.getParameter('shadowTiles[0]')).to.equal(sphere.getParameter('shadowTiles[0]'));
            expect(projected.getParameter('visBits')).to.equal(view.visBitsBuffer);
            expect(sphere.getParameter('visBits')).to.equal(view.sphereBitsBuffer);
            expect(projected.getParameter('pagePool')).to.equal(view.world.pagePool);
            expect(projected.shader.definition.cshader).to.include('boundsTouchTile');
            expect(projected.shader.definition.cshader).to.include('meshletPagePosition(page, vertex');
            expect(sphere.shader.definition.cshader).not.to.include('boundsTouchTile');
        }
        expect(group.cullShaders.meshletCull.definition.cshader).not.to.include('boundsTouchTile');
    });

    it('reads the raster allocation once after all world counters and flags partial batches', function () {
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 32, 1, true);
        group.shadowDemand = demand;
        const probe = demand.casters;
        probe.raster = { destroy() {} };
        const b = 2 * MESHLET_COUNTER_U32S;
        const data = new Uint32Array(b + R.HEADER_WORDS);
        data[SHADOW_PROBE_COUNTER.EMITTED] = 45;
        data[MESHLET_COUNTER_U32S + SHADOW_PROBE_COUNTER.EMITTED] = 55;
        data[b + R.PAGES] = 2;
        data[b + R.TRIANGLES] = 70;
        data[b + R.INDICES] = 210;
        data[b + R.DEPTH_SAMPLES] = 80;
        probe.record(data, [100, 100], 2, 3);
        expect(probe.totals).to.include({ tiles: 3, emitted: 100, rasterPages: 2, rasterOverflow: 1, rasterTriangles: 70 });
        expect(probe.totals).to.include({ rasterIndices: 210, depthSamples: 80, straySamples: 0 });
    });

    it('counts paired results once across worlds and keeps reference overflows separate', function () {
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 32, 1, 'compare');
        group.shadowDemand = demand;
        const words = new Uint32Array(6 * MESHLET_COUNTER_U32S);
        for (let i = 0; i < 6; i++) {
            const b = i * MESHLET_COUNTER_U32S;
            words[b + SHADOW_PROBE_COUNTER.TRIANGLES] = i % 3 === 1 ? 0 : 30;
            words[b + SHADOW_PROBE_COUNTER.PER_LEVEL] = i % 3 === 2 ? 60 : 30;
            words[b + SHADOW_PROBE_COUNTER.EMITTED] = i % 3 === 2 ? 90 : 40;
            words[b + MESHLET_COUNTER.CUT_QUEUE_END] = 5;
        }
        const samples = [];
        demand.casters.onSample = n => samples.push(n);
        demand.casters.record(words, [5, 5, 4, 5, 5, 4], 2, 3, 3);
        expect(samples).to.deep.equal([160]);
        expect(demand.casters.totals).to.include({
            samples: 1,
            tiles: 3,
            cuts: 2,
            tasks: 20,
            limited: 0,
            triangles: 60,
            perLevel: 120,
            emitted: 160,
            combinedTriangles: 60,
            combinedPerLevel: 120,
            combinedEmitted: 180,
            combinedTasks: 8,
            combinedLimited: 1
        });
    });

    it('totals caster copies across worlds and flags clipped queue demand once per batch', function () {
        const demand = new MeshletShadowDemand(device, cameraComponent.camera, new GraphNode(), 300, 512, 32, 1, true);
        group.shadowDemand = demand;
        const words = new Uint32Array(2 * MESHLET_COUNTER_U32S);
        for (const offset of [0, MESHLET_COUNTER_U32S]) {
            words[offset + SHADOW_PROBE_COUNTER.SPHERE_TRIANGLES] = 35;
            words[offset + SHADOW_PROBE_COUNTER.SPHERE_PER_LEVEL] = 45;
            words[offset + SHADOW_PROBE_COUNTER.SPHERE_EMITTED] = 85;
            words[offset + SHADOW_PROBE_COUNTER.TRIANGLES] = 30;
            words[offset + SHADOW_PROBE_COUNTER.PER_LEVEL] = 40;
            words[offset + SHADOW_PROBE_COUNTER.EMITTED] = 70;
            words[offset + MESHLET_COUNTER.CUT_QUEUE_END] = 12;
        }
        demand.casters.record(words, [10, 9], 2, 5);
        expect(demand.casters.totals).to.include({ sphereTriangles: 70, spherePerLevel: 90, sphereEmitted: 170 });
        expect(demand.casters.totals).to.include({
            samples: 1, tiles: 5, tasks: 19, limited: 1, triangles: 60, perLevel: 80, emitted: 140
        });
    });

    it('hands a CameraFrame its before and middle passes', function () {
        finalizeStreamed();
        const state = group._cameras.get(cameraComponent);
        const camera = cameraComponent.camera;
        camera.clearColorBuffer = true;
        camera.clearDepthBuffer = false;
        camera.clearStencilBuffer = false;
        const colorBuffer = new Texture(device, { width: 64, height: 64 });
        const rt = new RenderTarget({ colorBuffer, depth: false });
        const passes = group.buildCameraFramePasses(cameraComponent, rt, true);
        expect(passes.before).to.deep.equal([state.drawPass1]);
        expect(passes.middle, 'single-phase: nothing between opaque and transparent').to.deep.equal([]);
        expect(state.drawPass1.renderTarget).to.equal(rt);
        expect(state.drawPass1.colorOps.clear).to.equal(true);
        expect(state.drawPass1.depthStencilOps.clearDepth).to.equal(false);
        expect(state.passesAdded).to.equal(true);
        expect(group.buildCameraFramePasses(makeCameraComponent(), rt, true)).to.equal(null);

        state.useOcclusion = true;
        const twoPhase = group.buildCameraFramePasses(cameraComponent, rt, false);
        expect(twoPhase.middle).to.deep.equal([state.hzb.mip0Pass, state.hzbMipsPass, state.cullPhase2Pass, state.drawPass2]);
        expect(state.drawPass1.colorOps.clear, 'no clear when the CameraFrame says so').to.equal(false);
        rt.destroy();
        colorBuffer.destroy();
    });

    it('drops a camera\'s shared state once no world has a view of it', function () {
        finalizeStreamed();
        expect(group._cameras.has(cameraComponent)).to.equal(true);
        group.cameras = [makeCameraComponent()];
        group.update(comp);
        expect(group._cameras.has(cameraComponent)).to.equal(false);
    });
});
