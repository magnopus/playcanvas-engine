import { Color } from '../../../../core/math/color.js';
import { Mat4 } from '../../../../core/math/mat4.js';
import { PIXELFORMAT_RGBA16F } from '../../../../platform/graphics/constants.js';
import { RenderPass } from '../../../../platform/graphics/render-pass.js';
import { RenderTarget } from '../../../../platform/graphics/render-target.js';
import { Texture } from '../../../../platform/graphics/texture.js';
import { BLEND_NORMAL, BLEND_PREMULTIPLIED, SHADER_MOTION } from '../../../../scene/constants.js';
import { StandardMaterial } from '../../../../scene/materials/standard-material.js';

/**
 * @import { Camera } from '../../../../scene/camera.js'
 * @import { CameraFrame } from '../../../render-passes/camera-frame.js'
 * @import { MeshInstance } from '../../../../scene/mesh-instance.js'
 */

// the blend types which write the motion of a surface through the blend state of its material, as
// the motion pass outputs an alpha of 1
const blendTypesWithMotion = new Set([BLEND_NORMAL, BLEND_PREMULTIPLIED]);

/**
 * @typedef {object} InstanceMotion
 * @property {Mat4} prev - The world transform of the mesh instance in the frame it was last seen.
 * @property {Mat4} delta - The transform from its current world positions to its previous ones.
 * @property {number} frame - The frame it was last seen in.
 */

/**
 * A render pass rendering the motion of the moving objects to a texture, in the
 * {@link SHADER_MOTION} pass: the offset to the previous position in normalized device
 * coordinates, the linear depth and a coverage of 1. As Unity URP and Unreal Engine do, only the
 * skinned mesh instances, and those whose transform changed since the previous frame, are
 * rendered: the motion of the rest is the camera's, reconstructed from the scene depth.
 *
 * The previous position applies the rigid motion of the node of the mesh instance to its current
 * world position, so the motion of skinned and instanced meshes is that of their node, and the
 * animation of their bones does not blur.
 *
 * @ignore
 */
class RenderPassObjectMotion extends RenderPass {
    /**
     * The texture the motion is rendered to.
     *
     * @type {Texture}
     */
    motionTexture;

    /**
     * @type {CameraFrame}
     * @private
     */
    _cameraFrame;

    /**
     * @type {WeakMap<MeshInstance, InstanceMotion>}
     * @private
     */
    _instances = new WeakMap();

    /** @private */
    _opaque = [];

    /** @private */
    _blended = [];

    /** @private */
    _viewProjection = new Mat4();

    /** @private */
    _prevViewProjection = new Mat4();

    /** @private */
    _inverse = new Mat4();

    /** @private */
    _hasPrev = false;

    /** @private */
    _frame = 0;

    /**
     * @param {CameraFrame} cameraFrame - The camera frame whose camera's scene is rendered.
     */
    constructor(cameraFrame) {
        const device = cameraFrame.app.graphicsDevice;
        super(device);
        this._cameraFrame = cameraFrame;

        this.motionTexture = new Texture(device, {
            name: 'ObjectMotion',
            width: 1,
            height: 1,
            format: PIXELFORMAT_RGBA16F,
            mipmaps: false
        });
        const renderTarget = new RenderTarget({
            name: 'ObjectMotion',
            colorBuffer: this.motionTexture,
            depth: true
        });
        this.init(renderTarget);
        this.setClearColor(new Color(0, 0, 0, 0));
        this.setClearDepth(1);

        // the values of the mesh instances rendered without one of their own
        const identity = Mat4.IDENTITY.data;
        const { scope } = device;
        this._viewProjectionId = scope.resolve('matrix_motionViewProjection');
        this._prevViewProjectionId = scope.resolve('matrix_motionPrevViewProjection');
        this._viewProjectionId.setValue(identity);
        this._prevViewProjectionId.setValue(identity);
        scope.resolve('matrix_motionPrevModelDelta').setValue(identity);
    }

    destroy() {
        this.renderTarget?.destroyTextureBuffers();
        this.renderTarget?.destroy();
        this.renderTarget = null;
        super.destroy();
    }

    /**
     * @param {number} width - The width of the scene.
     * @param {number} height - The height of the scene.
     */
    resize(width, height) {
        this.renderTarget.resize(width, height);
    }

    /**
     * Restarts the history, so that nothing moved in the next frame.
     */
    reset() {
        this._hasPrev = false;
    }

    execute() {
        const camera = this._cameraFrame.cameraComponent.camera;
        this._viewProjection.mul2(camera.projectionMatrix, camera.viewMatrix);
        if (!this._hasPrev) {
            this._prevViewProjection.copy(this._viewProjection);
        }
        this._viewProjectionId.setValue(this._viewProjection.data);
        this._prevViewProjectionId.setValue(this._prevViewProjection.data);

        this.collect(camera);
        this.draw(camera, this._opaque);
        this.draw(camera, this._blended);

        this._prevViewProjection.copy(this._viewProjection);
        this._hasPrev = true;
    }

    /**
     * Collects the moving mesh instances of the layers rendered before the post-processing, which
     * are the ones it blurs.
     *
     * @param {Camera} camera - The camera.
     * @private
     */
    collect(camera) {
        const frame = ++this._frame;
        const { app, options } = this._cameraFrame;
        const composition = app.scene.layers;
        const { layerList, subLayerList } = composition;
        for (let i = 0; i < layerList.length; i++) {
            const layer = layerList[i];
            const transparent = subLayerList[i];
            if (composition.isSubLayerRenderedByCamera(i, camera)) {
                const culled = layer.getCulledInstances(camera);
                this.collectFrom(transparent ? culled.transparent : culled.opaque, transparent, frame);
            }
            if (layer.id === options.lastSceneLayerId && transparent === options.lastSceneLayerIsTransparent) {
                break;
            }
        }
    }

    /**
     * @param {MeshInstance[]} meshInstances - The culled mesh instances of a sub-layer.
     * @param {boolean} transparent - Whether the sub-layer is transparent.
     * @param {number} frame - The frame.
     * @private
     */
    collectFrom(meshInstances, transparent, frame) {
        for (let i = 0; i < meshInstances.length; i++) {
            const meshInstance = meshInstances[i];

            // only the standard material implements the motion pass
            const material = meshInstance.material;
            if (!(material instanceof StandardMaterial)) continue;
            if (transparent ? !blendTypesWithMotion.has(material.blendType) : !material.depthWrite) continue;

            const current = meshInstance.node.getWorldTransform();
            let state = this._instances.get(meshInstance);
            if (!state) {
                state = { prev: new Mat4(), delta: new Mat4(), frame: 0 };
                this._instances.set(meshInstance, state);
                meshInstance.setParameter('matrix_motionPrevModelDelta', state.delta.data);
            }

            // a mesh instance in several layers is collected once
            if (state.frame === frame) continue;

            // a mesh instance not seen in the previous frame has no history, and has not moved
            const moved = this._hasPrev && state.frame === frame - 1 && !state.prev.equals(current);
            if (moved) {
                state.delta.mul2(state.prev, this._inverse.copy(current).invert());
            } else {
                state.delta.setIdentity();
            }
            state.prev.copy(current);
            state.frame = frame;

            if (moved || meshInstance.skinInstance) {
                (transparent ? this._blended : this._opaque).push(meshInstance);
            }
        }
    }

    /**
     * @param {Camera} camera - The camera.
     * @param {MeshInstance[]} meshInstances - The mesh instances to render.
     * @private
     */
    draw(camera, meshInstances) {
        if (meshInstances.length) {
            const renderer = this._cameraFrame.app.renderer;
            renderer.renderForwardLayer(camera, this.renderTarget, null, false, SHADER_MOTION, {
                meshInstances,
                fullViewport: true
            });
            meshInstances.length = 0;
        }
    }
}

export { RenderPassObjectMotion };
