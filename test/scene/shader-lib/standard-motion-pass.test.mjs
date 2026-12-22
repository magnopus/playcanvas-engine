import { expect } from 'chai';

import { SEMANTIC_POSITION, SEMANTIC_TEXCOORD0, TYPE_FLOAT32 } from '../../../src/platform/graphics/constants.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { VertexFormat } from '../../../src/platform/graphics/vertex-format.js';
import { CameraShaderParams } from '../../../src/scene/camera-shader-params.js';
import {
    BLEND_NONE, BLEND_NORMAL, SHADER_MOTION, SHADER_PREPASS, SHADERDEF_UV0, TONEMAP_ACES
} from '../../../src/scene/constants.js';
import { LightList } from '../../../src/scene/lighting/light-list.js';
import { StandardMaterial } from '../../../src/scene/materials/standard-material.js';
import { createApp } from '../../app.mjs';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

// The motion pass renders the motion of the moving objects for the motion blur, with the minimal
// options, keeping the opacity of a blended material, and the glyph coverage of text, which decide
// the pixels it writes.
describe('Standard material in the motion pass', function () {

    let app;

    beforeEach(function () {
        jsdomSetup();
        app = createApp();
    });

    afterEach(function () {
        app.destroy();
        jsdomTeardown();
    });

    const createMaterial = (setup) => {
        const material = new StandardMaterial();
        setup?.(material);
        material.update();
        return material;
    };

    const createTexture = () => new Texture(app.graphicsDevice, { width: 4, height: 4 });

    const getOptions = (material, pass) => {
        const device = app.graphicsDevice;
        let options = null;

        // the options object is shared by the variants, so the values are copied
        material.onUpdateShader = (opts) => {
            options = {
                lights: opts.litOptions.lights.length,
                clusteredLightingEnabled: opts.litOptions.clusteredLightingEnabled,
                blendType: opts.litOptions.blendType,
                useMsdf: opts.litOptions.useMsdf,
                toneMapping: opts.defines.get('TONEMAP'),
                diffuseMap: opts.diffuseMap,
                opacityMap: opts.opacityMap,
                msdfMap: opts.msdfMap
            };
            return opts;
        };

        const cameraShaderParams = new CameraShaderParams();
        cameraShaderParams.toneMapping = TONEMAP_ACES;

        material.getShaderVariant({
            device,
            scene: app.scene,
            objDefs: SHADERDEF_UV0,
            pass,
            cameraShaderParams,
            viewUniformFormat: app.renderer.getViewUniformFormat(false, new LightList()),
            vertexFormat: new VertexFormat(device, [
                { semantic: SEMANTIC_POSITION, components: 3, type: TYPE_FLOAT32 },
                { semantic: SEMANTIC_TEXCOORD0, components: 2, type: TYPE_FLOAT32 }
            ])
        });

        return options;
    };

    it('evaluates only the opacity, keeping the blend type, without lighting and tone mapping', function () {
        const material = createMaterial((m) => {
            m.diffuseMap = createTexture();
            m.opacityMap = createTexture();
            m.blendType = BLEND_NORMAL;
        });

        const options = getOptions(material, SHADER_MOTION);

        expect(options.diffuseMap).to.not.equal(true);
        expect(options.opacityMap).to.equal(true);
        expect(options.lights).to.equal(0);
        expect(options.clusteredLightingEnabled).to.equal(false);
        expect(options.toneMapping).to.equal('NONE');
        expect(options.blendType).to.equal(BLEND_NORMAL);
    });

    it('evaluates the glyph coverage of text, which does not leak into the other minimal passes', function () {
        const material = createMaterial((m) => {
            m.msdfMap = createTexture();
            m.blendType = BLEND_NORMAL;
        });

        const motion = getOptions(material, SHADER_MOTION);
        expect(motion.useMsdf).to.equal(true);
        expect(motion.msdfMap).to.equal(true);

        const prepass = getOptions(material, SHADER_PREPASS);
        expect(prepass.useMsdf).to.equal(false);
        expect(prepass.msdfMap).to.equal(false);
    });

    it('generates a shader for an opaque material', function () {
        const material = createMaterial();
        const options = getOptions(material, SHADER_MOTION);
        expect(options.blendType).to.equal(BLEND_NONE);
        expect(options.useMsdf).to.equal(false);
    });
});
