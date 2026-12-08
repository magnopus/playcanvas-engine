import { expect } from 'chai';
import { stub } from 'sinon';

import { Mat4 } from '../../../src/core/math/mat4.js';
import { PIXELFORMAT_R32F } from '../../../src/platform/graphics/constants.js';
import { NullGraphicsDevice } from '../../../src/platform/graphics/null/null-graphics-device.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { Camera } from '../../../src/scene/camera.js';
import { RenderPassShaderQuad } from '../../../src/scene/graphics/render-pass-shader-quad.js';
import { MeshletHzb } from '../../../src/scene/meshlet/meshlet-hzb.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

describe('MeshletHzb', function () {
    it('preserves explicit half-resolution dimensions during frame updates', function () {
        jsdomSetup();
        const device = new NullGraphicsDevice(document.createElement('canvas'));
        device.supportsCompute = true;
        device.createComputeImpl = () => ({ destroy() {} });
        const depth = new Texture(device, { width: 1281, height: 851, format: PIXELFORMAT_R32F });
        const hzb = new MeshletHzb(device);
        stub(hzb, '_mip0Shader').returns(null);
        try {
            for (const [width, height] of [[1281, 851], [640, 480], [1, 1]]) {
                hzb.resize(depth, width, height, true);
                hzb.mip0Pass.frameUpdate();
                expect(hzb.texture.width).to.equal(Math.max(width >> 1, 1));
                expect(hzb.texture.height).to.equal(Math.max(height >> 1, 1));
                expect(hzb.width).to.equal(hzb.texture.width);
                expect(hzb.height).to.equal(hzb.texture.height);
            }
        } finally {
            hzb.destroy();
            depth.destroy();
            device.destroy();
            jsdomTeardown();
        }
    });

    it('is valid only once mip 0 has been built into the current pyramid', function () {
        jsdomSetup();
        const device = new NullGraphicsDevice(document.createElement('canvas'));
        device.supportsCompute = true;
        device.createComputeImpl = () => ({ destroy() {} });
        const depth = new Texture(device, { width: 64, height: 64, format: PIXELFORMAT_R32F });
        const hzb = new MeshletHzb(device);
        stub(hzb, '_mip0Shader').returns(null);
        const draw = stub(RenderPassShaderQuad.prototype, 'execute');
        try {
            let source = null;
            hzb.resize(depth, 64, 64, true, () => source);
            const pass = hzb.mip0Pass;
            expect(hzb.valid, 'a new pyramid holds nothing').to.equal(false);

            // no depth source this frame: nothing drawn, and the old contents are kept, not cleared
            pass.before();
            pass.execute();
            expect(draw.called).to.equal(false);
            expect(pass.colorOps.clear).to.equal(false);
            expect(hzb.valid).to.equal(false);

            source = depth;
            pass.before();
            pass.execute();
            expect(draw.calledOnce).to.equal(true);
            expect(pass.colorOps.clear, 'the quad writes every texel').to.equal(true);
            expect(hzb.valid).to.equal(true);

            hzb.resize(depth, 64, 64, true, () => source);
            expect(hzb.valid, 'same size: the pyramid is kept').to.equal(true);
            hzb.resize(depth, 128, 64, true, () => source);
            expect(hzb.valid, 'recreated').to.equal(false);
        } finally {
            draw.restore();
            hzb.destroy();
            depth.destroy();
            device.destroy();
            jsdomTeardown();
        }
    });

    describe('#setProjection', function () {
        // the float32 depth stored for view depth v
        const storedDepth = (projection, device, v) => {
            const m = Camera.applyShaderProjectionTransform(projection, new Mat4(), false, device.isWebGPU).data;
            const z = -v;
            return Math.fround((m[10] * z + m[14]) / (m[11] * z + m[15]));
        };

        // mip 0's decode, without its conservative step
        const decode = (hzb, d) => {
            const [x, y, z, w] = hzb.depthDecode;
            return (x - d * y) / (z - d * w);
        };

        // the precision float32 depth allows: worse with distance for perspective, and fixed
        // world units for orthographic
        const near = 0.1;
        const far = 10000;
        const cases = [
            { name: 'perspective', ortho: false, depths: [0.5, 3, 40, 200], tolerance: v => 1e-4 * v },
            { name: 'orthographic', ortho: true, depths: [0.5, 3, 40, 200, 4000, 9900], tolerance: () => (far - near) * 2 ** -22 }
        ];

        for (const { name, ortho, depths, tolerance } of cases) {
            it(`decodes ${name} depth into view depth`, function () {
                jsdomSetup();
                const device = new NullGraphicsDevice(document.createElement('canvas'));
                device.supportsCompute = true;
                device.isWebGPU = true;
                const hzb = new MeshletHzb(device);
                try {
                    const projection = new Mat4();
                    if (ortho) {
                        projection.setOrtho(-10, 10, -10, 10, near, far);
                    } else {
                        projection.setPerspective(60, 16 / 9, near, far);
                    }
                    hzb.setProjection(projection);
                    for (const v of depths) {
                        const decoded = decode(hzb, storedDepth(projection, device, v));
                        expect(Math.abs(decoded - v)).to.be.below(tolerance(v), `view depth ${v}`);
                    }
                } finally {
                    hzb.destroy();
                    device.destroy();
                    jsdomTeardown();
                }
            });
        }
    });
});
