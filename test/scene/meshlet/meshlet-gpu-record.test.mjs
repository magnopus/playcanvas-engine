import { expect } from 'chai';

import {
    MESHLET_DATA as M, MESHLET_DATA_U32S, MESHLET_GPU as G, MESHLET_GPU_COUNT_BITS, MESHLET_GPU_FLAGS_SHIFT, MESHLET_GPU_U32S
} from '../../../src/scene/meshlet/constants.js';
import { packMeshletRecords } from '../../../src/scene/meshlet/meshlet-gpu-record.js';

// one baked record with a cone whose apex sits `offAxis` off the axis line through the centre
const bakedRecord = ({ center = [1, 2, 3], radius = 2, axis = [0, 0, 1], t = 1.5, offAxis = [0, 0, 0], cutoff = 0.5 } = {}) => {
    const u = new Uint32Array(MESHLET_DATA_U32S);
    const f = new Float32Array(u.buffer);
    f.set([...center, radius], M.SPHERE);
    f.set(center.map((c, i) => c - axis[i] * t + offAxis[i]), M.CONE_APEX);
    f.set(axis, M.CONE_AXIS);
    f[M.CONE_CUTOFF] = cutoff;
    u[M.VERTICES_OFFSET] = 1234;
    u[M.TRIANGLE_OFFSET] = 40000;
    u[M.TRIANGLE_COUNT] = 128;
    u[M.VERTEX_COUNT] = 255;
    u[M.FLAGS] = 0b1011;
    u[M.PAGE] = 70000;
    u[M.UV_CHANNEL_MASK] = 0x30003;
    u[M.UV_EXTENT] = 0x3c003c00;
    f[M.CLUSTER_ERROR] = 0.25;
    return u;
};

const pack = (baked) => {
    const out = new Uint32Array(MESHLET_GPU_U32S);
    packMeshletRecords(baked, out, 1);
    return out;
};

// the cull's apex test (meshletCullWGSL): culled when the camera looks along the axis at the apex
const culls = (apex, axis, cutoff, camera) => {
    const v = apex.map((a, i) => a - camera[i]);
    const len = Math.hypot(...v);
    return len > 1e-5 && (v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2]) / len >= cutoff + 1e-3;
};

describe('packMeshletRecords', function () {

    it('packs offsets, counts and flags into shared words and keeps the rest', function () {
        const baked = bakedRecord();
        const gpu = pack(baked);
        const f = new Float32Array(gpu.buffer);
        expect(gpu[G.OFFSETS] & 0xFFFF).to.equal(1234);
        expect(gpu[G.OFFSETS] >>> 16).to.equal(40000);
        const countMask = (1 << MESHLET_GPU_COUNT_BITS) - 1;
        expect(gpu[G.COUNTS] & countMask).to.equal(128);
        expect((gpu[G.COUNTS] >>> MESHLET_GPU_COUNT_BITS) & countMask).to.equal(255);
        expect(gpu[G.COUNTS] >>> MESHLET_GPU_FLAGS_SHIFT).to.equal(0b1011);
        expect(gpu[G.MESHLET], 'primitive-local index').to.equal(0);
        expect(gpu[G.UV_EXTENT]).to.equal(0x3c003c00);
        expect(f[G.CLUSTER_ERROR]).to.equal(0.25);
        expect(Array.from(f.subarray(G.SPHERE, G.SPHERE + 4))).to.deep.equal([1, 2, 3, 2]);
        expect(f[G.CONE_CUTOFF]).to.equal(0.5);
    });

    it('numbers the records from the first one\'s primitive-local index', function () {
        const baked = new Uint32Array(3 * MESHLET_DATA_U32S);
        const out = new Uint32Array(3 * MESHLET_GPU_U32S);
        packMeshletRecords(baked, out, 3, 40);
        expect([0, 1, 2].map(m => out[m * MESHLET_GPU_U32S + G.MESHLET])).to.deep.equal([40, 41, 42]);
    });

    it('stores an on-axis apex as its distance back along the axis', function () {
        const f = new Float32Array(pack(bakedRecord({ t: 1.5 })).buffer);
        expect(f[G.CONE_APEX_T]).to.be.closeTo(1.5, 1e-5);
        expect(f[G.CONE_APEX_T]).to.be.at.least(1.5);
        expect(new Float32Array(pack(bakedRecord({ cutoff: 1 })).buffer)[G.CONE_APEX_T], 'no cone').to.equal(0);
    });

    it('never culls a camera position the baked cone would draw, with the apex off the axis', function () {
        let seed = 7;
        const random = () => {
            seed = (seed * 1664525 + 1013904223) >>> 0;
            return seed / 4294967296;
        };
        let agreed = 0;
        for (let r = 0; r < 200; r++) {
            const axis = [random() - 0.5, random() - 0.5, random() - 0.5];
            const len = Math.hypot(...axis);
            axis.forEach((v, i) => (axis[i] = v / len));
            const center = [random() * 200 - 100, random() * 200 - 100, random() * 200 - 100];
            const radius = 0.5 + random() * 4;
            const offAxis = [random() - 0.5, random() - 0.5, random() - 0.5].map(v => v * radius * 1e-3);
            const cutoff = random() * 0.99;
            const baked = bakedRecord({ center, radius, axis, t: random() * radius, offAxis, cutoff });
            const bf = new Float32Array(baked.buffer);
            const gf = new Float32Array(pack(baked).buffer);
            const bakedApex = Array.from(bf.subarray(M.CONE_APEX, M.CONE_APEX + 3));
            const axisF = Array.from(gf.subarray(G.CONE_AXIS, G.CONE_AXIS + 3));
            const packedApex = Array.from(gf.subarray(G.SPHERE, G.SPHERE + 3)).map((c, i) => Math.fround(c - Math.fround(axisF[i] * gf[G.CONE_APEX_T])));
            for (let k = 0; k < 200; k++) {
                // cameras around the cone's boundary, where a wrong apex would show
                const along = random() * 40 * radius;
                const side = [random() - 0.5, random() - 0.5, random() - 0.5].map(v => v * along * 2);
                const camera = bakedApex.map((a, i) => a - axisF[i] * along + side[i]);
                if (culls(packedApex, axisF, gf[G.CONE_CUTOFF], camera)) {
                    expect(culls(bakedApex, axisF, bf[M.CONE_CUTOFF], camera), 'packed culls only where the baked cone does').to.equal(true);
                    agreed++;
                }
            }
        }
        expect(agreed, 'the packed cone still culls').to.be.above(1000);
    });

    it('rejects a record outside the packed ranges', function () {
        const baked = bakedRecord();
        baked[M.TRIANGLE_OFFSET] = 0x10000;
        expect(() => pack(baked)).to.throw(/GPU record ranges/);
    });
});
