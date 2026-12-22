import { expect } from 'chai';

import { MATERIAL_RECORD, MATERIAL_RECORD_U32S } from '../../../src/scene/meshlet/constants.js';
import { OpenPBRTable } from '../../../src/scene/meshlet/openpbr-table.js';

describe('OpenPBRTable', function () {
    it('keeps authored zeros, defaults and rebased texture bits in separate aligned records', function () {
        const addresses = new Uint32Array(2 * MATERIAL_RECORD_U32S);
        addresses[MATERIAL_RECORD_U32S + MATERIAL_RECORD.SLOT_WORDS] = 0x01000007;
        addresses[MATERIAL_RECORD_U32S + MATERIAL_RECORD.SLOT_TRANSFORMS] = 0x7fc0ffff;
        const table = new OpenPBRTable(2);
        table.write(0, {}, addresses);
        table.write(1, { base_weight: 0, specular_roughness: 0, specular_ior: 2, coat_weight: 0.5 }, addresses);
        const stride = 64;
        expect(table.data.length).to.equal(2 * stride);
        expect(table.data[3]).to.equal(1);
        expect(table.data[6]).to.equal(1.5);
        expect(table.data[stride + 3]).to.equal(0);
        expect(table.data[stride + 5]).to.equal(0);
        expect(table.data[stride + 6]).to.equal(2);
        expect(table.data[stride + 12]).to.equal(0.5);
        expect(table.bits[stride + 52]).to.equal(0x01000007);
        expect(table.bits[stride + 56]).to.equal(0x7fc0ffff);
    });

    it('packs per-channel radii in metres and keeps map controls independent of transmission roughness', function () {
        const table = new OpenPBRTable(1);
        table.write(0, {
            subsurface_radius: 0.125,
            subsurface_radius_scale: [1, 0, 0.25],
            transmission_extra_roughness: 0.5,
            surfaceMasks: true,
            fuzzRoughnessPower: 1.5
        }, new Uint32Array(MATERIAL_RECORD_U32S));
        expect(Array.from(table.data.slice(44, 52))).to.deep.equal([0.125, 0, 0.03125, 0.5, 1, 1.5, 0, 0.5]);
    });

    it('splits thin-wall subsurface energy by anisotropy independently of radius and weight', function () {
        const table = new OpenPBRTable(1);
        const addresses = new Uint32Array(MATERIAL_RECORD_U32S);
        for (const [g, fraction] of [[-1, 0], [0, 0.5], [0.5, 0.75], [1, 1]]) {
            table.write(0, {
                geometry_thin_walled: true,
                subsurface_weight: 0.25,
                subsurface_radius: 0,
                subsurface_scatter_anisotropy: g
            }, addresses);
            expect(table.data[27]).to.equal(0.25);
            expect(table.data[51]).to.equal(fraction);
        }
    });

    it('converts absorbing and scattering inputs to bounded volume coefficients', function () {
        const table = new OpenPBRTable(1);
        const addresses = new Uint32Array(MATERIAL_RECORD_U32S);
        const p = { transmission_depth: 0.125, transmission_color: [1, Math.exp(-1), 0.25] };
        table.write(0, p, addresses);
        expect(table.data[39]).to.equal(0.125);
        expect(Array.from(table.data.slice(40, 44))).to.deep.equal([0, 0, 0, 1]);
        const scattering = { ...p, transmission_scatter: [1, 1, 0] };
        table.write(0, scattering, addresses);
        expect(Array.from(table.data.slice(40, 43))).to.deep.equal([1, 0.5, 0]);
        expect(table.data[43]).to.be.closeTo(Math.exp(-1), 1e-6);
        for (const surface of [{ ...scattering, geometry_thin_walled: true }, { ...scattering, transmission_depth: 0 }]) {
            table.write(0, surface, addresses);
            expect(table.data[39]).to.equal(0);
            expect(Array.from(table.data.slice(40, 44))).to.deep.equal([0, 0, 0, 1]);
        }
    });
});
