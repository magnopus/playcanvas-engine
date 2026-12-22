import { MATERIAL_RECORD, MATERIAL_RECORD_U32S, MATERIAL_TEXTURE_SLOTS } from './constants.js';

// Each entry is one vec4. The same field order drives the CPU writer and WGSL declaration.
// The texture addresses come from the world after resource-local indices have been rebased.
const fields = ['base', 'surface', 'specular', 'coat', 'coatTint', 'fuzz', 'subsurface', 'transmission', 'emission', 'geometry', 'volume', 'diffusion', 'maps'];
const stride = fields.length * 4 + 3 * MATERIAL_TEXTURE_SLOTS;

const openPbrStruct = /* wgsl */ `
struct MeshletSurface {
    ${fields.map(name => `${name}: vec4f,`).join('\n    ')}
    slotWords: array<u32, ${MATERIAL_TEXTURE_SLOTS}>,
    slotTransforms: array<vec2u, ${MATERIAL_TEXTURE_SLOTS}>,
}
`;

// OpenPBR transmission coefficients in units of one authored depth. Add the
// smallest neutral extinction that keeps absorption non-negative in all channels.
// Store single-scattering albedo and the corresponding neutral transmittance.
const volumeCoefficients = (color, scatter) => {
    const extinction = color.map(c => -Math.log(Math.max(1e-6, Math.min(c, 1))));
    const shift = Math.max(0, ...extinction.map((e, i) => scatter[i] - e));
    const albedo = extinction.map((e, i) => Math.max(0, scatter[i]) / Math.max(e + shift, 1e-8));
    return [...albedo, Math.exp(-shift)];
};

/**
 * Independent OpenPBR surface records. Texture transforms and slot addresses are shared with
 * the geometry streamer. No StandardMaterial shading parameters or reserved words are used.
 *
 * @ignore
 */
class OpenPBRTable {
    constructor(count) {
        this.data = new Float32Array(count * stride);
        this.bits = new Uint32Array(this.data.buffer);
    }

    write(index, p, addresses) {
        const src = index * MATERIAL_RECORD_U32S;
        const offset = index * stride;
        const tint = p.transmission_color ?? [1, 1, 1];
        const depth = p.geometry_thin_walled ? 0 : Math.max(p.transmission_depth ?? 0, 0);
        const radius = Math.max(0, p.subsurface_radius ?? 0.01);
        const scale = p.subsurface_radius_scale ?? [1, 0.5, 0.25];
        // OpenPBR thin-wall subsurface transmission fraction (1 + g) / 2.
        // Store the fraction separately from weight, which can be textured.
        const g = Math.max(-1, Math.min(1, p.subsurface_scatter_anisotropy ?? 0));
        const values = {
            base: [...(p.base_color ?? [0.8, 0.8, 0.8]), p.base_weight ?? 1],
            surface: [p.base_metalness ?? 0, p.specular_roughness ?? 0.3, p.specular_ior ?? 1.5, p.specular_weight ?? 1],
            specular: [...(p.specular_color ?? [1, 1, 1]), p.specular_roughness_anisotropy ?? 0],
            coat: [p.coat_weight ?? 0, p.coat_roughness ?? 0, p.coat_ior ?? 1.6, p.fuzz_roughness ?? 0.5],
            coatTint: [...(p.coat_color ?? [1, 1, 1]), p.coat_darkening ?? 1],
            fuzz: [...(p.fuzz_color ?? [1, 1, 1]), p.fuzz_weight ?? 0],
            subsurface: [...(p.subsurface_color ?? [0.8, 0.8, 0.8]), p.subsurface_weight ?? 0],
            transmission: [...tint, p.transmission_weight ?? 0],
            emission: [...(p.emission_color ?? [1, 1, 1]), p.emission_luminance ?? 0],
            geometry: [p.geometry_opacity ?? 1, p.geometry_thin_walled ? 1 : 0, p.base_diffuse_roughness ?? 0, depth],
            volume: depth && p.transmission_scatter ? volumeCoefficients(tint, p.transmission_scatter) : [0, 0, 0, 1],
            diffusion: [...scale.map(c => Math.max(0, c) * radius), p.transmission_extra_roughness ?? 0],
            maps: [p.surfaceMasks ? 1 : 0, p.fuzzRoughnessPower ?? 0, p.subsurfaceBaseGain ?? 0, (1 + g) * 0.5]
        };
        fields.forEach((key, i) => this.data.set(values[key], offset + i * 4));
        const start = src + MATERIAL_RECORD.SLOT_WORDS;
        this.bits.set(addresses.subarray(start, start + 3 * MATERIAL_TEXTURE_SLOTS), offset + fields.length * 4);
    }
}

export { OpenPBRTable, openPbrStruct };
