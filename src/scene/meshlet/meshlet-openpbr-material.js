import { CULLFACE_NONE, FUNC_ALWAYS, FUNC_EQUAL, FUNC_LESSEQUAL } from '../../platform/graphics/constants.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import litForwardMain from '../shader-lib/wgsl/chunks/lit/frag/pass-forward/litForwardMain.js';
import { LitMaterial } from '../materials/lit-material.js';
import { MESHLET_BUCKET_MASKED, MESHLET_BUCKET_OPAQUE } from './constants.js';
import { openPbrExit, openPbrLayerFilter, openPbrFrontend, openPbrCombine, openPbrFresnel } from './shaders/openpbr-wgsl.js';

// Attenuate only environment contributions, before direct lighting and scene transmission.
const skyBackend = (backend) => {
    const terms = [
        ['addAmbient(-litArgs_worldNormal);', 'dDiffuseLight', '-litArgs_worldNormal'],
        ['addAmbient(litArgs_worldNormal);', 'dDiffuseLight', 'litArgs_worldNormal'],
        ['addReflectionCC(ccReflDirW, litArgs_clearcoat_gloss);', 'ccReflection', 'ccReflDirW'],
        ['addReflectionSheen(litArgs_worldNormal, dViewDirW, litArgs_sheen_gloss);', 'sReflection', 'dReflDirW'],
        ['addReflection(dReflDirW, litArgs_gloss);', 'dReflection', 'dReflDirW']
    ];
    backend = backend.replace('var output: FragmentOutput;', `$&
    #ifdef OPENPBR_SKY
        let opSky = opReadSky(litArgs_worldPosition, litArgs_worldNormal);
    #endif
    `);
    for (const [call, term, direction] of terms) {
        const visibility = `opSkyVisibility(opSky, ${direction})`;
        const factor = term === 'dReflection' ? `vec4f(vec3f(${visibility}), 1.0)` : visibility;
        backend = backend.replace(call, `$&
            #ifdef OPENPBR_SKY
                ${term} *= ${factor};
            #endif`);
    }
    return backend;
};

/**
 * OpenPBR meshlet pipeline. LitMaterial provides render passes, shadow sampling, clustered
 * light iteration and environment bindings. Surface evaluation and layering live in WGSL.
 *
 * @ignore
 */
class OpenPBRMaterial extends LitMaterial {
    constructor(chunks, bucket, resolve = '') {
        super();
        this.name = `OpenPBR-${resolve || bucket}`;
        this.usedUvs = [];
        this.hasSpecular = true;
        this.ggxSpecular = true;
        this.hasClearCoat = true;
        this.hasSheen = true;
        this.hasDiffuseTransmission = true;
        this.twoSidedLighting = bucket !== MESHLET_BUCKET_OPAQUE;
        if (this.twoSidedLighting) this.cull = CULLFACE_NONE;
        if (bucket === MESHLET_BUCKET_MASKED) this.alphaTest = 0.5;
        this.setDefine('PICK_CUSTOM_ID', true);
        this.setDefine('LIT_AREA_LIGHT_RADIANCE', true);
        this.setDefine('LIT_LTC_PERCEPTUAL_ROUGHNESS', true);
        this.setDefine('MESHLET_ANISOTROPY', true);
        if (resolve) {
            const stencil = resolve === 'stencil';
            const pick = resolve === 'pick';
            this.depthState = new DepthState(stencil ? FUNC_ALWAYS : (pick ? FUNC_LESSEQUAL : FUNC_EQUAL), pick);
            this.setDefine('MESHLET_VISBUFFER_RESOLVE', true);
            if (!stencil) this.setDefine('MESHLET_VIS_FRAG_DEPTH', true);
        }
        this.shaderChunkWGSL = openPbrFrontend;
        this.getShaderChunks('wgsl').add({
            ...chunks,
            ...(bucket === MESHLET_BUCKET_MASKED && {
                litForwardMainPS: `#ifdef MESHLET_EXIT\n${openPbrExit}\n#else\n${litForwardMain}\n#endif`,
                litEngineDeclarationVS: `${chunks.litEngineDeclarationVS}\nvar<storage, read> materialTable : array<MeshletSurface>;\n`,
                litEngineMainEndVS: chunks.litEngineMainEndVS + openPbrLayerFilter
            }),
            // Area lights use the same coat IOR as the other light paths.
            litForwardBackendPS: skyBackend(chunks.litForwardBackendPS).replace('let ccLTCReflectance: f32 = 0.04;', 'let ccLTCReflectance: f32 = opCoatF0;'),
            fresnelSchlickPS: openPbrFresnel,
            combinePS: openPbrCombine
        });
        this.shaderChunksVersion = '2.8';
        this.setParameter('material_reflectivity', 1);
    }
}

export { OpenPBRMaterial };
