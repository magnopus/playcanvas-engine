import { CULLFACE_NONE, FUNC_ALWAYS, FUNC_EQUAL, FUNC_LESSEQUAL } from '../../platform/graphics/constants.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import { StandardMaterial } from '../materials/standard-material.js';
import { MESHLET_BUCKET_MASKED, MESHLET_BUCKET_OPAQUE } from './constants.js';

/**
 * The engine-lit meshlet forward material: a StandardMaterial whose vertex stage is replaced by
 * page-pool vertex pulling and whose fragment frontend reads the 32-word material record - and,
 * with streamed textures, samples the resident tail arrays (see
 * shaders/meshlet-lit-chunks-wgsl.js, built per world). Inherits the full lit backend -
 * clustered lights, received shadows, IBL/ambient, fog - plus the engine's env-atlas binding
 * and shader-variant plumbing.
 *
 * The caller binds the world's storage buffers (meshletRecordPool, objectData, records, pagePool,
 * materialTable, texResidency when textured), pageSizeWords, recordSlotWords, recordBaseWords, and the family tail
 * textures as material parameters.
 *
 * One material per draw bucket - they differ only in the two pieces of pipeline state that
 * cannot vary within an indirect draw: backface culling, and whether the alpha-test discard is
 * compiled in. Keeping the discard out of the opaque buckets is what preserves early-Z.
 *
 * @param {number} bucket - MESHLET_BUCKET_OPAQUE / _OPAQUE_TWO_SIDED / _MASKED.
 * @param {object} chunks - The chunk override map from buildMeshletLitChunks (shared per world).
 * @returns {StandardMaterial} The material.
 * @ignore
 */
function createMeshletLitMaterial(bucket, chunks) {
    const twoSided = bucket !== MESHLET_BUCKET_OPAQUE;
    const masked = bucket === MESHLET_BUCKET_MASKED;
    const material = new StandardMaterial();
    material.name = ['MeshletLit', 'MeshletLitTwoSided', 'MeshletLitMasked'][bucket];

    // metalness workflow; the actual values come from the material record in the overridden
    // frontend chunks - these properties only drive the lit-option defines
    material.useMetalness = true;
    material.diffuse.set(1, 1, 1);
    material.metalness = 1;
    material.gloss = 1;

    if (masked) {
        // any value > 0 compiles LIT_ALPHA_TEST; the overridden alphaTestPS chunk compares
        // against the per-record cutoff, not this uniform
        material.alphaTest = 0.5;
    }
    if (twoSided) {
        material.cull = CULLFACE_NONE;
        material.twoSidedLighting = true;
    }

    // the pick id comes from objectData, not from the per-mesh-instance uniform
    material.setDefine('PICK_CUSTOM_ID', true);

    material.getShaderChunks('wgsl').add(chunks);
    material.shaderChunksVersion = '2.8';
    material.update();
    return material;
}

/**
 * The depth state of each kind of visibility buffer resolve (see
 * {@link createMeshletLitResolveMaterial}).
 */
const RESOLVE_DEPTH = {
    // gated by the stencil the export pass wrote: no depth test, so early stencil applies
    stencil: [FUNC_ALWAYS, false],
    // the export pass's exact depth, tested EQUAL after the hardware clusters
    depth: [FUNC_EQUAL, false],
    // the picker's: composites with the hardware draws by depth, drawn first
    pick: [FUNC_LESSEQUAL, true]
};

/**
 * Creates a lit visibility buffer resolve material: the engine-lit meshlet material with the
 * visResolve chunk set of {@link buildMeshletLitChunks} - a full-screen triangle shading the
 * software-rasterized pixels of one world (see MeshletDirector#rasterMode). Two-sided lighting
 * is on for every pixel: the software rasterizer culled the one-sided bucket's back faces, so
 * the facing (from the triangle's winding) only flips the two-sided bucket's normals.
 *
 * @param {object} chunks - The world's visResolve chunk set.
 * @param {'stencil'|'depth'|'pick'} kind - 'stencil' shades where the export pass's stencil
 * still marks a software pixel (the stencil test is set per mesh instance, with the phase as
 * the reference); 'depth' re-exports the depth and tests it EQUAL, for targets without stencil;
 * 'pick' is the picker's, depth tested LESSEQUAL against the hardware draws.
 * @returns {StandardMaterial} The material.
 * @ignore
 */
function createMeshletLitResolveMaterial(chunks, kind) {
    const material = new StandardMaterial();
    material.name = `MeshletLitResolve_${kind}`;
    material.useMetalness = true;
    material.diffuse.set(1, 1, 1);
    material.metalness = 1;
    material.gloss = 1;
    material.cull = CULLFACE_NONE;
    material.twoSidedLighting = true;
    const [func, write] = RESOLVE_DEPTH[kind];
    material.depthState = new DepthState(func, write);
    material.setDefine('PICK_CUSTOM_ID', true);
    material.setDefine('MESHLET_VISBUFFER_RESOLVE', true);
    if (kind !== 'stencil') {
        material.setDefine('MESHLET_VIS_FRAG_DEPTH', true);
    }
    material.getShaderChunks('wgsl').add(chunks);
    material.shaderChunksVersion = '2.8';
    material.update();
    return material;
}

export { createMeshletLitMaterial, createMeshletLitResolveMaterial };
