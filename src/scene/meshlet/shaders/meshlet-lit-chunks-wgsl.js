import { Debug } from '../../../core/debug.js';
import litForwardBackend from '../../shader-lib/wgsl/chunks/lit/frag/pass-forward/litForwardBackend.js';
import {
    MATERIAL_FLAG_UNLIT, MATERIAL_SLOT, MATERIAL_SLOT_ABSENT, MATERIAL_TEXTURE_SLOTS, MESHLET_COUNTER, MESHLET_MAX_UV_CHANNELS,
    MESHLET_SW_TRI_BITS, MESHLET_TEX_NO_MINLOD, OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS, OBJECT_FLAG_HOVERED,
    OBJECT_FLAG_OUTLINED
} from '../constants.js';
import {
    meshletDecodeDrawIndexWGSL, meshletDecodeOct16WGSL, meshletDecodeTangentWGSL, meshletFetchVertexWGSL,
    meshletMaterialTableWGSL, meshletNormalMatrixWGSL, meshletObjectDataWGSL, meshletPageLayoutWGSL, meshletRecordPoolWGSL,
    meshletRecordsWGSL, meshletStructsWGSL, meshletTexResidencyWGSL
} from './meshlet-page-wgsl.js';

// Unreal's HQ lightmap encoding, which the EPIC lightmaps use: luminance is stored as
// log2(L + LIGHTMAP_LOG_BLACK_POINT), and a non-directional lightmap scales its irradiance by
// LIGHTMAP_NON_DIRECTIONAL_SCALE where a directional one would apply the SH directionality term
const LIGHTMAP_LOG_BLACK_POINT = 0.01858136;
const LIGHTMAP_NON_DIRECTIONAL_SCALE = 0.6;

/**
 * WGSL chunk overrides that turn a StandardMaterial into the meshlet forward material: the
 * vertex stage pulls geometry from the page pool via the frame's record + index buffers
 * (typed buffer views, decode and page layout in meshlet-page-wgsl.js), the fragment frontend
 * reads the material record (`materialTable[row].roughness`) instead of material_* uniforms, and - when the
 * world carries streamed textures - samples the per-family resident tail arrays through the
 * texResidency indirection (see textures/meshlet-textures.js). Everything else - clustered
 * lights, shadows, IBL, fog, tonemapping - is the engine's own lit backend.
 *
 * The litEngine* slots (not litUser*) are the engine-internal hook set; litUser* stays free for
 * application overrides. See shader-chunks-wgsl.js.
 *
 * Chunk contracts honoured (see wgsl/chunks/lit/vert/litMain.js):
 * - transformCoreVS supplies vertex_position, getModelMatrix(), getLocalPosition(). Replacing
 *   the `attribute` declaration with a private var removes the vertex buffer entirely - the
 *   WGSL processor only emits VertexInput fields for literal attribute lines. It also declares
 *   vertex_normal, which normalCoreVS would normally own - see the note there.
 * - normalCoreVS supplies getLocalNormal(), getNormalMatrix().
 * - litEngineMainStartVS runs first in vertexMain: it decodes pcVertexIndex and fills the
 *   private vars the engine chunks then consume.
 * - UV derivatives are cached in litEngineMainStartPS (uniform control flow) because sampling
 *   happens inside data-dependent branches where derivative builtins are illegal.
 *
 * The chunk set is built per world ({@link buildMeshletLitChunks}) - texture sampling, UV
 * varyings and tangent support are compiled in only when the world's resources carry them.
 *
 * The visibility buffer resolve variant (`visResolve`, see MeshletDirector#rasterMode) shades the
 * pixels the software rasterizer drew with the same frontend and backend: its vertex stage is a
 * full-screen triangle, and litEngineMainStartPS decodes the pixel's (record, triangle) from the
 * camera's visibility buffer, fetches the triangle's three vertices and overwrites the
 * fragment's private varying copies (and pcPosition / pcFrontFacing) with what the hardware
 * would have interpolated there - perspective-correct barycentrics, and UV derivatives
 * computed analytically from them, as a quad of a full-screen pass straddles triangles.
 *
 * @ignore
 */

/**
 * @param {object} options - What the world's resources carry.
 * @param {string} [options.surfaceStruct] - Optional custom MeshletSurface definition for the lit binding.
 * @param {number} [options.materialRows] - World material table size, including unassigned rows.
 * @param {boolean} options.textures - True when streamed textures (tail arrays) exist.
 * @param {number} options.uvChannels - UV channels to thread through (0 to MESHLET_MAX_UV_CHANNELS).
 * @param {boolean} options.tangents - True when pages carry oct16+sign tangents.
 * @param {boolean} [options.colors] - True when pages carry rgba8 vertex colours (COLOR_0), which
 * multiply the base colour as on the regular glTF path.
 * @param {boolean} [options.lightmaps] - True when placements carry streamed EPIC lightmaps.
 * @param {string} [options.forwardBackend] - Active device backend, including application overrides.
 * @param {number[]} [options.familySizes] - Fine slot-pool base size per family (4 entries).
 * @param {Array<{ slotLevels: number, tailLevels: number }>} [options.familyLevels] - Fine
 * levels above the tail and populated tail levels, per family.
 * @param {boolean} [options.visResolve] - Build the visibility buffer resolve variant: a
 * full-screen triangle shading the software-rasterized pixels of one world (no lightmaps - the
 * hybrid raster keeps lightmapped instances in hardware).
 * @returns {object} The chunk override map for StandardMaterial.getShaderChunks('wgsl').add().
 * @ignore
 */
function buildMeshletLitChunks({ surfaceStruct = '', materialRows = 0, textures = false, uvChannels = 0, tangents = false, colors = false, lightmaps = false, forwardBackend = litForwardBackend, familySizes = [], familyLevels = [], visResolve = false } = {}) {

    // Share the flat material word with the non-negative receiver error. Reserve the low bits
    // for the row, keeping the full f32 exponent and at least seven mantissa bits. Larger
    // tables (or an unknown size) keep the separate full-precision varying.
    const packed = materialRows > 0 && materialRows <= 65536;
    const rowMask = packed ? (1 << Math.ceil(Math.log2(materialRows))) - 1 : 0;
    const row = packed ? `(vMeshletMatRow & ${rowMask}u)` : 'vMeshletMatRow';
    const errorVarying = packed ? '' : /* wgsl */ `
        #ifdef MESHLET_VIRTUAL_SHADOW
            varying @interpolate(flat) vMeshletShadowError: f32;
        #endif
    `;

    // one varying + cached derivatives per channel; a slot picks its channel from its slot word
    const uvs = Array.from({ length: Math.min(uvChannels, MESHLET_MAX_UV_CHANNELS) }, (_, n) => n);
    const uv0 = uvs.length > 0;
    const tan = tangents && textures;
    const col = colors;
    const lightmapped = !visResolve && lightmaps && textures && uv0;

    // ------------------------------------------------------------------ vertex stage

    const transformCoreVS = /* wgsl */ `
        var<private> vertex_position: vec4f;

        // declared here rather than in normalCoreVS, which is only included when the pass needs
        // normals (shadow passes do not), because litEngineMainStartVS assigns it on every pass
        var<private> vertex_normal: vec3f;

        uniform matrix_viewProjection: mat4x4f;
        uniform pageSizeWords: u32;

        ${meshletRecordPoolWGSL}
        ${meshletObjectDataWGSL}
        ${meshletRecordsWGSL('read')}
        var<storage, read> pagePool : array<u32>;

        var<private> dMeshletModelMatrix: mat4x4f;

        fn getModelMatrix() -> mat4x4f {
            return dMeshletModelMatrix;
        }

        fn getLocalPosition(vertexPosition: vec3f) -> vec3f {
            return vertexPosition;
        }
    `;

    const normalCoreVS = /* wgsl */ `
        ${meshletNormalMatrixWGSL}

        fn getLocalNormal(vertexNormal: vec3f) -> vec3f {
            return vertexNormal;
        }

        fn getNormalMatrix(modelMatrix: mat4x4f) -> mat3x3f {
            return meshletNormalMatrix(modelMatrix);
        }
    `;

    // the struct block precedes every uniform in the stage (see meshletStructsWGSL); the
    // processor merges both stages' storage declarations, so both stages need all the structs
    const litEngineDeclarationVS = /* wgsl */ `
        ${meshletStructsWGSL}
        ${lightmapped ? 'varying @interpolate(flat) vMeshletInstance: u32;' : ''}
        ${errorVarying}
        varying @interpolate(flat) vMeshletMatRow: u32;
        var<private> dMeshletMatRow: u32;
        varying @interpolate(flat) vMeshletPickId: u32;
        var<private> dMeshletPickId: u32;
        #ifdef PCOUTLINE_PASS
        varying @interpolate(flat) vMeshletHovered: u32;
        var<private> dMeshletHovered: u32;
        #endif
        ${uvs.map(n => `varying vMeshletUv${n}: vec2f; var<private> dMeshletUv${n}: vec2f;`).join('\n        ')}
        ${tan ? `varying vMeshletTangentW: vec3f; var<private> dMeshletTangentW: vec3f;
        varying @interpolate(flat) vMeshletBtSign: f32; var<private> dMeshletBtSign: f32;` : ''}
        ${col ? 'varying vMeshletColor: vec4f; var<private> dMeshletColor: vec4f;' : ''}
    `;

    const litEngineCodeVS = /* wgsl */ `
        ${meshletDecodeDrawIndexWGSL}
        ${meshletDecodeOct16WGSL}
        ${tan ? meshletDecodeTangentWGSL : ''}
        ${meshletPageLayoutWGSL}
        ${meshletFetchVertexWGSL}
    `;

    const litEngineMainStartVS = /* wgsl */ `
        let meshletFetched = meshletFetchVertex(pcVertexIndex, uniform.pageSizeWords);
        let meshletInstance = meshletFetched.instance;
        let meshletIndex = meshletFetched.meshlet;
        let meshletPrimitive = meshletFetched.primitive;
        let meshletUvFloats = meshletPrimitive.uvFloatsPerVertex;
        let meshletHasTangents = meshletFetched.hasTangents;
        let meshletHasColors = meshletFetched.hasColors;
        let meshletGridOrigin = meshletPrimitive.gridOrigin;
        let meshletGridStep = meshletPrimitive.gridStep;
        let meshletLayout = meshletFetched.pageLayout;
        let meshletVert = meshletFetched.vertex;

        vertex_position = vec4f(meshletPagePosition(meshletLayout, meshletVert, meshletGridOrigin, meshletGridStep), 1.0);

        #ifdef PCOUTLINE_PASS
        // Selection is per instance (OBJECT_FLAG_OUTLINED / OBJECT_FLAG_HOVERED in the objectData
        // flags) because one indirect draw covers the whole world - there is no mesh instance
        // for the outline renderer to add to its layer. Instances in neither state collapse to a
        // single point, so the triangle is degenerate and never rasterises: they cost this vertex
        // fetch and nothing else.
        let meshletOutlineFlags = objectData[meshletInstance].flags;
        if ((meshletOutlineFlags & ${OBJECT_FLAG_OUTLINED | OBJECT_FLAG_HOVERED}u) == 0u) {
            vertex_position = vec4f(meshletGridOrigin, 1.0);
        }
        dMeshletHovered = select(0u, 1u, (meshletOutlineFlags & ${OBJECT_FLAG_HOVERED}u) != 0u);
        #endif
        vertex_normal = meshletDecodeOct16(pagePool[meshletLayout.normalBase + meshletVert]);
        dMeshletModelMatrix = meshletInstanceMatrix(meshletInstance);
        #ifdef SHADOW_PASS
        #if LIGHT_TYPE == DIRECTIONAL
        // A simplified caster lies within its LOD error of the surface the camera draws, as often
        // in front as behind, and shadows it in blotches; pushed away from the light by that error
        // it can only sit behind. The orthographic clip-depth gradient is the light axis.
        let meshletDepthAxis = vec3f(uniform.matrix_viewProjection[0][2], uniform.matrix_viewProjection[1][2], uniform.matrix_viewProjection[2][2]);
        let meshletAwayFromLight = normalize(meshletDepthAxis);
        let meshletLodError = meshletShadowOffset(meshletFetched);
        dMeshletModelMatrix[3] = dMeshletModelMatrix[3] + vec4f(meshletAwayFromLight * meshletLodError, 0.0);
        #endif
        #endif
        dMeshletMatRow = meshletPrimitive.material;
        dMeshletPickId = meshletPrimitive.pickIdBase + meshletInstance;

        ${uvs.map(n => /* wgsl */ `
        // channel ${n}, present when the page carries it
        dMeshletUv${n} = vec2f(0.0);
        if (meshletUvFloats >= ${2 * (n + 1)}u) {
            dMeshletUv${n} = meshletPageUv(meshletLayout, meshletVert, meshletFetched.pageSlot, ${n}u);
        }`).join('')}
        ${tan ? /* wgsl */ `
        // A resource without tangents can share a world with one that has them. Zero leaves
        // those surfaces on their geometric normal; normal maps require baked tangent data.
        dMeshletTangentW = vec3f(0.0);
        dMeshletBtSign = 1.0;
        if (meshletHasTangents) {
            let meshletTangent = meshletDecodeTangent(pagePool[meshletLayout.tangentBase + meshletVert]);
            dMeshletTangentW = normalize((dMeshletModelMatrix * vec4f(meshletTangent.xyz, 0.0)).xyz);
            let meshletMirrored = dot(cross(dMeshletModelMatrix[0].xyz, dMeshletModelMatrix[1].xyz), dMeshletModelMatrix[2].xyz) < 0.0;
            dMeshletBtSign = meshletTangent.w * select(1.0, -1.0, meshletMirrored);
        }` : ''}
        ${col ? /* wgsl */ `
        // COLOR_0 multiplies the base colour (getAlbedo), as on the regular glTF path; a
        // resource without colours reads white
        dMeshletColor = vec4f(1.0);
        if (meshletHasColors) {
            dMeshletColor = meshletPageColor(meshletLayout, meshletVert);
        }` : ''}
    `;

    const litEngineMainEndVS = /* wgsl */ `
        ${lightmapped ? 'output.vMeshletInstance = meshletInstance;' : ''}
        output.vMeshletMatRow = dMeshletMatRow;
        #ifdef MESHLET_VIRTUAL_SHADOW
            ${packed ? /* wgsl */ `
            // Round up before clearing the low bits so quantisation never reduces the bias.
            let errorBits = bitcast<u32>(meshletShadowOffset(meshletFetched));
            output.vMeshletMatRow = dMeshletMatRow | ((errorBits + ${rowMask}u) & ~${rowMask}u);
            ` : 'output.vMeshletShadowError = meshletShadowOffset(meshletFetched);'}
        #endif
        output.vMeshletPickId = dMeshletPickId;
        #ifdef PCOUTLINE_PASS
        output.vMeshletHovered = dMeshletHovered;
        #endif
        ${uvs.map(n => `output.vMeshletUv${n} = dMeshletUv${n};`).join('\n        ')}
        ${tan ? 'output.vMeshletTangentW = dMeshletTangentW; output.vMeshletBtSign = dMeshletBtSign;' : ''}
        ${col ? 'output.vMeshletColor = dMeshletColor;' : ''}
    `;

    // ------------------------------------------------------------------ fragment stage

    // Per-family sampling: family order is fixed (srgb, srgba, normal, linear); absent
    // families bind placeholders and are unreachable thanks to the minLod sentinel.
    // The virtual mip chain per texture is [fine levels | tail levels]: lod is computed in
    // source-mip space, clamped to the resident range, then dispatched to the fine pool when
    // the texture holds a tile and the level lies above the tail. A texture smaller than its
    // family's fine layers holds a tile of one, whose mip m lies at level m of the layer; the
    // tail levels apply the texture's sizeBias (its level offset inside the tail array).
    const famNames = ['Srgb', 'Srgba', 'Normal', 'Linear'];
    // texture-state debug writes compile in only for the debug view (MESHLET_TEX_DEBUG)
    const texDebug = expr => `
                #ifdef MESHLET_TEX_DEBUG
                dMeshletTexDebug = ${expr};
                #endif
                `;
    // the WGSL processor's resource regex matches one declaration per line
    const texDecls = textures ? famNames.map(n => [
        `var meshletTail${n}: texture_2d_array<f32>;`,
        `var meshletTail${n}Sampler: sampler;`,
        `var meshletFine${n}: texture_2d_array<f32>;`,
        `var meshletFine${n}Sampler: sampler;`
    ].join('\n        ')).join('\n        ') : '';
    const texFunctions = textures ? famNames.map((n, f) => {
        const slotLevels = (familyLevels[f]?.slotLevels ?? 0).toFixed(1);
        const layerSize = (familySizes[f] ?? 4).toFixed(1);
        const tailMaxLod = ((familyLevels[f]?.tailLevels ?? 1) - 1).toFixed(1);
        return /* wgsl */ `
            fn meshletSample${n}(uv: vec2f, wanted: f32, minLod: f32, sizeBias: f32, tailStart: f32, slotLayer: u32, tailLayer: i32, tile: vec2f) -> vec4f {
                let lod = clamp(wanted, minLod, 30.0);
                let comb = lod + sizeBias;
                #ifdef MESHLET_TEX_DEBUG
                // debug view: magenta tint where the surface wants a finer mip than is resident
                let starved = select(0.0, 0.6, wanted < minLod - 0.5);
                #endif
                let tailFloor = max(tailStart + sizeBias - ${slotLevels}, 0.0);
                if (slotLayer != 0xFFFFu && lod < tailStart) {
                    let fineTop = tailStart - 1.0;
                    let fineLod = clamp(lod, minLod, fineTop);
                    ${texDebug('mix(mix(vec3f(0.2, 1.0, 0.2), vec3f(0.0, 0.3, 0.0), fineLod / max(fineTop + 1.0, 1.0)), vec3f(1.0, 0.0, 1.0), starved)')}
                    var fineUv = uv;
                    if (sizeBias > 0.0) {
                        // wrap into the tile, and keep the filter footprint half a texel inside
                        // it at the coarser of the two levels sampled, so no neighbour bleeds in
                        let tiles = exp2(sizeBias);
                        let inset = 0.5 * exp2(ceil(fineLod)) / ${layerSize};
                        fineUv = clamp((tile + fract(uv)) / tiles, tile / tiles + inset, (tile + 1.0) / tiles - inset);
                    }
                    let fineColor = textureSampleLevel(meshletFine${n}, meshletFine${n}Sampler, fineUv, i32(slotLayer), fineLod);
                    let tailWeight = clamp(lod - (tailStart - 1.0), 0.0, 1.0);
                    if (tailWeight > 0.0) {
                        let tailColor = textureSampleLevel(meshletTail${n}, meshletTail${n}Sampler, uv, tailLayer, tailFloor);
                        return mix(fineColor, tailColor, tailWeight);
                    }
                    return fineColor;
                }
                let tailLod = clamp(comb - ${slotLevels}, tailFloor, ${tailMaxLod});
                ${texDebug(`mix(mix(vec3f(0.2, 0.4, 1.0), vec3f(0.0, 0.0, 0.25), tailLod / max(${tailMaxLod}, 1.0)), vec3f(1.0, 0.0, 1.0), starved)`)}
                return textureSampleLevel(meshletTail${n}, meshletTail${n}Sampler, uv, tailLayer, tailLod);
            }`;
    }).join('') : '';

    const texDispatch = textures ? famNames.map((name, family) => /* wgsl */ `
            if (family == ${family}u) {
                let srcSize = ${(familySizes[family] ?? 4).toFixed(1)} / exp2(sizeBias);
                #ifdef MESHLET_ANISOTROPY
                // Sample in source UVs. Each tap must independently wrap and clamp
                // within its own packed tile and blend across the fine/tail split.
                let footprint = meshletFootprint(ddx, ddy, srcSize, minLod);
                let start = uv - 0.5 * f32(footprint.count - 1u) * footprint.stepUv;
                var color = vec4f(0.0);
                for (var i = 0u; i < footprint.count; i++) {
                    let tap = start + f32(i) * footprint.stepUv;
                    color += meshletSample${name}(tap, footprint.lod, minLod, sizeBias, tailStart, slotLayer, tailLayer, tile);
                }
                return color / f32(footprint.count);
                #else
                return meshletSample${name}(uv, meshletTexLod(ddx, ddy, srcSize), minLod, sizeBias, tailStart, slotLayer, tailLayer, tile);
                #endif
            }`).join('') : '';

    const litEngineDeclarationPS = /* wgsl */ `
        ${meshletStructsWGSL}
        ${lightmapped ? `varying @interpolate(flat) vMeshletInstance: u32;
        var<storage, read> meshletLightmaps: array<vec4f>;` : ''}
        ${errorVarying}
        varying @interpolate(flat) vMeshletMatRow: u32;
        varying @interpolate(flat) vMeshletPickId: u32;
        ${surfaceStruct ? `var<storage, read> materialTable : array<MeshletSurface>;
        fn meshletSurfaceRow() -> u32 { return ${row}; }` : meshletMaterialTableWGSL}

        #ifdef MESHLET_VIRTUAL_SHADOW
        fn meshletReceiverError() -> f32 {
            return ${packed ? `bitcast<f32>(vMeshletMatRow & ~${rowMask}u)` : 'vMeshletShadowError'};
        }
        #endif

        // KHR_materials_unlit, per material record. The row is a flat varying, so the branches
        // on this are uniform across each triangle.
        fn meshletUnlit() -> bool {
            return ${surfaceStruct ? 'false' : `(materialTable[${row}].flags & ${MATERIAL_FLAG_UNLIT}u) != 0u`};
        }

        // One indirect draw covers every instance in the world, so the picker's per-mesh-instance
        // id uniform is meaningless here - the id has to travel with the geometry. PICK_CUSTOM_ID
        // (set on the bucket materials) suppresses that uniform so this takes over.
        #ifdef PICK_PASS
        fn getPickOutput() -> vec4f {
            return encodePickOutput(vMeshletPickId);
        }
        #endif

        #ifdef PCOUTLINE_PASS
        varying @interpolate(flat) vMeshletHovered: u32;
        uniform pcOutlineColorHover: vec3f;
        #endif

        ${uvs.map(n => `varying vMeshletUv${n}: vec2f; var<private> dMeshletUv${n}Dx: vec2f; var<private> dMeshletUv${n}Dy: vec2f;`).join('\n        ')}
        ${tan ? 'varying vMeshletTangentW: vec3f; varying @interpolate(flat) vMeshletBtSign: f32;' : ''}
        ${col ? 'varying vMeshletColor: vec4f;' : ''}

        ${textures ? /* wgsl */ `
        var<storage, read> meshletSlotDesc: array<vec4u>;
        ${texDecls}

        // texture-state debug view (MESHLET_COLOR_MODE.TEXTURES): every slot sample records
        // what it sampled, getAlbedo keeps the base-colour slot's record, outputPS shows it
        #ifdef MESHLET_TEX_DEBUG
        var<private> dMeshletTexDebug: vec3f;
        var<private> dMeshletTexDebugBase: vec3f;
        #endif

        ${texFunctions}

        #ifdef MESHLET_ANISOTROPY
        struct MeshletFootprint {
            stepUv: vec2f,
            lod: f32,
            count: u32,
        }

        fn meshletFootprint(ddx: vec2f, ddy: vec2f, size: f32, minLod: f32) -> MeshletFootprint {
            // Principal axes of the UV footprint in source texels. Using the
            // longer derivative alone loses detail on diagonally slanted surfaces.
            let u = vec2f(ddx.x, ddy.x) * size;
            let v = vec2f(ddx.y, ddy.y) * size;
            let diff = dot(u, u) - dot(v, v);
            let crossTerm = 2.0 * dot(u, v);
            let delta = length(vec2f(diff, crossTerm));
            let major2 = 0.5 * (dot(u, u) + dot(v, v) + delta);
            let major = sqrt(major2);
            // Limit the footprint to 8:1. A coarser resident mip can cover more
            // of the long axis per tap, so reduce the tap count under pressure.
            let width = sqrt(max(major2 / 64.0, major2 - delta));
            let residentWidth = max(width, exp2(minLod));
            if (major <= residentWidth * 1.125) {
                return MeshletFootprint(vec2f(0.0), log2(max(major, 1e-6)), 1u);
            }
            // Pick the better-conditioned eigenvector. The isotropic case
            // (both candidates zero) took the single-sample path above.
            let axis = normalize(select(vec2f(crossTerm, delta - diff), vec2f(delta + diff, crossTerm), diff >= 0.0));
            let count = min(8u, u32(ceil(major / residentWidth)));
            let spacing = (major - residentWidth) / f32(count - 1u);
            return MeshletFootprint(axis * (spacing / size), log2(width), count);
        }
        #else
        fn meshletTexLod(ddx: vec2f, ddy: vec2f, size: f32) -> f32 {
            let dx = ddx * size;
            let dy = ddy * size;
            return 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-12));
        }

        #endif

        // samples a texture whose residency entry the caller already has
        fn meshletSampleResident(resident: MeshletTexResidency, uv: vec2f, ddx: vec2f, ddy: vec2f, fallback: vec4f) -> vec4f {
            // nothing resident yet
            if (meshletTexMinLod(resident) == ${MESHLET_TEX_NO_MINLOD}u) {
                ${texDebug('vec3f(1.0, 0.1, 0.1)')}
                return fallback;
            }
            let minLod = f32(meshletTexMinLod(resident));
            let family = meshletTexFamily(resident);
            let sizeBias = f32(meshletTexSizeBias(resident));
            let tailStart = f32(meshletTexTailStart(resident));
            let slotLayer = meshletTexSlotLayer(resident);
            let tailLayer = i32(meshletTexTailLayer(resident));
            let tile = meshletTexTile(resident);

            ${texDispatch}
            ${texDebug('vec3f(0.6, 0.6, 0.0)')}
            return fallback;
        }

        // Sampling uses the same UV channel and texture transform for every material slot,
        // particularly on materials that tile or mirror their normal map.
        fn meshletSlotUv(slot: u32, slotWord: u32) -> mat3x2f {

            var uv = ${uv0 ? 'vMeshletUv0' : 'vec2f(0.0)'};
            var ddx = ${uv0 ? 'dMeshletUv0Dx' : 'vec2f(0.0)'};
            var ddy = ${uv0 ? 'dMeshletUv0Dy' : 'vec2f(0.0)'};
            ${uvs.length > 1 ? /* wgsl */ `
            // slot word bits 24-25: the UV channel this slot samples (0-3)
            let slotUvChannel = (slotWord >> 24u) & 3u;` : ''}${uvs.slice(1, 4).map(n => /* wgsl */ `
            if (slotUvChannel == ${n}u) {
                uv = vMeshletUv${n}; ddx = dMeshletUv${n}Dx; ddy = dMeshletUv${n}Dy;
            }`).join('')}

            // KHR_texture_transform (packed f16 pairs: x = offset, y = scale; both 0 = identity)
            let transform = materialTable[${row}].slotTransforms[slot];
            if ((transform.x | transform.y) != 0u) {
                let transformScale = unpack2x16float(transform.y);
                uv = uv * transformScale + unpack2x16float(transform.x);
                ddx = ddx * transformScale;
                ddy = ddy * transformScale;
            }
            return mat3x2f(uv, ddx, ddy);
        }

        fn meshletSampleSlot(slot: u32, fallback: vec4f) -> vec4f {
            let desc = meshletSlotDesc[${row} * ${MATERIAL_TEXTURE_SLOTS}u + slot];
            if ((desc.x & 0xFFFFu) == ${MATERIAL_SLOT_ABSENT}u) {
                ${texDebug('vec3f(0.15)')}
                return fallback;
            }
            let uv = meshletSlotUv(slot, desc.x);
            return meshletSampleResident(MeshletTexResidency(desc.y, desc.z, desc.w), uv[0], uv[1], uv[2], fallback);
        }

        // The frontend reads base colour twice (albedo, opacity) and ORM twice (metalness,
        // gloss); sample each slot once per fragment and reuse it.
        var<private> dMeshletBaseTex: vec4f;
        var<private> dMeshletBaseTexReady: bool;
        var<private> dMeshletOrmTex: vec4f;
        var<private> dMeshletOrmTexReady: bool;
        fn meshletBaseTex() -> vec4f {
            if (!dMeshletBaseTexReady) {
                dMeshletBaseTex = meshletSampleSlot(${MATERIAL_SLOT.BASE_COLOR}u, vec4f(1.0));
                #ifdef MESHLET_TEX_DEBUG
                dMeshletTexDebugBase = dMeshletTexDebug;
                #endif
                dMeshletBaseTexReady = true;
            }
            return dMeshletBaseTex;
        }
        fn meshletOrmTex() -> vec4f {
            if (!dMeshletOrmTexReady) {
                dMeshletOrmTex = meshletSampleSlot(${MATERIAL_SLOT.ORM}u, vec4f(1.0));
                dMeshletOrmTexReady = true;
            }
            return dMeshletOrmTex;
        }` : ''}
        ${lightmapped ? /* wgsl */ `
        ${meshletTexResidencyWGSL}
        fn meshletSampleTexture(texIndex: u32, uv: vec2f, ddx: vec2f, ddy: vec2f, fallback: vec4f) -> vec4f {
            if (texIndex == ${MATERIAL_SLOT_ABSENT}u) {
                ${texDebug('vec3f(0.15)')}
                return fallback;
            }
            return meshletSampleResident(texResidency[texIndex], uv, ddx, ddy, fallback);
        }

        fn meshletHasLightmap() -> bool {
            return meshletLightmaps[vMeshletInstance * 4u + 3u].z != 0.0;
        }

        fn meshletLightmapIrradiance() -> vec3f {
            let recordBase = vMeshletInstance * 4u;
            let transform = meshletLightmaps[recordBase];
            let decodeScale = meshletLightmaps[recordBase + 1u];
            let decodeAdd = meshletLightmaps[recordBase + 2u];
            let textureInfo = meshletLightmaps[recordBase + 3u];
            if (meshletTexMinLod(texResidency[u32(textureInfo.x)]) == ${MESHLET_TEX_NO_MINLOD}u) {
                return vec3f(0.0);
            }
            var uv = vMeshletUv0;
            var ddx = dMeshletUv0Dx;
            var ddy = dMeshletUv0Dy;
            ${uvs.slice(1).map(channel => `if (textureInfo.y == ${channel}.0) {
                uv = vMeshletUv${channel}; ddx = dMeshletUv${channel}Dx; ddy = dMeshletUv${channel}Dy;
            }`).join('\n')}
            let atlasScale = transform.xy * vec2f(1.0, 0.5);
            let atlasUv = (uv * transform.xy + transform.zw) * vec2f(1.0, 0.5);
            let atlasDx = ddx * atlasScale;
            let atlasDy = ddy * atlasScale;
            let upper = meshletSampleTexture(u32(textureInfo.x), atlasUv, atlasDx, atlasDy, vec4f(0.0));
            let lower = meshletSampleTexture(u32(textureInfo.x), atlasUv + vec2f(0.0, 0.5), atlasDx, atlasDy, vec4f(0.0));
            let logLuminance = (upper.a + lower.a / 255.0 - 0.5 / 255.0) * decodeScale.a + decodeAdd.a;
            let chromaticity = upper.rgb * upper.rgb * decodeScale.rgb + decodeAdd.rgb;
            return max(exp2(logLuminance) - ${LIGHTMAP_LOG_BLACK_POINT}, 0.0) * ${LIGHTMAP_NON_DIRECTIONAL_SCALE} * chromaticity;
        }` : ''}
    `;

    const litEngineMainStartPS = uv0 ? /* wgsl */ `
        ${uvs.map(n => `dMeshletUv${n}Dx = dpdx(vMeshletUv${n}); dMeshletUv${n}Dy = dpdy(vMeshletUv${n});`).join('\n        ')}
    ` : null;

    const sample = (slot, fallback) => {
        if (!textures) return fallback;
        // the slots read more than once per fragment go through the per-fragment cache
        if (slot === MATERIAL_SLOT.BASE_COLOR) return 'meshletBaseTex()';
        if (slot === MATERIAL_SLOT.ORM) return 'meshletOrmTex()';
        return `meshletSampleSlot(${slot}u, ${fallback})`;
    };
    // this fragment's material record
    const material = `materialTable[${row}]`;

    // base colour: factor x texture x vertex colour. A lit record shades it as albedo; an unlit
    // one emits it instead (emissivePS) and zeroes the albedo so the frontend contributes nothing
    // else - the forward backend selects the unlit output after lighting (see below)
    const diffusePS = /* wgsl */ `
        fn meshletSurfaceRgb() -> vec3f {
            var rgb = ${material}.baseColor.rgb * ${sample(MATERIAL_SLOT.BASE_COLOR, 'vec4f(1.0)')}.rgb;
            ${col ? 'rgb = rgb * clamp(vMeshletColor.rgb, vec3f(0.0), vec3f(1.0));' : ''}
            return rgb;
        }

        fn getAlbedo() {
            dAlbedo = select(meshletSurfaceRgb(), vec3f(0.0), meshletUnlit());
        }
    `;

    const opacityPS = /* wgsl */ `
        fn getOpacity() {
            dAlpha = ${material}.baseColor.a * ${sample(MATERIAL_SLOT.BASE_COLOR, 'vec4f(1.0)')}.a;
        }
    `;

    // ORM: r occlusion (unused), g roughness, b metalness
    const metalnessPS = /* wgsl */ `
        fn getMetalness() {
            dMetalness = ${material}.metallic * ${sample(MATERIAL_SLOT.ORM, 'vec4f(1.0)')}.b;
        }
    `;

    // the engine works in gloss; the record stores roughness. The epsilon keeps gloss off an
    // exact zero, which the specular maths does not like.
    const glossPS = /* wgsl */ `
        fn getGlossiness() {
            dGlossiness = 1.0 - ${material}.roughness * ${sample(MATERIAL_SLOT.ORM, 'vec4f(1.0)')}.g + 0.0000001;
        }
    `;

    // an unlit record carries its colour here; the branch also spares it the emissive sample
    const emissivePS = /* wgsl */ `
        fn getEmission() {
            if (meshletUnlit()) {
                dEmission = meshletSurfaceRgb();
            } else {
                dEmission = ${material}.emissive * ${material}.emissiveStrength * ${sample(MATERIAL_SLOT.EMISSIVE, 'vec4f(1.0)')}.rgb;
            }
        }
    `;

    // per-record cutoff: one indirect draw spans materials with different cutoffs, so the
    // engine's per-material alpha_ref uniform cannot work here
    const alphaTestPS = /* wgsl */ `
        fn alphaTest(a: f32) {
            if (a < ${material}.alphaCutoff) {
                discard;
            }
        }
    `;

    // Normal maps use the tangent frame baked into the meshlet pages. Assets without streamed
    // tangents retain their geometric normals; the baker emits tangents by default.
    // dVertexNormalW already faces the viewer on back faces: two-sided materials run
    // handleTwoSidedLighting before the frontend, and one-sided ones cull back faces.
    const normalMapPS = /* wgsl */ `
        fn getNormal() {
            var n = dVertexNormalW;
            ${tan && uv0 ? /* wgsl */ `
            let normalSlotWord = ${material}.slotWords[${MATERIAL_SLOT.NORMAL}u];
            let tangentProjected = vMeshletTangentW - n * dot(vMeshletTangentW, n);
            if ((normalSlotWord & 0xFFFFu) != ${MATERIAL_SLOT_ABSENT}u && dot(tangentProjected, tangentProjected) > 1e-6) {
                let normalSample = ${sample(MATERIAL_SLOT.NORMAL, 'vec4f(0.5, 0.5, 1.0, 1.0)')}.xyz * 2.0 - 1.0;
                let T = normalize(tangentProjected);
                let B = cross(n, T) * vMeshletBtSign;
                // max(z, 0.05) softens a degenerate (flat or inverted) normal-map texel
                n = normalize(T * normalSample.x + B * normalSample.y + n * max(normalSample.z, 0.05));
            }` : ''}
            dNormalW = n;
        }
    `;

    // The stock chunk emits one uniform colour for the whole draw. Selection and hover are
    // per-instance states here, so pick between the two colours from the flag the vertex stage
    // forwarded.
    const outlineOutputPS = /* wgsl */ `
        #ifdef PCOUTLINE_PASS
        let meshletOutlineRgb = select(uniform.pcOutlineColor, uniform.pcOutlineColorHover, vMeshletHovered != 0u);
        output.color = vec4f(gammaCorrectOutput(meshletOutlineRgb), output.color.a);
        #endif
    `;

    // texture-state debug view: the base-colour sample's state replaces the shaded colour
    const outputPS = textures ? /* wgsl */ `
        #ifdef MESHLET_TEX_DEBUG
        output.color = vec4f(gammaCorrectOutput(dMeshletTexDebugBase), output.color.a);
        #endif
    ` : null;

    // ------------------------------------------------------------------ visibility buffer resolve

    // The vertex stage is a full-screen triangle: the fragment stage fetches the geometry. Every
    // varying is still written, as the fragment stage declares them all.
    const resolveTransformCoreVS = /* wgsl */ `
        var<private> vertex_position: vec4f;
        var<private> vertex_normal: vec3f;
        var<private> dMeshletModelMatrix: mat4x4f;

        fn getModelMatrix() -> mat4x4f {
            return dMeshletModelMatrix;
        }

        fn getLocalPosition(vertexPosition: vec3f) -> vec3f {
            return vertexPosition;
        }
    `;

    const resolveTransformVS = /* wgsl */ `
        fn getPosition() -> vec4f {
            dModelMatrix = getModelMatrix();
            dPositionW = vec3f(0.0);
            let id = pcVertexIndex;
            return vec4f(f32((id << 1u) & 2u) * 2.0 - 1.0, f32(id & 2u) * 2.0 - 1.0, 0.5, 1.0);
        }

        fn getWorldPosition() -> vec3f {
            return dPositionW;
        }
    `;

    const resolveMainStartVS = /* wgsl */ `
        vertex_position = vec4f(0.0, 0.0, 0.0, 1.0);
        vertex_normal = vec3f(0.0, 0.0, 1.0);
        dMeshletModelMatrix = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
        dMeshletMatRow = 0u;
        dMeshletPickId = 0u;
        #ifdef PCOUTLINE_PASS
        dMeshletHovered = 0u;
        #endif
        ${uvs.map(n => `dMeshletUv${n} = vec2f(0.0);`).join('\n        ')}
        ${tan ? 'dMeshletTangentW = vec3f(0.0); dMeshletBtSign = 1.0;' : ''}
        ${col ? 'dMeshletColor = vec4f(1.0);' : ''}
    `;

    const resolveMainEndVS = /* wgsl */ `
        output.vMeshletMatRow = dMeshletMatRow;
        #ifdef MESHLET_VIRTUAL_SHADOW
            ${packed ? '' : 'output.vMeshletShadowError = 0.0;'}
        #endif
        output.vMeshletPickId = dMeshletPickId;
        #ifdef PCOUTLINE_PASS
        output.vMeshletHovered = dMeshletHovered;
        #endif
        ${uvs.map(n => `output.vMeshletUv${n} = dMeshletUv${n};`).join('\n        ')}
        ${tan ? 'output.vMeshletTangentW = dMeshletTangentW; output.vMeshletBtSign = dMeshletBtSign;' : ''}
        ${col ? 'output.vMeshletColor = dMeshletColor;' : ''}
    `;

    // The page-pool bindings live in the fragment stage here (the processor merges both stages'
    // declarations into one layout, so the count is that of the forward chunks plus the
    // visibility buffer and the view's counters).
    const resolveDeclarationPS = /* wgsl */ `
        uniform matrix_viewProjection: mat4x4f;
        uniform pageSizeWords: u32;
        // visibility buffer width, height, this world's first payload record and record count
        // (float-encoded, exact below 2^24)
        uniform meshletVisInfo: vec4f;
        // x + y / w is the depth of 1/w; w is the front-face sign (-1 on a flipped target)
        uniform meshletVisDepth: vec4f;
        // xy: visibility buffer pixels per target pixel; z: the phase whose records this draw
        // shades (1 or 2), 0 for all of them
        uniform meshletVisTarget: vec4f;
        ${meshletRecordPoolWGSL}
        ${meshletObjectDataWGSL}
        ${meshletRecordsWGSL('read')}
        var<storage, read> pagePool : array<u32>;
        var<storage, read> meshletVisBuffer : array<vec2u>;
        var<storage, read> meshletVisCounters : array<u32>;

        ${meshletDecodeOct16WGSL}
        ${tan ? meshletDecodeTangentWGSL : ''}
        ${meshletPageLayoutWGSL}
        ${meshletNormalMatrixWGSL}

        fn meshletPageByte(byteIndex : u32) -> u32 {
            return (pagePool[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
        }

        // the world-space plane of the pixel's triangle, in place of the derivatives of
        // vPositionW, which straddle triangles in a full-screen pass
        var<private> dMeshletPlane: vec3f;
        fn meshletResolvePlane() -> vec3f {
            return dMeshletPlane;
        }
    `;

    // Decodes the pixel, then rebuilds every varying the forward chunks read. Pixels this draw
    // does not own (empty, another world's records, or the other phase's) are discarded, not
    // returned from, so the backend's derivative and implicit-LOD sampling stays in uniform
    // control flow. The discarded lanes run on as helpers with clamped reads.
    const resolveMainStartPS = /* wgsl */ `
        let meshletInfo = vec4u(uniform.meshletVisInfo);
        let meshletP = pcPosition.xy * uniform.meshletVisTarget.xy;
        let meshletPixel = vec2u(meshletP);
        var meshletVis = vec2u(0u);
        if (meshletPixel.x < meshletInfo.x && meshletPixel.y < meshletInfo.y) {
            meshletVis = meshletVisBuffer[meshletPixel.y * meshletInfo.x + meshletPixel.x];
        }
        let meshletId = meshletVis.x >> ${MESHLET_SW_TRI_BITS}u;
        let meshletRecord = meshletId - meshletInfo.z;
        var meshletOwned = meshletVis.y != 0u && meshletId >= meshletInfo.z && meshletRecord < meshletInfo.w;
        // phase 2 appends its records after phase 1's (MESHLET_COUNTER.PHASE1_RECORDS)
        if (uniform.meshletVisTarget.z > 1.5) {
            meshletOwned = meshletOwned && meshletRecord >= meshletVisCounters[${MESHLET_COUNTER.PHASE1_RECORDS}u];
        }
        if (!meshletOwned) {
            discard;
        }
        let meshletInvW = bitcast<f32>(meshletVis.y);

        // the triangle's corners as the rasterizer took them (mirrored instances rotated)
        let meshletInstance = records[meshletRecord].instance;
        let meshletRef = records[meshletRecord].mref;
        let meshletPrimitive = meshletPrimitiveData(meshletInstance);
        let meshletObjectFlags = objectData[meshletInstance].flags;
        let meshletHasTangents = (meshletObjectFlags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u;
        let meshletHasColors = (meshletObjectFlags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u;
        let meshletLayout = meshletPageLayout(meshletRefSlot(meshletRef) * uniform.pageSizeWords, meshletHasTangents,
                                              meshletPrimitive.uvFloatsPerVertex, meshletHasColors);
        let meshletModel = meshletInstanceMatrix(meshletInstance);
        let meshletMirrored = dot(cross(meshletModel[0].xyz, meshletModel[1].xyz), meshletModel[2].xyz) < 0.0;
        let meshletCorner = meshletLayout.triangleByteBase + meshletTriangleOffset(meshletRef) + (meshletVis.x & ${(1 << MESHLET_SW_TRI_BITS) - 1}u) * 3u;
        var meshletCorners = vec3u(meshletPageByte(meshletCorner), meshletPageByte(meshletCorner + select(1u, 2u, meshletMirrored)),
                                   meshletPageByte(meshletCorner + select(2u, 1u, meshletMirrored)));

        // the corners' page vertices, world positions, 1/w and screen positions (pixels, y down)
        var meshletVerts = vec3u(0u);
        var meshletPosW: array<vec3f, 3>;
        var meshletW = vec3f(0.0);
        var meshletScreen: array<vec2f, 3>;
        let meshletSize = vec2f(meshletInfo.xy);
        for (var i = 0u; i < 3u; i++) {
            var vertex = meshletVerticesOffset(meshletRef) + meshletCorners[i];
            if (!meshletLayout.compact) {
                vertex = pagePool[meshletLayout.meshletVertexBase + vertex];
            }
            meshletVerts[i] = vertex;
            let world = meshletModel * vec4f(meshletPagePosition(meshletLayout, vertex, meshletPrimitive.gridOrigin, meshletPrimitive.gridStep), 1.0);
            meshletPosW[i] = world.xyz;
            let clip = uniform.matrix_viewProjection * world;
            meshletW[i] = 1.0 / clip.w;
            meshletScreen[i] = vec2f(clip.x * meshletW[i] * 0.5 + 0.5, 0.5 - clip.y * meshletW[i] * 0.5) * meshletSize;
        }

        // Screen-linear barycentrics of the pixel centre and their steps per pixel, then the
        // perspective-correct ones at the pixel and at its right and lower neighbours: the
        // differences are what dpdx / dpdy of an interpolated attribute return (the
        // visibility-buffer formulation of Bevy's compute_partial_derivatives).
        let meshletD1 = meshletScreen[1] - meshletScreen[0];
        let meshletD2 = meshletScreen[2] - meshletScreen[0];
        let meshletArea = meshletD1.x * meshletD2.y - meshletD1.y * meshletD2.x;
        let meshletInvArea = 1.0 / meshletArea;
        let meshletRel = meshletP - meshletScreen[0];
        let meshletL1 = (meshletRel.x * meshletD2.y - meshletRel.y * meshletD2.x) * meshletInvArea;
        let meshletL2 = (meshletD1.x * meshletRel.y - meshletD1.y * meshletRel.x) * meshletInvArea;
        let meshletQ = vec3f(1.0 - meshletL1 - meshletL2, meshletL1, meshletL2) * meshletW;
        let meshletQx = meshletQ + vec3f(meshletD1.y - meshletD2.y, meshletD2.y, -meshletD1.y) * meshletInvArea * meshletW;
        let meshletQy = meshletQ + vec3f(meshletD2.x - meshletD1.x, -meshletD2.x, meshletD1.x) * meshletInvArea * meshletW;
        var meshletB = meshletQ / dot(meshletQ, vec3f(1.0));
        var meshletBdx = meshletQx / dot(meshletQx, vec3f(1.0)) - meshletB;
        var meshletBdy = meshletQy / dot(meshletQy, vec3f(1.0)) - meshletB;

        vPositionW = meshletPosW[0] * meshletB.x + meshletPosW[1] * meshletB.y + meshletPosW[2] * meshletB.z;
        dMeshletPlane = cross(meshletPosW[1] - meshletPosW[0], meshletPosW[2] - meshletPosW[0]);
        // the depth the rasterizer resolved, and the 1/w the hardware hands the fragment
        pcPosition = vec4f(pcPosition.xy, fma(uniform.meshletVisDepth.y, meshletInvW, uniform.meshletVisDepth.x), meshletInvW);
        // y down: the front face (counter-clockwise in NDC) has a negative area, as in the rasterizer
        pcFrontFacing = (meshletArea < 0.0) == (uniform.meshletVisDepth.w > 0.0);

        #ifdef VARYING_VNORMALW
        {
            let normalMatrix = meshletNormalMatrix(meshletModel);
            var normal = vec3f(0.0);
            for (var i = 0u; i < 3u; i++) {
                normal += normalize(normalMatrix * meshletDecodeOct16(pagePool[meshletLayout.normalBase + meshletVerts[i]])) * meshletB[i];
            }
            vNormalW = normal;
        }
        #endif

        #ifdef VARYING_VLINEARDEPTH
        vLinearDepth = 1.0 / dot(meshletQ, vec3f(1.0));
        #endif

        vMeshletMatRow = meshletPrimitive.material;
        #ifdef MESHLET_VIRTUAL_SHADOW
        {
            let meshletError = meshletClusterError(meshletRef) * objectData[meshletInstance].maxScale;
            ${packed ? /* wgsl */ `
            vMeshletMatRow = vMeshletMatRow | ((bitcast<u32>(meshletError) + ${rowMask}u) & ~${rowMask}u);` : 'vMeshletShadowError = meshletError;'}
        }
        #endif
        vMeshletPickId = meshletPrimitive.pickIdBase + meshletInstance;

        ${uvs.map(n => /* wgsl */ `
        {
            // channel ${n}, present when the page carries it
            var cornerUv0 = vec2f(0.0);
            var cornerUv1 = vec2f(0.0);
            var cornerUv2 = vec2f(0.0);
            if (meshletPrimitive.uvFloatsPerVertex >= ${2 * (n + 1)}u) {
                let pageSlot = meshletRefPageIndex(meshletRef);
                cornerUv0 = meshletPageUv(meshletLayout, meshletVerts.x, pageSlot, ${n}u);
                cornerUv1 = meshletPageUv(meshletLayout, meshletVerts.y, pageSlot, ${n}u);
                cornerUv2 = meshletPageUv(meshletLayout, meshletVerts.z, pageSlot, ${n}u);
            }
            vMeshletUv${n} = cornerUv0 * meshletB.x + cornerUv1 * meshletB.y + cornerUv2 * meshletB.z;
            dMeshletUv${n}Dx = cornerUv0 * meshletBdx.x + cornerUv1 * meshletBdx.y + cornerUv2 * meshletBdx.z;
            dMeshletUv${n}Dy = cornerUv0 * meshletBdy.x + cornerUv1 * meshletBdy.y + cornerUv2 * meshletBdy.z;
        }`).join('')}
        ${tan ? /* wgsl */ `
        // as the vertex stage: zero without baked tangents, the sign flat from the first corner
        vMeshletTangentW = vec3f(0.0);
        vMeshletBtSign = 1.0;
        if (meshletHasTangents) {
            var tangentW = vec3f(0.0);
            for (var i = 0u; i < 3u; i++) {
                let tangent = meshletDecodeTangent(pagePool[meshletLayout.tangentBase + meshletVerts[i]]);
                tangentW += normalize((meshletModel * vec4f(tangent.xyz, 0.0)).xyz) * meshletB[i];
                if (i == 0u) {
                    vMeshletBtSign = tangent.w * select(1.0, -1.0, meshletMirrored);
                }
            }
            vMeshletTangentW = tangentW;
        }` : ''}
        ${col ? /* wgsl */ `
        vMeshletColor = vec4f(1.0);
        if (meshletHasColors) {
            vMeshletColor = meshletPageColor(meshletLayout, meshletVerts.x) * meshletB.x +
                            meshletPageColor(meshletLayout, meshletVerts.y) * meshletB.y +
                            meshletPageColor(meshletLayout, meshletVerts.z) * meshletB.z;
        }` : ''}
    `;

    // Without a stencil buffer to gate it, the resolve exports the exact depth the export pass
    // wrote and tests it EQUAL, so only the software pixels nothing nearer covered shade. The
    // picker's resolve composites with the hardware draws by depth the same way.
    const resolveMainEndPS = /* wgsl */ `
        #ifdef MESHLET_VIS_FRAG_DEPTH
        output.fragDepth = fma(uniform.meshletVisDepth.y, meshletInvW, uniform.meshletVisDepth.x);
        #endif
    `;

    const chunks = {
        outlineOutputPS,
        transformCoreVS,
        normalCoreVS,
        litEngineDeclarationVS,
        litEngineCodeVS,
        litEngineMainStartVS,
        litEngineMainEndVS,
        litEngineDeclarationPS,
        ...(!surfaceStruct && { diffusePS, opacityPS, metalnessPS, glossPS, emissivePS, alphaTestPS }),
        normalMapPS
    };
    if (litEngineMainStartPS) {
        chunks.litEngineMainStartPS = litEngineMainStartPS;
    }
    if (visResolve) {
        chunks.transformCoreVS = resolveTransformCoreVS;
        chunks.transformVS = resolveTransformVS;
        chunks.litEngineCodeVS = '';
        chunks.litEngineMainStartVS = resolveMainStartVS;
        chunks.litEngineMainEndVS = resolveMainEndVS;
        chunks.litEngineDeclarationPS = litEngineDeclarationPS + resolveDeclarationPS;
        chunks.litEngineMainStartPS = resolveMainStartPS;
        chunks.litEngineMainEndPS = resolveMainEndPS;
    }
    if (outputPS) {
        chunks.outputPS = outputPS;
    }
    // Lit and unlit records share an indirect draw. A material-dependent early return makes
    // later reflection derivatives and implicit texture samples non-uniform, which WGSL
    // rejects. Let the backend reconverge and select the unlit colour before the common output
    // processing; alpha, scene depth and application output chunks still run for both kinds.
    const outputAnchor = /#include\s+"endPS"/;
    Debug.assert(outputAnchor.test(forwardBackend), 'meshlet lit chunks: the forward backend has no endPS hook, unlit records will be shaded');
    let backend = forwardBackend.replace(outputAnchor, `$&

    if (meshletUnlit()) {
        var meshletUnlitRgb = addFog(litArgs_emission);
        meshletUnlitRgb = toneMap(meshletUnlitRgb);
        meshletUnlitRgb = gammaCorrectOutput(meshletUnlitRgb);
        output.color = vec4f(meshletUnlitRgb, output.color.a);
    }`);
    if (lightmapped) {
        Debug.assert(backend.includes('#ifdef LIT_LIGHTMAP') && backend.includes('#ifdef AREA_LIGHTS'),
            'meshlet lit chunks: the forward backend lost its LIT_LIGHTMAP / AREA_LIGHTS hooks, baked lightmaps will not apply');
        backend = backend.replace('#ifdef LIT_LIGHTMAP', `
    if (meshletHasLightmap()) {
        dDiffuseLight = meshletLightmapIrradiance();
    }
    let meshletDiffuseBeforeProbes = dDiffuseLight;
    #ifdef LIT_LIGHTMAP`).replace('#ifdef AREA_LIGHTS', `
        #ifdef LIT_REFLECTIONS
            if (meshletHasLightmap()) {
                dDiffuseLight = meshletDiffuseBeforeProbes;
            }
        #endif
        #ifdef AREA_LIGHTS`);
    }
    if (surfaceStruct) {
        // The processor merges storage declarations across stages.
        chunks.litEngineDeclarationVS = surfaceStruct + chunks.litEngineDeclarationVS;
        chunks.litEngineDeclarationPS = surfaceStruct + chunks.litEngineDeclarationPS;
    }
    chunks.litForwardBackendPS = backend;
    return chunks;
}

export { buildMeshletLitChunks };
