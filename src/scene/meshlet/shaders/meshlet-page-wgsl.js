import {
    MATERIAL_TEXTURE_SLOTS, MESHLET_GPU, MESHLET_GPU_COUNT_BITS, MESHLET_GPU_FLAGS_SHIFT, MESHLET_GPU_U32S, MESHLET_REF_SLOT_SHIFT,
    OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS, PAGE_FLAG_COMPACT, PAGE_FLAG_RECORDS, PAGE_FLAG_WIDE_POSITIONS, PAGE_HEADER,
    PAGE_HEADER_BYTES,
    PAGE_UV_BOX_WORDS
} from '../constants.js';

/**
 * WGSL shared by every shader that reads meshlet data: the typed views of the world's
 * buffers, and the page layout + vertex decode. Declared once here so the cull, the debug
 * material and the engine-lit chunk set cannot drift apart.
 *
 * The buffers are flat u32 arrays on the CPU side (laid out per the OBJECT_DATA /
 * MATERIAL_RECORD enums in constants.js) and typed structs on the GPU side; meshlet records
 * (MESHLET_GPU) are read as words through accessors, being addressed by slot and page index. The struct
 * field tables below are the single source of both the WGSL text and the layout test that
 * checks the struct offsets against the enums (std alignment: scalars 4, vec2 8, vec3/vec4/mat
 * 16, arrays at their element alignment) - fields that do not sit on a 16-byte boundary are
 * declared as `array<f32, 3>` rather than `vec3f` so nothing pads.
 *
 * @ignore
 */

/** @typedef {Array<[string, string, string?]>} StructFields - [name, wgsl type, comment] */

/** @type {StructFields} */
export const MESHLET_OBJECT_STRUCT = [
    ['matrixRows', 'array<vec4f, 3>', 'rows 0-2 of the affine world matrix'],
    ['primitive', 'u32', 'objectData row of the instance\'s primitive'],
    ['flags', 'u32', 'OBJECT_FLAG_*'],
    ['maxScale', 'f32', 'largest axis scale of the world matrix - scales radii and errors'],
    ['firstPairBit', 'u32', 'base of this instance\'s (instance, meshlet) bit range']
];

/**
 * A primitive row of objectData, as {@link meshletObjectDataWGSL}'s `meshletPrimitiveData`
 * returns it. The row is stored in the instance struct's words (both are OBJECT_DATA_U32S
 * long), so this table documents and tests the reinterpretation rather than a buffer view.
 *
 * @type {StructFields}
 */
export const MESHLET_PRIMITIVE_STRUCT = [
    ['sphere', 'vec4f', 'local bounding sphere: center, radius'],
    ['gridOrigin', 'vec3f', 'position grid of the primitive\'s resource'],
    ['gridStep', 'f32'],
    ['firstMeshlet', 'u32', 'world-global id of the primitive\'s first meshlet'],
    ['meshletCount', 'u32'],
    ['material', 'u32', 'material record row'],
    ['uvFloatsPerVertex', 'u32', 'page attribute layout of the primitive\'s resource'],
    ['pickIdBase', 'u32', 'the world\'s first pick id'],
    ['reserved', 'array<u32, 3>']
];

/** @type {StructFields} */
export const MESHLET_MATERIAL_STRUCT = [
    ['baseColor', 'vec4f'],
    ['emissive', 'vec3f'],
    ['emissiveStrength', 'f32'],
    ['metallic', 'f32'],
    ['roughness', 'f32'],
    ['alphaCutoff', 'f32'],
    ['flags', 'u32', 'MATERIAL_FLAG_* | slot-present bits 8+s'],
    ['slotWords', `array<u32, ${MATERIAL_TEXTURE_SLOTS}>`, 'texIndex:16 | arrayId:8 | texCoord:2 per slot; 0xFFFF = absent'],
    ['slotTransforms', `array<vec2u, ${MATERIAL_TEXTURE_SLOTS}>`, 'KHR_texture_transform per slot: packF16x2(offset), packF16x2(scale)'],
    ['reserved', 'array<u32, 8>']
];

/** @type {StructFields} */
export const MESHLET_RECORD_STRUCT = [
    ['instance', 'u32'],
    ['mref', 'u32', 'meshlet ref: page-pool slot << MESHLET_REF_SLOT_SHIFT | index in the page'],
    ['baseIndexOffset', 'u32', 'first draw index of the meshlet\'s triangles'],
    ['bucket', 'u32', 'MESHLET_BUCKET_*']
];

/** @type {StructFields} */
export const MESHLET_TEX_RESIDENCY_STRUCT = [
    ['slotFamilyBias', 'u32', 'fineSlotLayer:16 (0xFFFF = tail only) | family:2 | tailStart:6 | sizeBias:8'],
    ['minLodTailLayer', 'u32', 'minLod:16 (source mips, 0x7FFF = nothing resident) | tailLayer:16'],
    ['tile', 'u32', 'tileX:16 | tileY:16 - the tile in the fine layer, in units of the texture size']
];

/**
 * Renders a struct declaration from a field table.
 *
 * @param {string} name - Struct name.
 * @param {StructFields} fields - The field table.
 * @returns {string} WGSL.
 */
const structWGSL = (name, fields) => `
    struct ${name} {
${fields.map(([field, type, comment]) => `        ${field} : ${type},${comment ? `  // ${comment}` : ''}`).join('\n')}
    };`;

/**
 * Every struct a typed buffer view names, plus the accessors that only need a struct value.
 * The engine's WGSL processor inserts each stage's storage declarations - the vertex and the
 * fragment stage's, merged - at that stage's first uniform or resource line, so a shader must
 * declare these structs before its first uniform: for the lit chunks that is the
 * litEngineDeclaration{VS,PS} slots, for a ShaderMaterial the top of both stages, for a
 * compute shader the top of the source.
 */
export const meshletStructsWGSL = /* wgsl */ `
    ${structWGSL('MeshletObjectData', MESHLET_OBJECT_STRUCT)}
    ${structWGSL('MeshletPrimitiveData', MESHLET_PRIMITIVE_STRUCT)}
    ${structWGSL('MeshletMaterial', MESHLET_MATERIAL_STRUCT)}
    ${structWGSL('MeshletRecord', MESHLET_RECORD_STRUCT)}
    ${structWGSL('MeshletTexResidency', MESHLET_TEX_RESIDENCY_STRUCT)}

    fn meshletTexSlotLayer(r : MeshletTexResidency) -> u32 { return r.slotFamilyBias & 0xFFFFu; }
    fn meshletTexFamily(r : MeshletTexResidency) -> u32 { return (r.slotFamilyBias >> 16u) & 0x3u; }
    // the texture's own fine/tail boundary in source-mip space (its tail top can sit below the
    // family's tail size)
    fn meshletTexTailStart(r : MeshletTexResidency) -> u32 { return (r.slotFamilyBias >> 18u) & 0x3Fu; }
    fn meshletTexSizeBias(r : MeshletTexResidency) -> u32 { return (r.slotFamilyBias >> 24u) & 0xFFu; }
    fn meshletTexMinLod(r : MeshletTexResidency) -> u32 { return r.minLodTailLayer & 0xFFFFu; }
    fn meshletTexTailLayer(r : MeshletTexResidency) -> u32 { return r.minLodTailLayer >> 16u; }
    fn meshletTexTile(r : MeshletTexResidency) -> vec2f { return vec2f(f32(r.tile & 0xFFFFu), f32(r.tile >> 16u)); }
`;

/**
 * `objectData : array<MeshletObjectData>` (read), with the accessors for what an instance row
 * does not hold itself: `meshletInstanceMatrix(instance)` expands the affine rows to a full
 * matrix, and `meshletPrimitiveData(instance)` reads the instance's primitive row (see
 * OBJECT_DATA_U32S). Requires meshletStructsWGSL.
 */
export const meshletObjectDataWGSL = /* wgsl */ `
    var<storage, read> objectData : array<MeshletObjectData>;

    fn meshletInstanceMatrix(instance : u32) -> mat4x4f {
        let rows = objectData[instance].matrixRows;
        return transpose(mat4x4f(rows[0], rows[1], rows[2], vec4f(0.0, 0.0, 0.0, 1.0)));
    }

    // the primitive row reinterpreted from the instance struct's words, per PRIMITIVE_DATA
    fn meshletPrimitiveData(instance : u32) -> MeshletPrimitiveData {
        let row = objectData[objectData[instance].primitive];
        let words = bitcast<vec4u>(row.matrixRows[2]);
        var primitive : MeshletPrimitiveData;
        primitive.sphere = row.matrixRows[0];
        primitive.gridOrigin = row.matrixRows[1].xyz;
        primitive.gridStep = row.matrixRows[1].w;
        primitive.firstMeshlet = words.x;
        primitive.meshletCount = words.y;
        primitive.material = words.z;
        primitive.uvFloatsPerVertex = words.w;
        primitive.pickIdBase = row.primitive;
        return primitive;
    }
`;

/**
 * `meshletRecordPool : array<u32>` (read) and the `recordSlotWords` and `recordBaseWords`
 * uniforms: the meshlet records of each page-pool slot's page, a block of `recordSlotWords` per
 * slot whose records start `recordBaseWords` in, with accessors taking a meshlet ref (see
 * MESHLET_REF_SLOT_SHIFT). The buffer is the page pool itself when every page carries its records
 * (PAGE_FLAG_RECORDS), else a record pool written as pages install; either way a ref is only read
 * for a meshlet whose page the cut found resident this frame.
 */
export const meshletRecordPoolWGSL = /* wgsl */ `
    uniform recordSlotWords : u32;
    uniform recordBaseWords : u32;
    var<storage, read> meshletRecordPool : array<u32>;

    fn meshletRefSlot(mref : u32) -> u32 {
        return mref >> ${MESHLET_REF_SLOT_SHIFT}u;
    }

    fn meshletRefPageIndex(mref : u32) -> u32 {
        return mref & ${(1 << MESHLET_REF_SLOT_SHIFT) - 1}u;
    }

    fn meshletRecordWord(mref : u32, field : u32) -> u32 {
        return meshletRecordPool[meshletRefSlot(mref) * uniform.recordSlotWords + uniform.recordBaseWords +
                                 meshletRefPageIndex(mref) * ${MESHLET_GPU_U32S}u + field];
    }

    fn meshletRecordF32(mref : u32, field : u32) -> f32 {
        return bitcast<f32>(meshletRecordWord(mref, field));
    }

    fn meshletSphere(mref : u32) -> vec4f {
        return vec4f(meshletRecordF32(mref, ${MESHLET_GPU.SPHERE}u), meshletRecordF32(mref, ${MESHLET_GPU.SPHERE + 1}u),
                     meshletRecordF32(mref, ${MESHLET_GPU.SPHERE + 2}u), meshletRecordF32(mref, ${MESHLET_GPU.SPHERE + 3}u));
    }

    fn meshletConeAxis(mref : u32) -> vec3f {
        return vec3f(meshletRecordF32(mref, ${MESHLET_GPU.CONE_AXIS}u), meshletRecordF32(mref, ${MESHLET_GPU.CONE_AXIS + 1}u),
                     meshletRecordF32(mref, ${MESHLET_GPU.CONE_AXIS + 2}u));
    }

    fn meshletConeCutoff(mref : u32) -> f32 {
        return meshletRecordF32(mref, ${MESHLET_GPU.CONE_CUTOFF}u);
    }

    fn meshletConeApex(mref : u32) -> vec3f {
        return meshletSphere(mref).xyz - meshletConeAxis(mref) * meshletRecordF32(mref, ${MESHLET_GPU.CONE_APEX_T}u);
    }

    fn meshletTriangleCount(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.COUNTS}u) & ${(1 << MESHLET_GPU_COUNT_BITS) - 1}u;
    }

    fn meshletVertexCount(mref : u32) -> u32 {
        return (meshletRecordWord(mref, ${MESHLET_GPU.COUNTS}u) >> ${MESHLET_GPU_COUNT_BITS}u) & ${(1 << MESHLET_GPU_COUNT_BITS) - 1}u;
    }

    fn meshletFlags(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.COUNTS}u) >> ${MESHLET_GPU_FLAGS_SHIFT}u;
    }

    fn meshletVerticesOffset(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.OFFSETS}u) & 0xFFFFu;
    }

    fn meshletTriangleOffset(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.OFFSETS}u) >> 16u;
    }

    fn meshletUvExtent(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.UV_EXTENT}u);
    }

    fn meshletClusterError(mref : u32) -> f32 {
        return meshletRecordF32(mref, ${MESHLET_GPU.CLUSTER_ERROR}u);
    }

    // primitive-local meshlet index: the meshlet's pair bit within its instance's range
    fn meshletLocalIndex(mref : u32) -> u32 {
        return meshletRecordWord(mref, ${MESHLET_GPU.MESHLET}u);
    }
`;

/** `materialTable : array<MeshletMaterial>` (read). Requires meshletStructsWGSL. */
export const meshletMaterialTableWGSL = /* wgsl */ `
    var<storage, read> materialTable : array<MeshletMaterial>;
`;

/**
 * `records : array<MeshletRecord>` - one per drawn meshlet, written by the cull. The access
 * mode is a parameter because the cull writes them and the materials only read them.
 *
 * @param {string} access - 'read' or 'read_write'.
 * @returns {string} WGSL.
 */
export const meshletRecordsWGSL = access => /* wgsl */ `
    var<storage, ${access}> records : array<MeshletRecord>;
`;

/** `texResidency : array<MeshletTexResidency>` (read). Requires meshletStructsWGSL. */
export const meshletTexResidencyWGSL = /* wgsl */ `
    var<storage, read> texResidency : array<MeshletTexResidency>;
`;

/**
 * `meshletDecodeDrawIndex(index)`: splits a drawn index into (record, local vertex). The
 * index-write pass encodes `record << 8 | localVertex`, so a meshlet holds at most 256 vertices.
 */
export const meshletDecodeDrawIndexWGSL = /* wgsl */ `
    fn meshletDecodeDrawIndex(index : u32) -> vec2u {
        return vec2u(index >> 8u, index & 0xFFu);
    }
`;

/**
 * `meshletDecodeOct16(word)`: octahedral normal, snorm16 x | snorm16 y << 16. Also declares
 * `meshletOctDecode(x, y)`, the octahedral unfold the tangent decode shares.
 */
export const meshletDecodeOct16WGSL = /* wgsl */ `
    fn meshletOctDecode(x : f32, y : f32) -> vec3f {
        var n = vec3f(x, y, 1.0 - abs(x) - abs(y));
        if (n.z < 0.0) {
            let px = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);
            let py = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);
            n = vec3f(px, py, n.z);
        }
        return normalize(n);
    }

    fn meshletDecodeOct16(word : u32) -> vec3f {
        return meshletOctDecode(f32(i32(word << 16u) >> 16u) / 32767.0, f32(i32(word & 0xFFFF0000u) >> 16u) / 32767.0);
    }
`;

/**
 * `meshletDecodeTangent(word)`: oct16_sign tangent - snorm15 x | snorm15 y << 15 | bitangent
 * sign << 30. Returns xyz = tangent, w = bitangent sign. Requires meshletDecodeOct16WGSL.
 */
export const meshletDecodeTangentWGSL = /* wgsl */ `
    fn meshletDecodeTangent(word : u32) -> vec4f {
        let tangent = meshletOctDecode(f32((i32(word << 17u)) >> 17u) / 16383.0, f32((i32(word << 2u)) >> 17u) / 16383.0);
        return vec4f(tangent, select(1.0, -1.0, (word & 0x40000000u) != 0u));
    }
`;

/**
 * `meshletNormalMatrix(modelMatrix)`: the cofactor of the upper 3x3 - the inverse transpose up to
 * scale, so normals stay perpendicular under non-uniform scale - negated when the determinant is,
 * so mirrored instances keep their normals facing out.
 */
export const meshletNormalMatrixWGSL = /* wgsl */ `
    fn meshletNormalMatrix(modelMatrix : mat4x4f) -> mat3x3f {
        let m0 = modelMatrix[0].xyz;
        let m1 = modelMatrix[1].xyz;
        let m2 = modelMatrix[2].xyz;
        let c0 = cross(m1, m2);
        let s = select(1.0, -1.0, dot(m0, c0) < 0.0);
        return mat3x3f(c0 * s, cross(m2, m0) * s, cross(m0, m1) * s);
    }
`;

/**
 * The SoA layout of one resident page and the vertex decode over it. Requires
 * `pagePool : array<u32>`. A page is: header (PAGE_HEADER_BYTES) | positions | oct16 normals |
 * oct16_sign tangents when the resource has them | UVs | rgba8 vertex colours when the resource
 * has them | a per-meshlet table | the u8 triangle corner stream. Two encodings, chosen per page:
 *
 * - v2: positions u16x4 anchor-relative (i32x3 when PAGE_FLAG_WIDE_POSITIONS), UVs f32x2 per
 *   channel, and the table is the meshlet-vertex remap (u32 page vertex per meshlet corner slot).
 * - v3 (PAGE_FLAG_COMPACT): each meshlet's vertices are its own, in order, so a meshlet's vertex
 *   i is page vertex verticesOffset + i; positions u16x3 packed (i32x3 when wide); UVs unorm16x2
 *   per channel, and the table holds each meshlet's UV box per channel (f32 origin, f32 extent).
 * - v4 (PAGE_FLAG_RECORDS too): a v3 page with its meshlets' records (MESHLET_GPU) between the
 *   header and the positions.
 *
 * The attribute layout is per resource, so its parameters come from the instance's primitive
 * row in objectData.
 */
export const meshletPageLayoutWGSL = /* wgsl */ `
    struct MeshletPageLayout {
        positionBase : u32,
        normalBase : u32,
        tangentBase : u32,        // equals uvBase when the page carries no tangents
        uvBase : u32,
        colorBase : u32,          // equals the table base when the page carries no colours
        meshletVertexBase : u32,  // v2: the per-meshlet vertex remap table
        uvBoxBase : u32,          // compact: the per-meshlet UV box table
        triangleByteBase : u32,   // byte index of the u8 corner stream in pagePool
        uvWordsPerVertex : u32,
        anchor : vec3i,           // grid anchor the u16 positions are relative to
        widePositions : bool,
        compact : bool
    };

    fn meshletPageLayout(pageBase : u32, hasTangents : bool, uvFloatsPerVertex : u32, hasColors : bool) -> MeshletPageLayout {
        var pageLayout : MeshletPageLayout;
        let vertexCount = pagePool[pageBase + ${PAGE_HEADER.VERTEX_COUNT}u];
        let flags = pagePool[pageBase + ${PAGE_HEADER.FLAGS}u];
        pageLayout.widePositions = (flags & ${PAGE_FLAG_WIDE_POSITIONS}u) != 0u;
        pageLayout.compact = (flags & ${PAGE_FLAG_COMPACT}u) != 0u;
        pageLayout.anchor = vec3i(i32(pagePool[pageBase + ${PAGE_HEADER.ANCHOR_X}u]), i32(pagePool[pageBase + ${PAGE_HEADER.ANCHOR_Y}u]), i32(pagePool[pageBase + ${PAGE_HEADER.ANCHOR_Z}u]));
        let meshletCount = pagePool[pageBase + ${PAGE_HEADER.MESHLET_COUNT}u];
        let recordWords = select(0u, meshletCount * ${MESHLET_GPU_U32S}u, (flags & ${PAGE_FLAG_RECORDS}u) != 0u);
        pageLayout.positionBase = pageBase + ${PAGE_HEADER_BYTES / 4}u + recordWords;
        // narrow positions: u16x4 (two words), or u16x3 packed and padded to a word on compact pages
        let narrowWords = select(vertexCount * 2u, (vertexCount * 3u + 1u) / 2u, pageLayout.compact);
        pageLayout.normalBase = pageLayout.positionBase + select(narrowWords, vertexCount * 3u, pageLayout.widePositions);
        pageLayout.tangentBase = pageLayout.normalBase + vertexCount;
        pageLayout.uvBase = pageLayout.tangentBase + select(0u, vertexCount, hasTangents);
        // one unorm16x2 word per channel on compact pages, two f32 otherwise
        pageLayout.uvWordsPerVertex = select(uvFloatsPerVertex, uvFloatsPerVertex / 2u, pageLayout.compact);
        pageLayout.colorBase = pageLayout.uvBase + vertexCount * pageLayout.uvWordsPerVertex;
        let tableBase = pageLayout.colorBase + select(0u, vertexCount, hasColors);
        pageLayout.meshletVertexBase = tableBase;
        pageLayout.uvBoxBase = tableBase;
        let tableWords = select(pagePool[pageBase + ${PAGE_HEADER.MV_COUNT}u], meshletCount * (uvFloatsPerVertex / 2u) * ${PAGE_UV_BOX_WORDS}u, pageLayout.compact);
        pageLayout.triangleByteBase = (tableBase + tableWords) * 4u;
        return pageLayout;
    }

    // one u16 of a packed u16 stream starting at word base
    fn meshletPageU16(base : u32, index : u32) -> i32 {
        return i32((pagePool[base + (index >> 1u)] >> ((index & 1u) * 16u)) & 0xFFFFu);
    }

    // dequantised local-space position of one page vertex on the instance's grid
    fn meshletPagePosition(pageLayout : MeshletPageLayout, vertex : u32, gridOrigin : vec3f, gridStep : f32) -> vec3f {
        var coord : vec3i;
        if (pageLayout.widePositions) {
            let b = pageLayout.positionBase + vertex * 3u;
            coord = vec3i(i32(pagePool[b]), i32(pagePool[b + 1u]), i32(pagePool[b + 2u]));
        } else if (pageLayout.compact) {
            let h = vertex * 3u;
            coord = pageLayout.anchor + vec3i(meshletPageU16(pageLayout.positionBase, h), meshletPageU16(pageLayout.positionBase, h + 1u), meshletPageU16(pageLayout.positionBase, h + 2u));
        } else {
            let b = pageLayout.positionBase + vertex * 2u;
            let word0 = pagePool[b];
            let word1 = pagePool[b + 1u];
            coord = pageLayout.anchor + vec3i(i32(word0 & 0xFFFFu), i32(word0 >> 16u), i32(word1 & 0xFFFFu));
        }
        return vec3f(coord) * gridStep + gridOrigin;
    }

    // UV channel of one page vertex; pageSlot is the meshlet's UV box on a compact page
    fn meshletPageUv(pageLayout : MeshletPageLayout, vertex : u32, pageSlot : u32, channel : u32) -> vec2f {
        if (pageLayout.compact) {
            let word = pagePool[pageLayout.uvBase + vertex * pageLayout.uvWordsPerVertex + channel];
            let boxWord = pageLayout.uvBoxBase + (pageSlot * pageLayout.uvWordsPerVertex + channel) * ${PAGE_UV_BOX_WORDS}u;
            let origin = vec2f(bitcast<f32>(pagePool[boxWord]), bitcast<f32>(pagePool[boxWord + 1u]));
            let extent = vec2f(bitcast<f32>(pagePool[boxWord + 2u]), bitcast<f32>(pagePool[boxWord + 3u]));
            return origin + vec2f(f32(word & 0xFFFFu), f32(word >> 16u)) / 65535.0 * extent;
        }
        let b = pageLayout.uvBase + vertex * pageLayout.uvWordsPerVertex + channel * 2u;
        return vec2f(bitcast<f32>(pagePool[b]), bitcast<f32>(pagePool[b + 1u]));
    }

    // COLOR_0 of one page vertex (rgba8 unorm, r in the low byte); only meaningful when the
    // instance's resource carries colours
    fn meshletPageColor(pageLayout : MeshletPageLayout, vertex : u32) -> vec4f {
        return unpack4x8unorm(pagePool[pageLayout.colorBase + vertex]);
    }
`;

/**
 * `meshletFetchVertex(drawIndex, pageSizeWords)`: the vertex pull every meshlet vertex stage
 * starts with - decodes a drawn index, finds its record's instance and meshlet, lays out the
 * meshlet's resident page for the instance's resource and reads the page vertex the corner
 * refers to. Requires meshletStructsWGSL, meshletDecodeDrawIndexWGSL, meshletPageLayoutWGSL,
 * meshletRecordPoolWGSL and the `records`, `objectData` and `pagePool` buffers.
 */
export const meshletFetchVertexWGSL = /* wgsl */ `
    struct MeshletVertex {
        instance : u32,
        mref : u32,                // meshlet ref (see meshletRecordPoolWGSL)
        meshlet : u32,            // world-global meshlet id
        primitive : MeshletPrimitiveData,
        hasTangents : bool,
        hasColors : bool,
        pageLayout : MeshletPageLayout,
        vertex : u32,             // page vertex index
        pageSlot : u32            // the meshlet's UV box on a compact page
    };

    // Shadow casters can use a different DAG cut from the receiver. Move each
    // simplified cluster away from the light by its world-space error bound.
    fn meshletShadowOffset(v: MeshletVertex) -> f32 {
        return meshletClusterError(v.mref) * objectData[v.instance].maxScale;
    }

    fn meshletFetchVertex(drawIndex : u32, pageSizeWords : u32) -> MeshletVertex {
        let decoded = meshletDecodeDrawIndex(drawIndex);
        var v : MeshletVertex;
        v.instance = records[decoded.x].instance;
        v.mref = records[decoded.x].mref;
        // per-primitive page attribute layout and position grid (resources may differ)
        v.primitive = meshletPrimitiveData(v.instance);
        v.meshlet = v.primitive.firstMeshlet + meshletLocalIndex(v.mref);
        let flags = objectData[v.instance].flags;
        v.hasTangents = (flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u;
        v.hasColors = (flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u;
        let pageBase = meshletRefSlot(v.mref) * pageSizeWords;
        v.pageLayout = meshletPageLayout(pageBase, v.hasTangents, v.primitive.uvFloatsPerVertex, v.hasColors);
        let meshletVertex = meshletVerticesOffset(v.mref) + decoded.y;
        if (v.pageLayout.compact) {
            v.vertex = meshletVertex;
        } else {
            v.vertex = pagePool[v.pageLayout.meshletVertexBase + meshletVertex];
        }
        v.pageSlot = meshletRefPageIndex(v.mref);
        return v;
    }
`;
