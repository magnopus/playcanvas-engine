import { CULLFACE_NONE, FUNC_LESS, FUNC_LESSEQUAL } from '../../platform/graphics/constants.js';
import { BlendState } from '../../platform/graphics/blend-state.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import { ShaderMaterial } from '../materials/shader-material.js';
import {
    MESHLET_BUCKET_OPAQUE, MESHLET_SW_TRI_BITS, OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS
} from './constants.js';
import {
    meshletDecodeDrawIndexWGSL, meshletDecodeOct16WGSL, meshletFetchVertexWGSL, meshletNormalMatrixWGSL,
    meshletObjectDataWGSL, meshletPageLayoutWGSL, meshletRecordPoolWGSL, meshletRecordsWGSL, meshletStructsWGSL
} from './shaders/meshlet-page-wgsl.js';

/**
 * The meshlet debug material (MESHLET_COLOR_MODE.MESHLET): each meshlet in a hashed colour,
 * with the same page-pool vertex pull as the lit path (shared snippets in
 * shaders/meshlet-page-wgsl.js) and a flat lambert fragment. Normal shading uses the
 * engine-lit StandardMaterial (meshlet-lit-material.js); the world swaps between the two via
 * setColorMode.
 *
 * @ignore
 */

// debug colour per meshlet (integer hash)
const meshletDebugColorWGSL = /* wgsl */ `
    fn meshletColor(id : u32) -> vec3f {
        var h = id * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        let hue = f32(h & 65535u) / 65536.0;
        let rgb = clamp(abs(fract(vec3f(hue) + vec3f(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
        return mix(vec3f(0.02), vec3f(0.8), rgb);
    }
`;

// the debug view's flat two-sided lambert
const meshletDebugLightWGSL = /* wgsl */ `
    fn meshletDebugLight(color : vec3f, normal : vec3f) -> vec3f {
        let light = normalize(vec3f(0.5, 1.0, 0.4));
        let n = normalize(normal);
        let ndl = max(dot(n, light), 0.0) * 0.55 + abs(dot(n, light)) * 0.2 + 0.3;
        return color * ndl;
    }
`;

const vertexWGSL = /* wgsl */ `
    ${meshletStructsWGSL}

    uniform matrix_viewProjection : mat4x4f;
    uniform pageSizeWords : u32;

    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}
    var<storage, read> pagePool : array<u32>;

    varying vColor : vec3f;
    varying vNormal : vec3f;
    varying vLinearDepth : f32;

    ${meshletDecodeDrawIndexWGSL}
    ${meshletDecodeOct16WGSL}
    ${meshletPageLayoutWGSL}
    ${meshletFetchVertexWGSL}
    ${meshletNormalMatrixWGSL}
    ${meshletDebugColorWGSL}

    @vertex
    fn vertexMain(input : VertexInput) -> VertexOutput {
        var output : VertexOutput;

        let fetched = meshletFetchVertex(input.vertexIndex, uniform.pageSizeWords);
        let primitive = fetched.primitive;
        let localPos = meshletPagePosition(fetched.pageLayout, fetched.vertex, primitive.gridOrigin, primitive.gridStep);

        let worldMatrix = meshletInstanceMatrix(fetched.instance);
        output.position = uniform.matrix_viewProjection * worldMatrix * vec4f(localPos, 1.0);
        let normal = meshletDecodeOct16(pagePool[fetched.pageLayout.normalBase + fetched.vertex]);
        output.vNormal = normalize(meshletNormalMatrix(worldMatrix) * normal);

        output.vColor = meshletColor(fetched.meshlet);
        output.vLinearDepth = output.position.w;

        return output;
    }
`;

// the processor gives the fragment stage the vertex stage's storage declarations too, so the
// struct block is needed here as well
const fragmentWGSL = /* wgsl */ `
    ${meshletStructsWGSL}
    #include "sceneTexturesPS"

    varying vColor : vec3f;
    varying vNormal : vec3f;
    varying vLinearDepth : f32;

    ${meshletDebugLightWGSL}

    @fragment
    fn fragmentMain(input : FragmentInput) -> FragmentOutput {
        var output : FragmentOutput;
        output.color = vec4f(meshletDebugLight(input.vColor, input.vNormal), 1.0);
        // the scene depth too, so the HZB a CameraFrame builds from it sees the debug view's
        // meshlets as it does the lit ones
        writeSceneTextureDepth(&output, input.vLinearDepth, 1.0);
        return output;
    }
`;

// the software-rasterized pixels of a hybrid raster frame, resolved from the camera's
// visibility buffer (see meshlet-sw-raster-wgsl.js) by a full-screen triangle per world
const resolveVertexWGSL = /* wgsl */ `
    ${meshletStructsWGSL}

    @vertex
    fn vertexMain(input : VertexInput) -> VertexOutput {
        var output : VertexOutput;
        let id = input.vertexIndex;
        output.position = vec4f(f32((id << 1u) & 2u) * 2.0 - 1.0, f32(id & 2u) * 2.0 - 1.0, 0.0, 1.0);
        return output;
    }
`;

const resolveFragmentWGSL = /* wgsl */ `
    ${meshletStructsWGSL}
    #include "sceneTexturesPS"

    uniform matrix_viewProjection : mat4x4f;
    uniform pageSizeWords : u32;
    // visibility buffer width and height, this world's first payload record and record count
    // (float-encoded, exact below 2^24)
    uniform meshletVisInfo : vec4f;
    // the scene depth of 1/w: x + y / w; z = 1 tints the pixels (MESHLET_COLOR_MODE.SWRASTER)
    uniform meshletVisDepth : vec4f;

    ${meshletRecordPoolWGSL}
    ${meshletObjectDataWGSL}
    ${meshletRecordsWGSL('read')}
    var<storage, read> pagePool : array<u32>;
    var<storage, read> meshletVisBuffer : array<vec2u>;

    ${meshletDecodeOct16WGSL}
    ${meshletPageLayoutWGSL}
    ${meshletNormalMatrixWGSL}
    ${meshletDebugColorWGSL}
    ${meshletDebugLightWGSL}

    fn pageByte(byteIndex : u32) -> u32 {
        return (pagePool[byteIndex >> 2u] >> ((byteIndex & 3u) * 8u)) & 0xFFu;
    }

    @fragment
    fn fragmentMain(input : FragmentInput) -> FragmentOutput {
        var output : FragmentOutput;
        let info = vec4u(uniform.meshletVisInfo);
        let pixel = vec2u(input.position.xy);
        if (pixel.x >= info.x || pixel.y >= info.y) {
            discard;
        }
        let vis = meshletVisBuffer[pixel.y * info.x + pixel.x];
        let id = vis.x >> ${MESHLET_SW_TRI_BITS}u;
        // empty, or another world's record
        if (vis.y == 0u || id < info.z || id - info.z >= info.w) {
            discard;
        }
        // the depth the rasterizer resolved, exported exactly as the hardware would have written
        // it (and as the lit resolve's EQUAL test re-exports it)
        let pixelInvW = bitcast<f32>(vis.y);
        output.fragDepth = fma(uniform.meshletVisDepth.y, pixelInvW, uniform.meshletVisDepth.x);
        #ifdef MESHLET_VIS_EXPORT_ONLY
        output.color = vec4f(0.0);
        #else
        let record = id - info.z;
        let triangle = vis.x & ${(1 << MESHLET_SW_TRI_BITS) - 1}u;

        // the triangle's corners as the rasterizer took them (mirrored instances rotated)
        let instance = records[record].instance;
        let mref = records[record].mref;
        let primitive = meshletPrimitiveData(instance);
        let flags = objectData[instance].flags;
        let pageLayout = meshletPageLayout(meshletRefSlot(mref) * uniform.pageSizeWords,
            (flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u, primitive.uvFloatsPerVertex, (flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u);
        let worldMatrix = meshletInstanceMatrix(instance);
        let mirrored = dot(cross(worldMatrix[0].xyz, worldMatrix[1].xyz), worldMatrix[2].xyz) < 0.0;
        let corner = pageLayout.triangleByteBase + meshletTriangleOffset(mref) + triangle * 3u;
        let corners = vec3u(pageByte(corner), pageByte(corner + select(1u, 2u, mirrored)), pageByte(corner + select(2u, 1u, mirrored)));

        // perspective-correct barycentrics of the pixel centre, from the screen positions
        let size = vec2f(f32(info.x), f32(info.y));
        let normalMatrix = meshletNormalMatrix(worldMatrix);
        var screen : array<vec2f, 3>;
        var invW : array<f32, 3>;
        var normals : array<vec3f, 3>;
        for (var i = 0u; i < 3u; i++) {
            var vertex = meshletVerticesOffset(mref) + corners[i];
            if (!pageLayout.compact) {
                vertex = pagePool[pageLayout.meshletVertexBase + vertex];
            }
            let local = meshletPagePosition(pageLayout, vertex, primitive.gridOrigin, primitive.gridStep);
            let clip = uniform.matrix_viewProjection * worldMatrix * vec4f(local, 1.0);
            invW[i] = 1.0 / clip.w;
            screen[i] = vec2f(clip.x * invW[i] * 0.5 + 0.5, 0.5 - clip.y * invW[i] * 0.5) * size;
            normals[i] = normalMatrix * meshletDecodeOct16(pagePool[pageLayout.normalBase + vertex]);
        }
        let p = input.position.xy;
        let area = (screen[1].x - screen[0].x) * (screen[2].y - screen[0].y) - (screen[1].y - screen[0].y) * (screen[2].x - screen[0].x);
        let l1 = ((p.x - screen[0].x) * (screen[2].y - screen[0].y) - (p.y - screen[0].y) * (screen[2].x - screen[0].x)) / area;
        let l2 = ((screen[1].x - screen[0].x) * (p.y - screen[0].y) - (screen[1].y - screen[0].y) * (p.x - screen[0].x)) / area;
        let w = vec3f((1.0 - l1 - l2) * invW[0], l1 * invW[1], l2 * invW[2]);
        let b = w / max(w.x + w.y + w.z, 1e-20);
        let normal = normals[0] * b.x + normals[1] * b.y + normals[2] * b.z;

        var color = meshletDebugLight(meshletColor(primitive.firstMeshlet + meshletLocalIndex(mref)), normal);
        if (uniform.meshletVisDepth.z > 0.5) {
            color = mix(color, vec3f(1.0, 0.0, 1.0), 0.6);
        }
        output.color = vec4f(color, 1.0);
        writeSceneTextureDepth(&output, 1.0 / pixelInvW, 1.0);
        #endif
        return output;
    }
`;

/**
 * Creates a meshlet debug material.
 *
 * @param {number} bucket - MESHLET_BUCKET_OPAQUE / _OPAQUE_TWO_SIDED / _MASKED. The debug
 * shader has no alpha test, so the two two-sided buckets differ only in name.
 * @returns {ShaderMaterial} The material.
 * @ignore
 */
function createMeshletMaterial(bucket) {
    const doubleSided = bucket !== MESHLET_BUCKET_OPAQUE;
    const material = new ShaderMaterial({
        uniqueName: ['MeshletForward', 'MeshletForwardTwoSided', 'MeshletForwardMasked'][bucket],
        vertexWGSL: vertexWGSL,
        fragmentWGSL: fragmentWGSL
    });
    if (doubleSided) {
        material.cull = CULLFACE_NONE;
    }
    material.sceneTexturesWrite = true;
    return material;
}

/**
 * Creates the debug resolve of a hybrid raster frame's software pixels (see
 * MeshletDirector#rasterMode): a full-screen triangle that, for each pixel of the camera's
 * visibility buffer holding one of this world's records, shades it as the debug material
 * would the triangle there and exports its depth into the depth buffer and the scene depth.
 * Phase 1 draws first in its pass; phase 2 tests LESS, so only what is nearer than everything
 * drawn since lands.
 *
 * With exportOnly it is the lit path's depth export instead: depth only (and the stencil its
 * mesh instance sets), no colour or scene depth - the lit resolve after the hardware clusters
 * shades and writes those (see createMeshletLitResolveMaterial).
 *
 * @param {number} phase - 1 or 2.
 * @param {boolean} [exportOnly] - Export the depth only.
 * @returns {ShaderMaterial} The material.
 * @ignore
 */
function createMeshletVisResolveMaterial(phase, exportOnly = false) {
    const material = new ShaderMaterial({
        uniqueName: exportOnly ? 'MeshletVisExport' : 'MeshletVisResolve',
        vertexWGSL: resolveVertexWGSL,
        fragmentWGSL: resolveFragmentWGSL
    });
    material.cull = CULLFACE_NONE;
    material.depthState = new DepthState(phase === 1 ? FUNC_LESSEQUAL : FUNC_LESS, true);
    if (exportOnly) {
        material.setDefine('MESHLET_VIS_EXPORT_ONLY', true);
        material.blendState = BlendState.NOWRITE;
    } else {
        material.sceneTexturesWrite = true;
    }
    return material;
}

export { createMeshletMaterial, createMeshletVisResolveMaterial };
