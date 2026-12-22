import { OBJECT_FLAG_HAS_COLORS, OBJECT_FLAG_HAS_TANGENTS } from '../constants.js';

// One uniform row per refresh, shared by cell, instance, DAG and meshlet tests. Project
// along the whole light ray so casters outside the camera frustum still contribute.
const MAX_SHADOW_REFRESHES = 64;

const meshletShadowProbeWGSL = /* wgsl */ `
    uniform shadowTiles: array<vec4f, ${MAX_SHADOW_REFRESHES}>;
    uniform shadowRight: vec3f;
    uniform shadowUp: vec3f;
    uniform shadowCount: u32;

    // XY centre, guarded half-width and texels per metre. The nearest point of the square
    // handles corner contacts without charging every tile in the projected bounding box.
    fn touchesTile(point: vec2f, radius: f32, tile: vec4f) -> bool {
        let gap = max(abs(point - tile.xy) - tile.zz, vec2f(0.0));
        return dot(gap, gap) <= radius * radius;
    }

    fn lightPoint(center: vec3f) -> vec2f {
        return vec2f(dot(center, uniform.shadowRight), dot(center, uniform.shadowUp));
    }

    fn tileScale(center: vec3f, radius: f32) -> f32 {
        let point = lightPoint(center);
        var scale = 0.0;
        for (var i = 0u; i < uniform.shadowCount; i++) {
            let tile = uniform.shadowTiles[i];
            if (touchesTile(point, radius, tile)) { scale = max(scale, tile.w); }
        }
        return scale;
    }

    fn meshletInCullVolume(center: vec3f, radius: f32) -> bool {
        let point = lightPoint(center);
        for (var i = 0u; i < uniform.shadowCount; i++) {
            if (touchesTile(point, radius, uniform.shadowTiles[i])) { return true; }
        }
        return false;
    }
`;

// Used only in the final overlap pass. Orthographic projection preserves convexity, so
// intervals enclosing all decoded vertices also enclose every point of every triangle.
const meshletShadowBoundsWGSL = /* wgsl */ `
    uniform pageSizeWords : u32;
    var<storage, read> pagePool : array<u32>;

    struct ShadowBounds {
        lo: vec4f,
        hi: vec4f
    };

    fn shadowAxes(p: vec2f) -> vec4f {
        return vec4f(p, p.x + p.y, p.x - p.y);
    }

    fn projectedBounds(instance: u32, mref: u32, world: mat4x4f, primitive: MeshletPrimitiveData) -> ShadowBounds {
        let flags = objectData[instance].flags;
        let page = meshletPageLayout(meshletRefSlot(mref) * uniform.pageSizeWords,
            (flags & ${OBJECT_FLAG_HAS_TANGENTS}u) != 0u, primitive.uvFloatsPerVertex, (flags & ${OBJECT_FLAG_HAS_COLORS}u) != 0u);
        let first = meshletVerticesOffset(mref);
        let count = meshletVertexCount(mref);
        var lo = vec4f(3.4e38);
        var hi = -lo;
        for (var j = 0u; j < count; j++) {
            var vertex = first + j;
            if (!page.compact) {
                vertex = pagePool[page.meshletVertexBase + vertex];
            }
            let local = meshletPagePosition(page, vertex, primitive.gridOrigin, primitive.gridStep);
            let axes = shadowAxes(lightPoint((world * vec4f(local, 1.0)).xyz));
            lo = min(lo, axes);
            hi = max(hi, axes);
        }
        return ShadowBounds(lo, hi);
    }

    fn boundsTouchTile(bounds: ShadowBounds, tile: vec4f) -> bool {
        let center = shadowAxes(tile.xy);
        // Keep boundary contacts. The unnormalised diagonal extent of the guarded
        // square is twice its half-width. Allow for f32 rounding at large coordinates.
        let pad = max(1.0, max(abs(tile.x), abs(tile.y))) * 1e-6;
        let extent = vec4f(1.0, 1.0, 2.0, 2.0) * (tile.z + pad);
        return all(bounds.lo <= center + extent) && all(bounds.hi >= center - extent);
    }
`;

export { MAX_SHADOW_REFRESHES, meshletShadowProbeWGSL, meshletShadowBoundsWGSL };
