// OpenPBR Surface 1.1, real-time approximation. All per-pixel state is prepared once,
// outside the engine's clustered and directional light loops.
// The hardware masked range is shared by cutouts and both transmission layers.
// Clip whole triangles before rasterization, preserving early depth for opaque buckets.
const openPbrLayerFilter = /* wgsl */ `
    #if defined(MESHLET_OPAQUE_PASS) || defined(MESHLET_TRANSMISSION) || defined(MESHLET_EXIT)
        let opLayer = materialTable[dMeshletMatRow];
        #ifdef MESHLET_OPAQUE_PASS
            let drawLayer = opLayer.transmission.a <= 0.0;
        #elif defined(MESHLET_THIN)
            let drawLayer = opLayer.transmission.a > 0.0 && opLayer.geometry.y > 0.5;
        #else
            let drawLayer = opLayer.transmission.a > 0.0 && opLayer.geometry.y <= 0.5;
        #endif
        #if defined(MESHLET_EXIT) && defined(MESHLET_THIN)
            // Reverse WebGPU clip depth only for the shell lookup. With a modelled
            // wall the nearest backface is the inside of the *front* wall.
            output.position.z = output.position.w - output.position.z;
        #endif
        if (!drawLayer) { output.position = vec4f(0.0, 0.0, -1.0, 1.0); }
    #endif
`;

// A separate depth attachment selects the exit. Store world-space camera
// distance to avoid subtracting two non-linear depth values for millimetre walls.
const openPbrExit = /* wgsl */ `
@fragment
fn fragmentMain(input: FragmentInput) -> FragmentOutput {
    if (pcFrontFacing) { discard; }
    var opacity = materialTable[meshletSurfaceRow()].geometry.x;
    #ifdef OPENPBR_TEXTURES
        opacity *= meshletBaseTex().a;
    #endif
    #ifdef MESHLET_THIN
        if (opacity <= 0.0) { discard; }
    #else
        if (opacity < 0.5) { discard; }
    #endif
    var output: FragmentOutput;
    let eye = uniform.view_position - vPositionW;
    let depth = length(eye);
    #ifdef MESHLET_THIN
        // Reuse RG32F. Positive half distance in the upper bits guarantees a
        // finite float. Store the rear cosine and coverage as two UNORM8s.
        let cosine = abs(dot(normalize(vNormalW), normalize(eye)));
        let angles = pack4x8unorm(vec4f(cosine, opacity, 0.0, 0.0));
        let packed = pack2x16float(vec2f(0.0, min(depth, 65504.0))) | angles;
        output.color = vec4f(bitcast<f32>(packed), f32(vMeshletPickId), 0.0, 1.0);
    #else
        output.color = vec4f(depth, f32(vMeshletPickId), 0.0, 1.0);
    #endif
    return output;
}
`;

const openPbrFrontend = /* wgsl */ `
#include "litShaderCorePS"

#ifdef FORWARD_PASS
#ifdef OPENPBR_SKY
var opSkyVolume: texture_3d<f32>;
var opSkyVolumeSampler: sampler;
uniform opSkyOrigin: vec3f;
uniform opSkyControl: vec2f;

struct OpSky {
    positive: vec3f,
    negative: vec3f,
}

fn opReadSky(position: vec3f, normal: vec3f) -> OpSky {
    let dims = vec3f(textureDimensions(opSkyVolume, 0)) * vec3f(1.0, 1.0, 0.5);
    // Offset towards the receiver hemisphere to avoid interpolating through walls.
    let cell = (position - uniform.opSkyOrigin) / uniform.opSkyControl.x + normal * 0.75;
    let inside = all(cell >= vec3f(0.0)) && all(cell < dims);
    let weight = select(0.0, uniform.opSkyControl.y, inside);
    let uv = clamp(cell, vec3f(0.5), dims - 0.5) / dims * vec3f(1.0, 1.0, 0.5);
    let pos = textureSampleLevel(opSkyVolume, opSkyVolumeSampler, uv, 0.0).rgb;
    let neg = textureSampleLevel(opSkyVolume, opSkyVolumeSampler, uv + vec3f(0.0, 0.0, 0.5), 0.0).rgb;
    return OpSky(mix(vec3f(1.0), pos, weight), mix(vec3f(1.0), neg, weight));
}

fn opSkyVisibility(sky: OpSky, dir: vec3f) -> f32 {
    let weights = dir * dir;
    return dot(weights, select(sky.negative, sky.positive, dir >= vec3f(0.0))) / max(dot(weights, vec3f(1.0)), 1e-6);
}
#endif
var<private> dNormalW: vec3f;
#include "normalMapPS"

var<private> opSurface: MeshletSurface;
var<private> opMetal: f32;
var<private> opMetalF0: vec3f;
var<private> opDielectricF0: f32;
var<private> opCoatF0: f32;
var<private> opNoV: f32;
var<private> opEnergy: vec3f;

fn opF0(relativeIor: f32) -> f32 {
    let r = (relativeIor - 1.0) / (relativeIor + 1.0);
    return r * r;
}

// Broaden the GGX distribution by the local normal variance. Resolve quads may span
// unrelated triangles, so bound the contribution.
fn opFilteredRoughness(normal: vec3f, roughness: f32) -> f32 {
    let dx = dpdx(normal);
    let dy = dpdy(normal);
    let variance = min(0.04, 0.25 * (dot(dx, dx) + dot(dy, dy)));
    let alpha = roughness * roughness;
    return sqrt(sqrt(clamp(alpha * alpha + variance, 0.000001, 1.0)));
}
#endif

fn evaluateFrontend() {
    var surface = materialTable[meshletSurfaceRow()];
    var base = surface.base.rgb;
    var opacity = surface.geometry.x;
    #ifdef OPENPBR_TEXTURES
        let texel = meshletBaseTex();
        base *= texel.rgb;
        opacity *= texel.a;
    #endif
    #ifdef OPENPBR_COLORS
        base *= clamp(vMeshletColor.rgb, vec3f(0.0), vec3f(1.0));
    #endif
    litArgs_opacity = opacity;
    #ifdef FORWARD_PASS
        getNormal();
        var roughness = surface.surface.y;
        var metal = surface.surface.x;
        var emission = surface.emission.rgb * surface.emission.a;
        #ifdef OPENPBR_TEXTURES
            let orm = meshletOrmTex();
            metal *= orm.b;
            roughness *= orm.g;
            let aux = meshletSampleSlot(3u, vec4f(1.0)).rgb;
            if (surface.maps.x > 0.5) {
                surface.coat.x *= aux.r;
                surface.subsurface.a *= aux.b;
            } else {
                emission *= aux;
            }
            if (surface.maps.y > 0.0) {
                surface.fuzz.a *= pow(saturate(orm.g), surface.maps.y);
            }
        #endif
        opSurface = surface;
        opMetal = saturate(metal);
        opMetalF0 = base * surface.base.a;
        let coatWeight = surface.coat.x;
        let coatIor = max(surface.coat.z, 1.0);
        opCoatF0 = opF0(coatIor);
        let ior = max(surface.surface.z, 1.0);
        opDielectricF0 = saturate(mix(opF0(ior), opF0(ior / coatIor), coatWeight) * surface.surface.w);
        let f0 = mix(surface.specular.rgb * opDielectricF0, opMetalF0 * surface.surface.w, opMetal);
        opNoV = saturate(dot(dNormalW, dViewDirW));
        let r = opFilteredRoughness(dNormalW, roughness);
        // Sum the split-sum DFG fit at unit Fresnel. Its angle-dependent terms cancel.
        let ess = 1.0 - 0.55 * r;
        opEnergy = vec3f(1.0) + f0 * (1.0 / ess - 1.0);
        litArgs_specularity = f0;
        litArgs_metalness = opMetal;
        litArgs_ior = 1.0 / ior;
        litArgs_worldNormal = dNormalW;
        litArgs_gloss = 1.0 - r;
        litArgs_ao = 1.0;
        litArgs_emission = emission;
        let scatter = select(surface.subsurface.rgb, saturate(base * surface.maps.z), surface.maps.z > 0.0);
        let body = mix(base, scatter, surface.subsurface.a);
        let diffuseWeight = surface.base.a * (1.0 - opMetal);
        litArgs_albedo = body * diffuseWeight;
        #ifdef LIT_DIFFUSE_TRANSMISSION
            // Thin sheets split their scattering lobe by anisotropy alone. For
            // solids keep the local approximation with a nominal 10 mm slab.
            let radii = surface.diffusion.rgb;
            let solidBack = 0.5 * radii / (radii + 0.01);
            let fraction = select(solidBack, vec3f(surface.maps.w), surface.geometry.y > 0.5);
            let back = surface.subsurface.a * fraction;
            let share = max(max(back.x, back.y), back.z);
            // The backend scales both hemispheres by scalar shares. Normalize
            // the colours, including the fully forward-scattering endpoint.
            litArgs_diffuseTransmission_intensity = share;
            litArgs_diffuseTransmission_color = scatter * diffuseWeight * back / max(share, 1e-6);
            litArgs_albedo = (body - scatter * back) * diffuseWeight / max(1.0 - share, 1e-6);
        #endif
        litArgs_clearcoat_worldNormal = dNormalW;
        litArgs_clearcoat_gloss = 1.0 - opFilteredRoughness(dNormalW, surface.coat.y);
        litArgs_clearcoat_specularity = coatWeight;
        litArgs_sheen_specularity = surface.fuzz.rgb * surface.fuzz.a;
        litArgs_sheen_gloss = 1.0 - surface.coat.w;
    #endif
    #ifdef MESHLET_THIN
        // Composite fractional presence against the linear scene grab below.
        if (opacity <= 0.0) { discard; }
        litArgs_emission *= saturate(opacity);
    #elif defined(LIT_ALPHA_TEST)
        if (opacity < 0.5) { discard; }
    #endif
}
`;

const openPbrFresnel = /* wgsl */ `
fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn getFresnelCC(cosTheta: f32) -> f32 {
    return opCoatF0 + (1.0 - opCoatF0) * pow5(1.0 - saturate(cosTheta));
}

// F82-Schlick. A white specular colour reduces the metal branch to Schlick.
fn getFresnel(cosTheta: f32, gloss: f32, specularity: vec3f) -> vec3f {
    let mu = saturate(cosTheta);
    let x = 1.0 - mu;
    let f = pow5(x);
    let tint = opSurface.specular.rgb;
    let at82 = opMetalF0 + (1.0 - opMetalF0) * pow5(6.0 / 7.0);
    let correction = (1.0 - tint) * at82 * (7.0 / pow(6.0 / 7.0, 6.0)) * mu * x * f;
    let metal = (opMetalF0 + (1.0 - opMetalF0) * f - correction) * opSurface.surface.w;
    let dielectric = tint * (opDielectricF0 + (1.0 - opDielectricF0) * f) * select(0.0, 1.0, opDielectricF0 > 0.0);
    return max(mix(dielectric, metal, opMetal), vec3f(0.0));
}
`;

const openPbrCombine = /* wgsl */ `
#ifdef MESHLET_TRANSMISSION
var meshletExitMap: texture_2d<f32>;
var uSceneColorMap: texture_2d<f32>;
var uSceneColorMapSampler: sampler;
#ifdef MESHLET_TRANSMISSION_DEPTH
var meshletTransmissionDepth: texture_2d<f32>;
#endif

// Reconstruct half-resolution exit distance without blending different objects
// or pulling a cleared texel into the silhouette.
// Returns the chord length, rear incidence cosine and rear coverage.
fn opExitSample(uv: vec2f, front: f32) -> vec3f {
    let size = vec2i(textureDimensions(meshletExitMap));
    let pos = uv * vec2f(size) - 0.5;
    let origin = vec2i(floor(pos));
    let f = fract(pos);
    var sum = vec4f(0.0);
    for (var i = 0; i < 4; i++) {
        let offset = vec2i(i & 1, i >> 1);
        let tap = textureLoad(meshletExitMap, clamp(origin + offset, vec2i(0), size - 1), 0).rg;
        let w = select(1.0 - f, f, offset == vec2i(1));
        #ifdef MESHLET_THIN
            let packed = bitcast<u32>(tap.x);
            let depth = unpack2x16float(packed).y;
            let rear = unpack4x8unorm(packed).xy;
        #else
            let depth = tap.x;
            let rear = vec2f(0.0);
        #endif
        if (tap.y == f32(vMeshletPickId) && depth > front) {
            sum += vec4f(depth - front, rear, 1.0) * w.x * w.y;
        }
    }
    return sum.xyz / max(sum.w, 1e-6);
}

// The projected angular footprint grows with the gap to the receiver.
fn opTransmissionLod(footprint: f32) -> f32 {
    let rough = saturate(1.0 - litArgs_gloss + opSurface.diffusion.w);
    let spread = rough * rough * abs(1.0 - litArgs_ior);
    let vp = uniform.matrix_viewProjection;
    let projected = length(vec3f(vp[0].x, vp[1].x, vp[2].x)) * f32(textureDimensions(uSceneColorMap).x);
    // Bound coarse-mip bleeding across foreground silhouettes.
    return min(5.0, log2(1.0 + spread * footprint * projected));
}

#ifdef MESHLET_THIN
struct OpSheet {
    transmitted: vec3f,
    uncovered: vec3f,
    reflectionGain: vec3f,
}

struct OpSheetResponse {
    transmittance: vec3f,
    extraReflection: vec3f,
}

fn opSheetResponse(cosine: f32) -> OpSheetResponse {
    // Sum reflections between the two interfaces. For per-interface reflectance
    // F and one-way attenuation A, T = A(1-F)^2 / (1-(AF)^2), R = F(1+AT).
    let f = saturate(getFresnel(cosine, litArgs_gloss, litArgs_specularity));
    let cosInside = sqrt(max(1e-6, 1.0 - litArgs_ior * litArgs_ior * (1.0 - cosine * cosine)));
    let a = pow(saturate(opSurface.transmission.rgb), vec3f(1.0 / cosInside));
    let af = a * f;
    let t = a * (1.0 - f) * (1.0 - f) / max(vec3f(1e-6), 1.0 - af * af);
    return OpSheetResponse(t, a * t);
}

fn opThinTransmission(coverage: f32) -> OpSheet {
    let clip = uniform.matrix_viewProjection * vec4f(litArgs_worldPosition, 1.0);
    let uv = getGrabScreenPos(clip);
    let front = distance(uniform.view_position, litArgs_worldPosition);
    let exitSample = opExitSample(uv, front);
    let chord = exitSample.x;
    // A thin sheet has parallel interfaces: the outgoing ray is undeviated.
    // Only count a second wall for a matching backface beyond the pixel footprint.
    let vp = uniform.matrix_viewProjection;
    let scaleY = length(vec3f(vp[0].y, vp[1].y, vp[2].y));
    let pixelWidth = 2.0 * clip.w / (scaleY * f32(textureDimensions(meshletExitMap).y));
    var rear = select(0.0, smoothstep(pixelWidth, 2.0 * pixelWidth, chord), pcFrontFacing);
    var gap = chord / max(front + chord, 1e-6);
    #ifdef MESHLET_TRANSMISSION_DEPTH
        let dims = vec2i(textureDimensions(meshletTransmissionDepth));
        let pixel = clamp(vec2i(uv * vec2f(dims)), vec2i(0), dims - 1);
        let receiver = textureLoad(meshletTransmissionDepth, pixel, 0).r;
        let rearDepth = clip.w * (1.0 + chord / max(front, 1e-6));
        rear *= smoothstep(0.0, max(pixelWidth, 1e-6), receiver - rearDepth);
        gap = saturate(1.0 - clip.w / max(receiver, 1e-6));
    #endif

    // Only rays crossing the hollow shell encounter a second sheet.
    let nearSheet = opSheetResponse(opNoV);
    let weight = opSurface.transmission.a * (1.0 - opMetal);
    let rearWeight = rear * exitSample.z * weight;
    var rearT = vec3f(1.0);
    if (rearWeight > 0.0) {
        rearT = opSheetResponse(exitSample.y).transmittance;
    }
    // Combine independent interface roughness in quadrature.
    let lod = opTransmissionLod(gap * sqrt(2.0 * (1.0 + rearWeight)));
    let scene = textureSampleLevel(uSceneColorMap, uSceneColorMapSampler, uv, lod).rgb;
    var uncovered = vec3f(0.0);
    if (coverage < 1.0) {
        let clear = textureSampleLevel(uSceneColorMap, uSceneColorMapSampler, uv, 0.0).rgb;
        uncovered = mix(clear, scene * rearT, rearWeight);
    }
    let transmitted = scene * nearSheet.transmittance * mix(vec3f(1.0), rearT, rearWeight);
    return OpSheet(transmitted, uncovered, 1.0 + weight * nearSheet.extraReflection);
}
#else
fn opSceneTransmission() -> vec3f {
    let position = vec4f(litArgs_worldPosition, 1.0);
    let clip = uniform.matrix_viewProjection * position;
    let uv = getGrabScreenPos(clip);
    let ray = refract(-dViewDirW, litArgs_worldNormal, litArgs_ior);
    // Estimate normal thickness from the view chord only for a matching exit.
    // Open edges and overlapping instances retain the slab approximation.
    let chord = opExitSample(uv, distance(uniform.view_position, litArgs_worldPosition)).x;
    let measured = pcFrontFacing && chord > 0.0;
    let thickness = select(0.035, chord * opNoV, measured);
    var path = thickness / max(0.05, -dot(ray, litArgs_worldNormal));
    #ifdef MESHLET_TRANSMISSION_DEPTH
        let dims = vec2i(textureDimensions(meshletTransmissionDepth));
        let pixel = clamp(vec2i(uv * vec2f(dims)), vec2i(0), dims - 1);
        let behind = textureLoad(meshletTransmissionDepth, pixel, 0).r;
        path = min(path, max(behind - clip.w, 0.0));
    #endif
    let exitClip = uniform.matrix_viewProjection * (position + vec4f(ray * path, 0.0));
    let shifted = getGrabScreenPos(exitClip);
    let edge = min(shifted, 1.0 - shifted);
    var weight = smoothstep(0.0, 0.02, min(edge.x, edge.y));
    #ifdef MESHLET_TRANSMISSION_DEPTH
        // Reject foreground leaks using the camera's shared linear-depth pyramid.
        let samplePixel = clamp(vec2i(shifted * vec2f(dims)), vec2i(0), dims - 1);
        let z = textureLoad(meshletTransmissionDepth, samplePixel, 0).r;
        weight *= smoothstep(0.0, 0.002, z - clip.w);
    #endif
    // Keep the refracted offset limited to the actual slab.
    var footprint = path / max(clip.w + path, 0.001);
    #ifdef MESHLET_TRANSMISSION_DEPTH
        let receiver = mix(behind, z, weight);
        footprint = max(footprint, saturate(1.0 - clip.w / max(receiver, 0.001)));
    #endif
    let lod = opTransmissionLod(footprint);
    let background = textureSampleLevel(uSceneColorMap, uSceneColorMapSampler, mix(uv, shifted, weight), lod).rgb;
    let tint = saturate(opSurface.transmission.rgb);
    let depth = opSurface.geometry.w;
    if (depth > 0.0) {
        // Beer-Lambert extinction plus a homogeneous source approximation.
        // Use the local diffuse lighting for incident radiance along the ray.
        let unitT = max(tint, vec3f(1e-6)) * opSurface.volume.w;
        let transmittance = pow(unitT, vec3f(path / depth));
        let scattered = opSurface.volume.rgb * dDiffuseLight;
        return mix(scattered, background, transmittance);
    }
    return background * tint;
}
#endif
#endif

fn combineColor(albedo: vec3f, fuzz: vec3f, coat: f32) -> vec3f {
    var body = albedo * dDiffuseLight;
    #ifdef LIT_DIFFUSE_TRANSMISSION
        body += litArgs_diffuseTransmission_color * dDiffuseTransmissionLight;
    #endif
    var spec = dSpecularLight;
    #ifdef LIT_REFLECTIONS
        spec += dReflection.rgb * dReflection.a;
    #endif
    #if defined(MESHLET_THIN) && defined(MESHLET_TRANSMISSION)
        let coverage = saturate(litArgs_opacity);
        let sheet = opThinTransmission(coverage);
        body = mix(body, sheet.transmitted * (1.0 - opMetal), opSurface.transmission.a);
        spec *= sheet.reflectionGain;
    #elif defined(MESHLET_TRANSMISSION)
        let through = opSceneTransmission();
    #elif defined(LIT_REFLECTIONS) && !defined(MESHLET_OPAQUE_PASS)
        // Cameras without a colour grab can still approximate transmission from the dome.
        let eta = select(litArgs_ior, 1.0, opSurface.geometry.y > 0.5);
        let ray = refract(-dViewDirW, litArgs_worldNormal, eta);
        let through = calcReflection(ray, litArgs_gloss) * opSurface.transmission.rgb;
    #endif
    #if !defined(MESHLET_THIN) && (defined(MESHLET_TRANSMISSION) || (defined(LIT_REFLECTIONS) && !defined(MESHLET_OPAQUE_PASS)))
        let reflected = opDielectricF0 + (1.0 - opDielectricF0) * pow5(1.0 - opNoV);
        body = mix(body, through * (1.0 - reflected) * (1.0 - opMetal), opSurface.transmission.a);
    #endif
    var result = body + spec * opEnergy;
    // The LTC approximation integrates one interface. Approximate transmission through
    // the coat on the way in and out, tinting only the substrate.
    let coatThrough = (1.0 - getFresnelCC(opNoV)) * (1.0 - opCoatF0);
    let coated = result * coatThrough * opSurface.coatTint.rgb + ccSpecularLight + ccReflection;
    result = mix(result, coated, coat);
    let grazing = pow5(1.0 - opNoV);
    let fuzzEnergy = opSurface.fuzz.a * (0.08 + 0.35 * grazing);
    let shaded = result * (1.0 - fuzzEnergy) + fuzz * (sSpecularLight + sReflection + dDiffuseLight * grazing * 0.2);
    #if defined(MESHLET_THIN) && defined(MESHLET_TRANSMISSION)
        return mix(sheet.uncovered, shaded, coverage);
    #else
        return shaded;
    #endif
}
`;

export { openPbrExit, openPbrLayerFilter, openPbrFrontend, openPbrFresnel, openPbrCombine };
