// Replaces the ambientModifierPS chunk, whose functions it implements, for the cameras with a global
// illumination provider, see CameraShaderParams#giEnabled. By default it changes nothing. Internal: the
// SurfaceCacheGiEffect of the extras replaces it with one evaluating its indirect diffuse light. The
// providers are WebGPU only, so there is no GLSL version.
export default /* wgsl */`

// returns the ambient light of a surface, from the ambient light of the scene at it
fn modifyAmbient(ambient: vec3f, worldNormal: vec3f) -> vec3f {
    return ambient;
}

// returns the scale of the reflections of the environment, called after modifyAmbient
fn getReflectionOcclusion() -> f32 {
    return 1.0;
}

// returns the reflection of a surface, with its Fresnel applied, from that of the environment. Called after
// modifyAmbient. The specularity is the reflectance facing the surface.
fn modifyReflection(reflection: vec3f, specularity: vec3f, gloss: f32, worldNormal: vec3f, viewDir: vec3f, reflDir: vec3f) -> vec3f {
    return reflection;
}
`;
