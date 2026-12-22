// Read the baked Playground graph references. The four streamed slots already contain the
// evaluated base colour, opacity, metallic/roughness, tangent normal and either emission or packed surface masks.
const mapped = {
    base_color: [1, 1, 1],
    geometry_opacity: 1,
    base_metalness: 1,
    specular_roughness: 1,
    emission_color: [1, 1, 1]
};

/**
 * Resolve the numeric inputs of the Playground graphs in material table order. A connected
 * streamed input uses a unit factor. Keep authored USD opinions stronger than MaterialX.
 *
 * @param {object} gltf - Parsed GLB.
 * @returns {object[]} Resource-local surface inputs.
 */
export function readPlaygroundMaterials(gltf) {
    const { graphs, usdOverrides, sourceMetersPerUnit = 0.01 } = gltf.extras.openPBR;
    return gltf.materials.map((material) => {
        const { graph: name, surfaceMasks, emissionPeak } = material.extras.openPBR;
        const inputs = {};
        const operations = graphs[name]?.operations;
        const overrides = usdOverrides[name]?.mtlxopen_pbr_surface ?? {};
        for (const { name: key, value, type, nodename } of graphs[name]?.inputs ?? []) {
            if (overrides[key]?.value != null) continue;
            if (value === undefined) {
                if (Object.hasOwn(mapped, key)) inputs[key] = mapped[key];
                if (key === 'emission_luminance' && emissionPeak !== undefined) inputs[key] = emissionPeak;
                if (key === 'fuzz_weight' && operations?.fuzzRoughnessPower) {
                    inputs[key] = 1;
                    inputs.fuzzRoughnessPower = operations.fuzzRoughnessPower;
                }
                if (key === 'subsurface_color' && operations?.subsurfaceBaseGain) {
                    inputs.subsurfaceBaseGain = operations.subsurfaceBaseGain;
                }
                if (
                    surfaceMasks &&
                    ((key === 'coat_weight' && nodename === 'Coat_Weight') ||
                        (key === 'subsurface_weight' && nodename === 'SSSweight'))
                ) {
                    inputs[key] = 1;
                    inputs.surfaceMasks = true;
                }
            } else if (type === 'color3') {
                inputs[key] = value.split(',').map(Number);
            } else {
                inputs[key] = type === 'boolean' ? value === 'true' : Number(value);
            }
        }
        for (const [key, input] of Object.entries(overrides)) {
            if (input.value !== null) inputs[key] = input.value;
        }
        // The baked geometry and the renderer use metres. OpenPBR distances in
        // this library are authored in the source stage's units.
        if (inputs.transmission_depth > 0) inputs.transmission_depth *= sourceMetersPerUnit;
        inputs.subsurface_radius = (inputs.subsurface_radius ?? 1) * sourceMetersPerUnit;
        return inputs;
    });
}
