// The longest TileMax velocity of the 3x3 tiles around each tile, its NeighborMax.
export default /* wgsl */`
    var tileInput: texture_2d<f32>;
    var neighborOutput: texture_storage_2d<rgba16float, write>;

    @compute @workgroup_size(8, 8, 1)
    fn main(@builtin(global_invocation_id) id: vec3u) {
        let size = textureDimensions(tileInput);
        if (any(id.xy >= size)) {
            return;
        }
        var best = vec2f(0.0);
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let p = clamp(vec2i(id.xy) + vec2i(x, y), vec2i(0), vec2i(size) - 1);
                let v = textureLoad(tileInput, p, 0).xy;
                best = select(best, v, dot(v, v) > dot(best, best));
            }
        }
        textureStore(neighborOutput, id.xy, vec4f(best, 0.0, 0.0));
    }
`;
