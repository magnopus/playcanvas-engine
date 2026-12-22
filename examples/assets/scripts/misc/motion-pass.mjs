import { Compute, ComputePass, PIXELFORMAT_RGBA16F, Shader, SHADERLANGUAGE_WGSL, Texture } from 'playcanvas';

// One workgroup per tile. Pack linear depth beside the pixel displacement so each
// reconstruction tap needs only one geometry fetch. Displacements exclude both TAA jitters.
const velocityCS = /* wgsl */ `
    var motionDepth: texture_2d<uff>;
    var motionOutput: texture_storage_2d<rgba16float, write>;
    var tileOutput: texture_storage_2d<rgba16float, write>;
    uniform motionProjection: mat4x4f;
    uniform motionJitter: vec4f;
    uniform motionPlanes: vec4f;
    var<workgroup> vectors: array<vec2f, 256>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32,
            @builtin(workgroup_id) tile: vec3u) {
        let size = textureDimensions(motionOutput);
        var velocity = vec2f(0.0);
        if (all(id.xy < size)) {
            let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
            let far = uniform.motionPlanes.y;
            let near = uniform.motionPlanes.z;
            // TAA can resolve to a larger texture than the opaque depth buffer.
            let depthPixel = vec2u(uv * vec2f(textureDimensions(motionDepth)));
            let raw = textureLoad(motionDepth, depthPixel, 0).r;
            #ifdef SCENE_DEPTHMAP_LINEAR
                #ifdef SCENE_DEPTHMAP_RECIPROCAL
                    let depth = 1.0 / max(raw, 1.0 / far);
                #else
                    let depth = clamp(raw, near, far);
                #endif
                let z = far * (depth - near) / (depth * (far - near));
            #else
                let z = raw;
                let depth = near * far / (far + z * (near - far));
            #endif
            let flip = vec2f(1.0, -1.0);
            let ndc = (uv * 2.0 - 1.0) * flip;
            let prev = uniform.motionProjection * vec4f(ndc - uniform.motionJitter.xy, z, 1.0);
            if (prev.w > 0.001) {
                velocity = (prev.xy / prev.w + uniform.motionJitter.zw - ndc) * flip * 0.5 * vec2f(size);
                velocity *= min(1.0, 128.0 / max(length(velocity), 0.001));
            }
            textureStore(motionOutput, id.xy, vec4f(velocity, depth, 0.0));
        }

        // Even lanes outside a partial tile must participate in every barrier.
        vectors[lane] = velocity;
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            workgroupBarrier();
            if (lane < stride) {
                let a = vectors[lane];
                let b = vectors[lane + stride];
                vectors[lane] = select(a, b, dot(b, b) > dot(a, a));
            }
        }
        if (lane == 0u) {
            textureStore(tileOutput, tile.xy, vec4f(vectors[0], 0.0, 0.0));
        }
    }
`;

const neighborCS = /* wgsl */ `
    var tileInput: texture_2d<f32>;
    var neighborOutput: texture_storage_2d<rgba16float, write>;

    @compute @workgroup_size(8, 8, 1)
    fn main(@builtin(global_invocation_id) id: vec3u) {
        let size = textureDimensions(tileInput);
        if (any(id.xy >= size)) { return; }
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

class MotionPass extends ComputePass {
    planes = new Float32Array(4);

    constructor(device, camera, depth) {
        super(device);
        this.camera = camera;
        const makeTexture = name => new Texture(device, {
            name, width: 1, height: 1, format: PIXELFORMAT_RGBA16F, mipmaps: false, storage: true
        });
        this.velocity = makeTexture('Motion and depth');
        this.tiles = makeTexture('TileMax');
        this.neighbors = makeTexture('NeighborMax');

        const makeCompute = (name, cshader, cdefines) => {
            const shader = new Shader(device, { name, cshader, cdefines, shaderLanguage: SHADERLANGUAGE_WGSL });
            const compute = new Compute(device, shader, name);
            this.computes.push(compute);
            return compute;
        };
        const velocity = makeCompute('Camera velocity and TileMax', velocityCS, depth.defines);
        velocity.setParameter('motionDepth', depth.texture);
        velocity.setParameter('motionOutput', this.velocity);
        velocity.setParameter('tileOutput', this.tiles);
        velocity.setParameter('motionProjection', camera._reprojection.data);
        velocity.setParameter('motionJitter', camera._jitters);
        velocity.setParameter('motionPlanes', this.planes);
        const neighbors = makeCompute('NeighborMax', neighborCS);
        neighbors.setParameter('tileInput', this.tiles);
        neighbors.setParameter('neighborOutput', this.neighbors);
    }

    resize(width, height) {
        const x = Math.ceil(width / 16);
        const y = Math.ceil(height / 16);
        this.camera.fillShaderParams(this.planes);
        this.velocity.resize(width, height);
        this.tiles.resize(x, y);
        this.neighbors.resize(x, y);
        this.computes[0].setupDispatchThreads(width, height);
        this.computes[1].setupDispatchThreads(x, y);
    }

    destroy() {
        for (const compute of this.computes) {
            compute.destroy();
            compute.shader.destroy();
        }
        this.velocity.destroy();
        this.tiles.destroy();
        this.neighbors.destroy();
        super.destroy();
    }
}

export { MotionPass };
