import { CameraFrameEffect, COMPOSESLOT_SCENE, FRAMERESOURCE_DEPTH } from 'playcanvas';

import { MotionPass } from './motion-pass.mjs';

// Tidal is WebGPU only. Combine lens and shutter effects in the same compose pass so
// separating the colour channels cannot replace the motion-blurred image with sharp samples.
const camcorderPS = /* wgsl */ `
    #ifdef TIDAL_MOTION
        var lensVelocity: texture_2d<f32>;
        var lensNeighbors: texture_2d<f32>;
        uniform lensShutter: f32;

        // Limit each half of the exposure to one tile, the reach of NeighborMax.
        fn shutterRadius(velocity: vec2f) -> vec2f {
            let v = velocity * (0.5 * uniform.lensShutter);
            let r = length(v);
            return v * (smoothstep(0.25, 0.75, r) * min(1.0, 16.0 / max(r, 0.001)));
        }

        fn coverage(delta: vec2f, v: vec2f) -> f32 {
            let along = clamp(dot(delta, v) / max(dot(v, v), 0.001), -1.0, 1.0);
            return 1.0 - smoothstep(0.25, 1.25, length(delta - along * v));
        }
    #endif
    uniform lensFringe: f32;
    uniform lensSeed: f32;

    fn lensSample(uv: vec2f, offset: vec2f, green: f32) -> vec3f {
        #ifdef BLUR_ONLY
            return textureSampleLevel(sceneTexture, sceneTextureSampler, uv, 0.0).rgb;
        #else
            let red = textureSampleLevel(sceneTexture, sceneTextureSampler, uv + offset, 0.0).r;
            let blue = textureSampleLevel(sceneTexture, sceneTextureSampler, uv - offset, 0.0).b;
            return vec3f(red, green, blue);
        #endif
    }

    fn applyCamcorder(scene: vec4f, uv: vec2f) -> vec4f {
        // Radial magnification error, measured relative to the image diagonal.
        let radius = uv * 2.0 - 1.0;
        let size = uniform.sceneTextureSize.xy;
        let p = radius * size;
        let offset = radius * (dot(p, p) / dot(size, size)) * uniform.lensFringe;
        var color = lensSample(uv, offset, scene.g);

        #ifdef TIDAL_MOTION
            let texel = vec2i(uv * size);
            let dominant = shutterRadius(textureLoad(lensNeighbors, texel / 16, 0).xy);
            let extent = length(dominant);
            if (extent > 0.25) {
                let center = textureLoad(lensVelocity, texel, 0).xyz;
                let local = shutterRadius(center.xy);
                let localLength = length(local);
                // A tile may include a fast foreground object against a nearly static wall.
                // Search along both paths, keeping the local direction for ordinary camera pans.
                let search = mix(local, dominant, smoothstep(0.5, 3.0, extent - localLength));
                let count = min(8.0, max(2.0, extent * 0.75));
                let jitter = fract(52.982 * fract(dot(vec2f(texel), vec2f(0.06711, 0.00584)))) - 0.5;
                var weight = 1.0;
                for (var i = 1; i <= i32(ceil(count)); i++) {
                    let path = select(search, local, (i % 2 == 0) && localLength > 0.5);
                    let t = (f32(i) + jitter * 0.55) / (count + 0.5);
                    let shutter = clamp(count + 1.0 - f32(i), 0.0, 1.0) * (1.0 - 0.4 * t * t);
                    for (var side = -1; side <= 1; side += 2) {
                        let delta = path * (t * f32(side));
                        let pos = clamp(uv + delta / size, 0.5 / size, 1.0 - 0.5 / size);
                        let sampleData = textureLoad(lensVelocity, vec2i(pos * size), 0).xyz;
                        // A closer sample can cover this pixel if its own streak reaches us.
                        // A farther sample becomes visible as the centre surface moves away.
                        let incoming = coverage(delta, shutterRadius(sampleData.xy));
                        let outgoing = coverage(delta, local);
                        let behind = smoothstep(-0.025, 0.025, (sampleData.z - center.z) / center.z);
                        let w = shutter * mix(incoming, outgoing, behind);
                        let green = textureSampleLevel(sceneTexture, sceneTextureSampler, pos, 0.0).g;
                        color += w * lensSample(pos, offset, green);
                        weight += w;
                    }
                }
                color /= weight;
            }
        #endif

        #ifdef BLUR_ONLY
            return vec4f(color, scene.a);
        #else
            // Low-amplitude luma noise after temporal accumulation, stable within each tape frame.
            let pixel = floor(uv * size);
            let noise = fract(52.982 * fract(dot(pixel, vec2f(0.06711, 0.00584)) + uniform.lensSeed));
            return vec4f(max(color + (noise - 0.5) * (0.007 + color * 0.028), vec3f(0.0)), scene.a);
        #endif
    }
`;

class CamcorderEffect extends CameraFrameEffect {
    cut = true;

    time = 0;

    constructor(device, camera, params, blurOnly = false) {
        const strength = Number(params.get('motion') ?? 1);
        const shutter = Number.isFinite(strength) ? Math.max(0, Math.min(strength, 2)) : 1;
        super(device, 'camcorder', {
            slot: COMPOSESLOT_SCENE,
            requires: shutter > 0 ? [FRAMERESOURCE_DEPTH] : [],
            wgsl: camcorderPS
        });
        this.camera = camera;
        this.shutter = shutter;
        if (blurOnly) this.setDefine('BLUR_ONLY', '1');
        this.setUniform('lensFringe', params.get('fringe') === '0' ? 0 : 0.002);
        if (this.shutter > 0) this.setDefine('TIDAL_MOTION', '1');
    }

    createPasses({ depth }, passes) {
        if (this.shutter > 0) {
            this.motion = new MotionPass(this.device, this.camera, depth);
            passes.postResolve.push(this.motion);
            this.setUniform('lensVelocity', this.motion.velocity);
            this.setUniform('lensNeighbors', this.motion.neighbors);
        }
    }

    destroyPasses() {
        this.motion?.destroy();
        this.motion = null;
    }

    frameUpdate({ dt, sceneWidth, sceneHeight }) {
        this.motion?.resize(sceneWidth, sceneHeight);
        // Use a fraction of the rendered frame so short frames cannot amplify residual motion.
        const expose = !this.cut && dt > 0 && dt < 0.1;
        this.setUniform('lensShutter', expose ? this.shutter : 0);
        this.cut = false;
        this.time = (this.time + dt) % 60;
        this.setUniform('lensSeed', Math.floor(this.time * 25) * 0.618034 % 1);
    }
}

export { CamcorderEffect };
