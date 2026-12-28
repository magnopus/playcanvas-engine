// Benchmark for the surface cache GI example, used only with `?benchmark=1`, which exposes it as
// `window.giBenchmark`. For example, from the console:
//
//   await giBenchmark.scene('bistro')
//   const reference = await giBenchmark.reference()
//   await giBenchmark.run({ rays: 4 }, reference)
//
// The GPU lowers its clock when a frame leaves it idle, which makes the timings of ordinary frames
// useless for comparisons. So the cost of each compute pass is measured with the app paused, by
// submitting the pass of the last frame many times over and waiting for the GPU to finish.

/* eslint-disable no-await-in-loop -- the measurements must not overlap */

/**
 * @import { AppBase, CameraFrame, Entity, SurfaceCacheGiEffect } from 'playcanvas'
 */

const WIDTH = 480;
const HEIGHT = 256;

const wait = (ms) =>
    new Promise((resolve) => {
        setTimeout(resolve, ms);
    });

const median = (values) => values.sort((a, b) => a - b)[values.length >> 1];

/**
 * @param {object} context - The example.
 * @param {AppBase} context.app - The application.
 * @param {SurfaceCacheGiEffect} context.gi - The effect.
 * @param {CameraFrame} context.cameraFrame - The camera frame.
 * @param {Entity} context.camera - The camera.
 * @param {any} context.data - The observer of the controls.
 * @returns {object} The benchmark.
 */
export const createBenchmark = ({ app, gi, cameraFrame, camera, data }) => {
    // the parts of the engine measured here are private
    const effect = /** @type {any} */ (gi);
    const device = /** @type {any} */ (app.graphicsDevice);
    const source = /** @type {HTMLCanvasElement} */ (device.canvas);
    const canvas = document.createElement('canvas');
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    const context = canvas.getContext('2d', { willReadFrequently: true });

    const frames = async (count, callback) => {
        for (let i = 0; i < count; i++) {
            await new Promise((resolve) => {
                app.once('frameend', resolve);
            });
            callback?.(i);
        }
    };

    // the luminance of the canvas, 0-255
    const capture = () => {
        context.drawImage(source, 0, 0, WIDTH, HEIGHT);
        const { data: pixels } = context.getImageData(0, 0, WIDTH, HEIGHT);
        const luminance = new Float32Array(WIDTH * HEIGHT);
        for (let i = 0; i < luminance.length; i++) {
            luminance[i] = 0.2126 * pixels[i * 4] + 0.7152 * pixels[i * 4 + 1] + 0.0722 * pixels[i * 4 + 2];
        }
        return luminance;
    };

    const difference = (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / a.length;

    /**
     * Applies settings and waits for the light to settle.
     *
     * @param {Record<string, any>} settings - The settings of the effect.
     * @param {number} [settle] - The number of frames to wait.
     */
    const apply = async (settings, settle = 300) => {
        Object.assign(gi, settings);
        cameraFrame.update();
        await frames(settle);
    };

    // the number of patches
    const patches = async () => {
        const renderer = effect._renderer;
        const { ringBuffer, patchBuffer, gridSize } = renderer;
        const ring = await ringBuffer.read(0, 24, new Uint32Array(6), true);
        const selected = await renderer._selectedBuffer.read(0, 8, new Uint32Array(2), true);
        const words = await patchBuffer.read(0, patchBuffer.byteSize, new Uint32Array(patchBuffer.byteSize / 4), true);
        const stride = words.length / (gridSize[2] + 1);
        let live = 0;
        let seen = 0;
        for (let i = ring[2]; i !== ring[3]; i++) {
            const o = (i & gridSize[2]) * stride;
            if (words[o + 3] === 0xffffffff) continue;
            live++;
            if (words[o + 6] !== 0 && gridSize[3] - words[o + 6] < 16) seen++;
        }
        return { live, seen, traced: selected[0] + selected[1] };
    };

    // submits a compute pass a number of times, and returns the milliseconds each took
    const replay = async (compute, count) => {
        await device.wgpu.queue.onSubmittedWorkDone();
        const start = performance.now();
        device.computeDispatch(new Array(count).fill(compute), 'Benchmark');
        device.submit();
        await device.wgpu.queue.onSubmittedWorkDone();
        return performance.now() - start;
    };

    /**
     * Measures the GPU time of each compute pass of the last frame.
     *
     * @returns {Promise<Record<string, number>>} The milliseconds of each pass, and their total.
     */
    const timings = async () => {
        // the passes which ran in the last frame are replayed, with the arguments it left
        await frames(2);
        app.autoRender = false;
        await wait(100);
        const result = {};
        let total = 0;

        // replaying these changes the list of patches the other passes process, so they go last
        const last = (compute) => Number(/Select|Ring/.test(compute.name));
        const computes = [...effect._renderer._dispatch].sort((a, b) => last(a) - last(b));
        for (const compute of computes) {
            await replay(compute, 4);
            const count = Math.min(Math.max(Math.ceil(30 / ((await replay(compute, 8)) / 8)), 8), 400);
            const samples = [];
            for (let i = 0; i < 5; i++) {
                // two lengths, whose difference leaves out the overhead of the submit
                const long = await replay(compute, count * 2);
                samples.push((long - (await replay(compute, count))) / count);
            }
            const time = Math.max(median(samples), 0);
            const name = compute.name.replace('SurfaceCache', '');
            result[name] = (result[name] ?? 0) + time;
            total += time;
        }
        app.autoRender = true;
        for (const name in result) result[name] = Number(result[name].toFixed(3));
        return { total: Number(total.toFixed(2)), ...result };
    };

    // how much the still image changes from frame to frame
    const flicker = async () => {
        const count = 40;
        const sum = new Float64Array(WIDTH * HEIGHT);
        const squares = new Float64Array(WIDTH * HEIGHT);
        await frames(count, () => {
            capture().forEach((value, i) => {
                sum[i] += value;
                squares[i] += value * value;
            });
        });
        const deviation = Array.from(sum, (value, i) =>
            Math.sqrt(Math.max(squares[i] / count - (value / count) ** 2, 0))
        );
        deviation.sort((a, b) => a - b);
        return {
            mean: Number((deviation.reduce((a, b) => a + b, 0) / deviation.length).toFixed(3)),
            p99: Number(deviation[Math.floor(deviation.length * 0.99)].toFixed(2))
        };
    };

    // blocks of pixels, which leave out the noise the eye does too
    const BLOCK = 16;
    const blocks = (image) => {
        const width = WIDTH / BLOCK;
        const result = new Float32Array(width * (HEIGHT / BLOCK));
        image.forEach((value, i) => {
            const x = Math.floor((i % WIDTH) / BLOCK);
            const y = Math.floor(i / WIDTH / BLOCK);
            result[y * width + x] += value / (BLOCK * BLOCK);
        });
        return result;
    };

    // how much areas of the still image drift apart over a longer time, as blotches do
    const drift = async () => {
        const images = [];
        for (let i = 0; i < 4; i++) {
            if (i) await frames(150);
            images.push(blocks(capture()));
        }
        let sum = 0;
        for (let i = 1; i < images.length; i++) sum += difference(images[i], images[i - 1]);
        return Number((sum / (images.length - 1)).toFixed(2));
    };

    // the frames the brightness of the image takes to follow the lights of the scene being switched
    const response = async () => {
        const result = {};
        const mean = (image) => image.reduce((sum, value) => sum + value, 0) / image.length;
        for (const on of [false, true]) {
            const means = [];
            data.set('data.lights', on);
            // the direct light changes in the first frame
            await frames(2);
            await frames(150, () => means.push(mean(capture())));
            await frames(300);
            const final = mean(capture());
            const within = (part) => {
                const limit = Math.abs(means[0] - final) * part;
                const index = means.findIndex((value) => Math.abs(value - final) < limit);
                return index < 0 ? '>150' : index;
            };
            result[on ? 'on' : 'off'] = { half: within(0.5), fifth: within(0.2) };
        }
        return result;
    };

    return {
        apply,
        camera,
        cameraFrame,
        data,
        drift,
        effect,
        flicker,
        frames,
        patches,
        pause: (value) => {
            app.autoRender = !value;
        },
        response,
        timings,

        /**
         * Shows a scene, without animation, and waits for it to load and settle.
         *
         * @param {string} name - The scene.
         */
        async scene(name) {
            data.set('data.animate', false);
            data.set('data.scene', name);
            const count = name === 'bistro' ? 1000 : 1;
            while ((effect._renderer?.world.instanceCount ?? 0) < count || gi.pending > 0) {
                await wait(200);
            }
            await frames(300);
        },

        /**
         * @returns {Promise<Float32Array>} The image many more rays converge to.
         */
        async reference() {
            const { rays, history } = gi;
            await apply({ rays: 32, history: 512 }, 600);
            const image = capture();
            await apply({ rays, history });
            return image;
        },

        /**
         * Measures the costs and the quality with the given settings.
         *
         * @param {Record<string, any>} [settings] - The settings of the effect.
         * @param {Float32Array} [reference] - The image to compare to.
         * @param {boolean} [motion] - Whether to also measure the costs right after the camera moved.
         * @returns {Promise<object>} The results.
         */
        async run(settings = {}, reference, motion = false) {
            await apply(settings);
            const result = { settings, patches: await patches(), flicker: await flicker(), drift: await drift() };
            if (reference) {
                result.error = Number(difference(capture(), reference).toFixed(2));
            }
            result.timings = await timings();
            if (motion) {
                const position = camera.getPosition().clone();
                const forward = camera.forward.clone();
                const controls = /** @type {any} */ (camera.script).cameraControls;
                controls.enabled = false;
                await frames(90, () => camera.setPosition(camera.getPosition().add(forward.clone().mulScalar(0.05))));
                result.motionPatches = await patches();
                result.motionTimings = await timings();
                camera.setPosition(position);
                controls.enabled = true;
            }
            return result;
        }
    };
};
