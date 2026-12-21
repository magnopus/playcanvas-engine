/**
 * A/B GPU timing harness for the meshlet examples. Opens one example page directly (not the
 * examples browser shell) in a headed Chrome, waits until the meshlets are playable and streaming
 * has settled, enables the GPU profiler with per-stage pass detail, then alternates the given
 * variants round-robin in the same page and prints the median frame GPU time, the median of each
 * pass and a few counters per variant, as a table and as JSON.
 *
 *   node examples/utils/meshlet-ab.mjs --example zorah \
 *       --variant hw="app.systems.meshlet.rasterMode='hardware'" \
 *       --variant sw="app.systems.meshlet.rasterMode='hybrid'" \
 *       --rounds 3 --frames 150 --settle 60 --screenshot --out /tmp/ab
 *
 * WebGPU needs a headed Chrome on an http://localhost page (headless Chrome on macOS has no
 * adapter). Run one Chrome at a time: GPU timings of concurrent browsers interfere. Run-to-run
 * noise is large, so compare variants within one run, over several rounds, by their medians.
 *
 * Options:
 *   --example <name>    zorah (default), basic (bunny), bistro (meshlet-basic with the Bistro),
 *                       caldera, or any other `graphics/meshlet-<name>` example.
 *   --params <query>    Extra example URL parameters, `k=v&k2=v2` (e.g. `taa=0&scale=1`).
 *   --variant n=<js>    A variant: JS run in the page when the variant becomes active. Repeatable,
 *                       at least one. Each variant must set all the state it depends on, as they
 *                       run one after the other in the same page. In scope: `app`, `pc` (the
 *                       engine module), `camera` (the main CameraComponent), `device` and `ab`
 *                       (helpers: `ab.setColorMode(MESHLET_COLOR_MODE value | null)` applies a
 *                       colour mode to every world each frame, after the example's own handler;
 *                       `ab.directors()`; `ab.shadowDemand()`). Example: `--variant
 *                       meshlet="ab.setColorMode(2)"`, `--variant lit="ab.setColorMode(0)"`.
 *   --setup <js>        JS run once after settling, before the first round (same scope).
 *   --every-frame <js>  JS run before every frame update of every variant (same scope), e.g.
 *                       `ab.shadowDemand()?.cache.reset()` to rasterise cold shadow pages each
 *                       frame.
 *   --counter n=<js>    An extra numeric counter (expression, same scope), sampled every
 *                       animation frame while sampling; reported as a median. Repeatable.
 *   --pose <js>         JS run once after the page loads, before settling, to set the camera
 *                       (same scope). The examples' default views are used otherwise.
 *   --rounds <n>        Rounds over all variants (default 3). Round r starts at variant r mod n,
 *                       so no variant always runs first.
 *   --frames <n>        GPU reports sampled per variant per round (default 150).
 *   --settle <n>        Frames waited after switching variant before sampling (default 60).
 *   --settle-ms <ms>    Least wall time waited after switching variant (default 1000), whatever
 *                       the frame count: readbacks (counters, streaming, shadow demand) complete
 *                       in wall time, so a few frames at a high frame rate are not enough.
 *   --screenshot        Save `<variant>-r<round>.png` per variant per round into --out.
 *   --out <dir>         Output directory for results.json and screenshots.
 *   --no-detail         Leave gpuProfiler.passDetail off (the cull chain is one pass; frame totals
 *                       closer to production).
 *   --settle-timeout <s> Longest wait for streaming to settle (default 240). The run continues
 *                       when it expires and reports `settled: false`.
 *   --unthrottled       Launch Chrome with --disable-gpu-vsync --disable-frame-rate-limit, so
 *                       frames are not capped at the display rate. Use it for light scenes (the
 *                       bunny, the Bistro): when the GPU idles for most of a vsync interval the
 *                       Apple GPU changes clocks between rounds and their GPU-time medians differ
 *                       by up to ~60%. The table warns when wall time exceeds 1.5x GPU time.
 *                       Frame-count based recipes (e.g. a reset every 30 frames) then run
 *                       several times as often in wall time, and readback-driven state lags
 *                       more frames behind: --settle-ms keeps the settle long enough.
 *   --quiet <s>         Seconds without new page or texture fetches that count as settled (3).
 *   --width <css px>    Viewport width (default 1512); --height (default 797). With the device
 *                       scale factor of 2 that is a 3024x1594 canvas, the M3 Max's full window.
 *   --port <n>          Examples dev server port (default $EXAMPLES_PORT or 5555). A server is
 *                       started when nothing answers there, and stopped at the end unless
 *                       --keep-server is given. An already running server is reused and left.
 *   --engine <type>     dev (default: engine source), or prf/rel/dbg to serve
 *                       build/playcanvas.<type>.mjs. Only applies to a server this script starts.
 *   --timeout <s>       Give up after this many seconds (default 1200).
 *
 * Environment: CHROME_PATH overrides the Chrome executable (default: the installed Google Chrome).
 *
 * Built-in counters: renderedMeshlets (main view, summed over worlds), cutTriangles (the cut's
 * index demand / 3: after occlusion admission of the roots, before the per-cluster occlusion
 * test; it changes with occlusion and is not drawn triangles), residentPages, worlds.
 *
 * Shadow workload (when the world has virtual shadows): the harness reads the shadow demand and
 * caster probe totals at the start and end of each sample, and reports per variant the pages the
 * cache scheduled for update, the pages and triangles the raster admitted (within its copy and
 * triangle limits; rejected pages retry later) per frame and in total, and PageRaster /
 * PageIndices mean GPU time per million admitted triangles. The amount of VSM raster work differs
 * between runs and variants (it depends on the cache state and the update budget), so compare
 * VSM raster cost by these normalised numbers, not by frame deltas.
 *
 * Recipes:
 *   - Per-variant per-frame work: a variant can set `ab.everyFrame = ab.compile('<js>')` (and the
 *     other variants `ab.everyFrame = null`). A VSM cold fill every 30 frames, which makes the
 *     page raster passes (MeshletPageIndices / MeshletPageRaster) run with real work:
 *     --variant cold="ab.n=0; ab.everyFrame=ab.compile('if (++ab.n % 30 === 0) ab.shadowDemand()?.cache.reset()')"
 *     At a static pose without it the VSM raster passes do not run at all.
 *   - MESHLET colour mode (`ab.setColorMode(2)`) is the one the hybrid raster (rasterMode
 *     'hybrid') resolves in. Its debug material writes the CameraFrame scene depth, so HZB
 *     occlusion and SSAO work in it (they did not before the hybrid raster stage: older MESHLET
 *     mode baselines are not comparable). Compare variants only within one colour mode.
 *   - Report the hybrid raster's fixed cost from --no-detail runs: with pass detail its resolves
 *     run in passes of their own (MeshletVisExport1/2), whose extra target store and load
 *     overstate it on light scenes.
 *
 * Output: a table of frame GPU ms (span of the first to last GPU timestamp of the frame), frame
 * wall ms, per-pass GPU ms (median over the frames the pass ran in, and its share of frames when
 * below 100%) and counters per variant, plus the difference of each variant to the first. Pass
 * timestamps overlap on Apple GPUs: never sum pass timings to estimate a frame saving.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { launch } from 'puppeteer';

const examplesDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

// ---------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------

const REPEATABLE = new Set(['variant', 'counter']);
const args = process.argv.slice(2);
const flags = new Map();
/** @type {Map<string, Array<[string, string]>>} */
const lists = new Map([['variant', []], ['counter', []]]);
for (let i = 0; i < args.length; i++) {
    if (!args[i].startsWith('--')) continue;
    const key = args[i].slice(2);
    const next = args[i + 1];
    if (next === undefined || next.startsWith('--')) {
        flags.set(key, true);
        continue;
    }
    i++;
    if (REPEATABLE.has(key)) {
        const eq = next.indexOf('=');
        if (eq <= 0) throw new Error(`--${key} expects name=<js>, got ${next}`);
        lists.get(key).push([next.slice(0, eq), next.slice(eq + 1)]);
    } else {
        flags.set(key, next);
    }
}

const variants = lists.get('variant');
if (!variants.length) {
    throw new Error('At least one --variant name=<js> is needed (e.g. --variant base="")');
}
const counters = lists.get('counter');

const EXAMPLES = {
    zorah: { example: 'meshlet-zorah' },
    basic: { example: 'meshlet-basic' },
    bunny: { example: 'meshlet-basic' },
    bistro: { example: 'meshlet-basic', params: { asset: 'bistro' } },
    caldera: { example: 'meshlet-caldera', params: { pool: '4096' } }
};
const exampleKey = String(flags.get('example') ?? 'zorah');
const exampleDef = EXAMPLES[exampleKey] ?? { example: `meshlet-${exampleKey}` };

const port = Number(flags.get('port') ?? process.env.EXAMPLES_PORT ?? 5555);
const engine = String(flags.get('engine') ?? 'dev');
const enginePath = engine === 'dev' ? null : path.resolve(examplesDir, `../build/playcanvas.${engine}.mjs`);
const rounds = Math.max(1, Number(flags.get('rounds') ?? 3));
const frames = Math.max(1, Number(flags.get('frames') ?? 150));
const settleFrames = Math.max(0, Number(flags.get('settle') ?? 60));
const settleMinMs = Math.max(0, Number(flags.get('settle-ms') ?? 1000));
const settleTimeoutMs = Number(flags.get('settle-timeout') ?? 240) * 1000;
const quietMs = Number(flags.get('quiet') ?? 3) * 1000;
const timeoutMs = Number(flags.get('timeout') ?? 1200) * 1000;
const unthrottled = !!flags.get('unthrottled');
const width = Number(flags.get('width') ?? 1512);
const height = Number(flags.get('height') ?? 797);
const outDir = flags.get('out') ? path.resolve(String(flags.get('out'))) : null;
const screenshots = !!flags.get('screenshot');
if (screenshots && !outDir) throw new Error('--screenshot needs --out <dir>');

const query = new URLSearchParams({ deviceType: 'webgpu', ...exampleDef.params });
if (flags.get('params')) {
    new URLSearchParams(String(flags.get('params'))).forEach((value, key) => query.set(key, value));
}
const baseUrl = `http://localhost:${port}/iframe/graphics_${exampleDef.example}.html`;
const url = `${baseUrl}?${query}`;

// ---------------------------------------------------------------------------------------------
// Dev server
// ---------------------------------------------------------------------------------------------

/**
 * @param {string} target - URL to probe.
 * @returns {Promise<boolean>} True when the server answers.
 */
const reachable = async (target) => {
    try {
        const response = await fetch(target, { method: 'HEAD' });
        return response.ok;
    } catch {
        return false;
    }
};

/** @type {import('node:child_process').ChildProcess|null} */
let server = null;

const stopServer = () => {
    // npm starts vite as a child: signal the whole process group
    if (server?.pid && !flags.get('keep-server')) process.kill(-server.pid, 'SIGTERM');
};

const ensureServer = async () => {
    if (await reachable(baseUrl)) {
        if (enginePath) console.log('A server is already running: --engine has no effect on it.');
        return;
    }
    if (enginePath && !fs.existsSync(enginePath)) {
        throw new Error(`${enginePath} does not exist; run \`npm run build:${engine}:esm\` first`);
    }
    console.log(`Starting the examples dev server on port ${port} (engine: ${engine})...`);
    server = spawn('npm', ['run', 'develop'], {
        cwd: examplesDir,
        env: {
            ...process.env,
            EXAMPLES_PORT: String(port),
            ...(enginePath ? { ENGINE_PATH: path.relative(examplesDir, enginePath) } : {})
        },
        stdio: 'ignore',
        detached: true
    });
    if (flags.get('keep-server')) server.unref();
    const deadline = Date.now() + 180000;
    while (Date.now() < deadline) {
        if (await reachable(baseUrl)) {  // eslint-disable-line no-await-in-loop
            if (flags.get('keep-server')) console.log(`Dev server left running (process group ${server.pid}).`);
            return;
        }
        await new Promise((resolve) => {  // eslint-disable-line no-await-in-loop
            setTimeout(resolve, 1000);
        });
    }
    throw new Error('The examples dev server did not start in time');
};

// ---------------------------------------------------------------------------------------------
// In-page helpers (serialised into the page with page.evaluate)
// ---------------------------------------------------------------------------------------------

/**
 * Installs `window.__ab` in the example page. Runs in the browser.
 *
 * @param {{ counters: Array<[string, string]>, everyFrame: string|null, detail: boolean }} options - Counter
 * expressions, the per-frame hook and whether to request per-stage pass timings.
 * @returns {object} Device and canvas details.
 */
function installHelpers({ counters: counterDefs, everyFrame, detail }) {
    const pc = window.pc;
    const app = pc.AppBase.getApplication('application-canvas') ?? pc.AppBase.getApplication();
    const device = app.graphicsDevice;
    const cameraEntity = app.root.findByName('Camera');
    const camera = cameraEntity?.camera ?? app.root.findComponents('camera')[0];
    const scope = ['app', 'pc', 'camera', 'device', 'ab'];

    const ab = {
        app,
        pc,
        device,
        camera,
        colorMode: null,
        /** @type {Function|null} */
        everyFrame: null,
        compile(body, isExpression) {
            // eslint-disable-next-line no-new-func
            return new Function(...scope, isExpression ? `return (${body});` : body);
        },
        run(fn) {
            return fn(app, pc, camera, device, ab);
        },
        directors() {
            return (app.systems.meshlet?.directors ?? []).filter(d => d.world?.finalized);
        },
        shadowDemand() {
            return app.systems.meshlet?.group?.shadowDemand ?? null;
        },
        // cumulative shadow demand / caster probe totals; sample() reports their deltas
        shadowTotals() {
            const demand = ab.shadowDemand();
            if (!demand) return null;
            const t = demand.casters?.totals;
            return {
                demandSamples: demand.samples ?? 0,
                updates: demand.totalUpdates ?? 0,
                rasterSamples: t?.samples ?? 0,
                rasterPages: t?.rasterPages ?? 0,
                rasterTriangles: t?.rasterTriangles ?? 0,
                rasterDropped: t?.dropped ?? 0
            };
        },
        setColorMode(mode) {
            ab.colorMode = mode;
            ab.applyColorMode();
        },
        applyColorMode() {
            if (ab.colorMode === null) return;
            for (const d of ab.directors()) {
                if (d.world.colorMode !== ab.colorMode) d.world.setColorMode(ab.colorMode);
            }
        },
        view(director) {
            return director.views?.get(camera) ?? director.views?.values().next().value;
        },
        stream() {
            let fetched = 0, inFlight = 0, texInFlight = 0, texSlots = 0, demandSettled = true, playable = true;
            for (const d of ab.directors()) {
                const r = d.residency;
                if (r) {
                    fetched += r.fetchedPages ?? 0;
                    inFlight += r.inFlight?.size ?? 0;
                    demandSettled &&= !!r.demandSettled;
                    playable &&= !!r.playable;
                }
                const t = d.world.textures;
                if (t) {
                    texInFlight += t._inFlight?.size ?? 0;
                    texSlots += t.slotsUsed ?? 0;
                }
            }
            return { fetched, inFlight, texInFlight, texSlots, demandSettled, playable };
        },
        counters() {
            let rendered = 0, cutIndices = 0, resident = 0;
            const ds = ab.directors();
            for (const d of ds) {
                const view = ab.view(d);
                rendered += view?.renderedMeshlets ?? 0;
                const idx = view?.lastDemand?.indices;
                if (idx) cutIndices += idx.reduce((a, b) => a + b, 0);
                resident += d.residency?.residentPages ?? 0;
            }
            const out = { renderedMeshlets: rendered, cutTriangles: cutIndices / 3, residentPages: resident, worlds: ds.length };
            for (const [name, fn] of ab.counterFns) {
                try {
                    const v = Number(ab.run(fn));
                    if (Number.isFinite(v)) out[name] = v;
                } catch {
                    // a counter whose source is not ready yet
                }
            }
            return out;
        },
        frames(n, minMs = 0) {
            return new Promise((resolve) => {
                let left = n;
                const end = performance.now() + minMs;
                const tick = () => {
                    if (left-- <= 0 && performance.now() >= end) resolve();
                    else requestAnimationFrame(tick);
                };
                tick();
            });
        },
        async settle(timeoutMs, quietMs) {
            const start = performance.now();
            const system = app.systems.meshlet;
            if (system?.whenPlayable) {
                await Promise.race([
                    system.whenPlayable(),
                    new Promise((resolve) => {
                        setTimeout(resolve, timeoutMs);
                    })
                ]);
            }
            const playableMs = performance.now() - start;
            let last = null;
            let lastChange = performance.now();
            // [time, rendered meshlets] over the last quietMs: the count must hold within 2%
            const rendered = [];
            for (;;) {
                await ab.frames(1); // eslint-disable-line no-await-in-loop
                const now = performance.now();
                const s = ab.stream();
                const key = `${s.fetched}|${s.texSlots}|${ab.directors().length}`;
                if (key !== last || s.inFlight || s.texInFlight) {
                    last = key;
                    lastChange = now;
                }
                rendered.push([now, ab.counters().renderedMeshlets]);
                const covered = now - rendered[0][0] >= quietMs;
                while (rendered.length > 1 && now - rendered[1][0] >= quietMs) rendered.shift();
                const counts = rendered.map(r => r[1]);
                const hi = Math.max(...counts);
                const lo = Math.min(...counts);
                const stable = covered && hi > 0 && (hi - lo) / hi < 0.02;
                if (now - lastChange >= quietMs && stable && ab.directors().length) {
                    return { settled: true, playableMs, settleMs: now - start, ...s };
                }
                if (now - start > timeoutMs) {
                    return { settled: false, playableMs, settleMs: now - start, stable, ...s };
                }
            }
        },
        sample(n, timeoutMs) {
            const gp = device.gpuProfiler;
            const startVersion = device.renderVersion;
            const reports = [];
            const seen = new Set();
            const wall = [];
            const counterSamples = [];
            let order = null;
            const shadowStart = ab.shadowTotals();
            const previous = gp.onReport;
            return new Promise((resolve) => {
                let last = performance.now();
                let done = false;
                const finish = () => {
                    done = true;
                    gp.onReport = previous;
                    const shadowEnd = ab.shadowTotals();
                    let shadow = null;
                    if (shadowStart && shadowEnd) {
                        shadow = { frames: wall.length };
                        for (const key in shadowEnd) shadow[key] = shadowEnd[key] - shadowStart[key];
                    }
                    resolve({ reports, wall, counters: counterSamples, order: order ?? [], shadow });
                };
                gp.onReport = (version, timings) => {
                    previous?.(version, timings);
                    if (done || version <= startVersion || seen.has(version)) return;
                    seen.add(version);
                    const passes = {};
                    timings.forEach((ms, name) => {
                        passes[name] = ms;
                    });
                    if (!order) order = [...new Set(gp.passTimingsInOrder.names)];
                    reports.push({ version, frameMs: gp.frameTime ?? null, passes });
                    if (reports.length >= n) finish();
                };
                const deadline = performance.now() + timeoutMs;
                const tick = () => {
                    if (done) return;
                    const now = performance.now();
                    wall.push(now - last);
                    last = now;
                    counterSamples.push(ab.counters());
                    if (now > deadline) finish();
                    else requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
            });
        }
    };
    ab.counterFns = counterDefs.map(([name, expr]) => [name, ab.compile(expr, true)]);
    if (everyFrame) ab.everyFrame = ab.compile(everyFrame, false);

    // after the example's own framerender handlers, so a forced colour mode wins
    app.on('framerender', () => ab.applyColorMode());
    app.on('update', () => {
        if (ab.everyFrame) ab.run(ab.everyFrame);
    });

    device.gpuProfiler.enabled = true;
    device.gpuProfiler.passDetail = detail;
    window.__ab = ab;

    const lim = device.limits ?? {};
    const info = device.gpuAdapter?.info ?? {};
    return {
        canvas: [device.canvas.width, device.canvas.height],
        dpr: window.devicePixelRatio,
        userAgent: navigator.userAgent,
        adapter: `${info.vendor ?? ''} ${info.architecture ?? ''} ${info.description ?? ''}`.trim(),
        supportsAtomicVec2uMinMax: !!device.supportsAtomicVec2uMinMax,
        maxStorageBuffersPerShaderStage: lim.maxStorageBuffersPerShaderStage,
        camera: camera?.entity?.name ?? null
    };
}

// ---------------------------------------------------------------------------------------------
// Statistics and printing
// ---------------------------------------------------------------------------------------------

/**
 * @param {number[]} values - Numbers.
 * @returns {number|null} The median, or null for none.
 */
const median = (values) => {
    if (!values.length) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const mid = sorted.length >> 1;
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const round3 = v => (v === null ? null : Math.round(v * 1000) / 1000);

/**
 * Summarises the samples of one variant, pooled over its rounds.
 *
 * @param {object[]} samples - The variant's samples, one per round.
 * @returns {object} The summary.
 */
const summarise = (samples) => {
    const reports = samples.flatMap(s => s.reports);
    const frameMs = reports.map(r => r.frameMs).filter(v => v !== null);
    const passNames = new Set();
    for (const s of samples) s.order.forEach(n => passNames.add(n));
    for (const r of reports) Object.keys(r.passes).forEach(n => passNames.add(n));
    const passes = {};
    for (const name of passNames) {
        const present = reports.filter(r => name in r.passes).map(r => r.passes[name]);
        passes[name] = {
            median: round3(median(present)),
            mean: round3(present.reduce((a, b) => a + b, 0) / Math.max(reports.length, 1)),
            presentPct: Math.round(100 * present.length / Math.max(reports.length, 1))
        };
    }
    const counterNames = new Set(samples.flatMap(s => s.counters.flatMap(c => Object.keys(c))));
    const counterMedians = {};
    for (const name of counterNames) {
        counterMedians[name] = median(samples.flatMap(s => s.counters.map(c => c[name]).filter(v => v !== undefined)));
    }
    // shadow workload, summed over rounds and normalised per frame / per million triangles
    let shadow = null;
    const shadowSamples = samples.map(s => s.shadow).filter(Boolean);
    if (shadowSamples.length) {
        const sum = {};
        for (const sh of shadowSamples) for (const key in sh) sum[key] = (sum[key] ?? 0) + sh[key];
        const perFrame = v => round3(v / Math.max(1, sum.frames));
        const msPerMtri = (name) => {
            const mean = passes[name]?.mean;
            return mean === undefined || !sum.rasterTriangles ? null :
                round3(mean / (sum.rasterTriangles / Math.max(1, sum.frames) / 1e6));
        };
        shadow = {
            ...sum,
            updatesPerFrame: perFrame(sum.updates),
            rasterPagesPerFrame: perFrame(sum.rasterPages),
            rasterTrianglesPerFrame: Math.round(sum.rasterTriangles / Math.max(1, sum.frames)),
            pageRasterMsPerMtri: msPerMtri('MeshletPageRaster'),
            pageIndicesMsPerMtri: msPerMtri('MeshletPageIndices')
        };
    }
    return {
        reports: reports.length,
        frameGpuMs: round3(median(frameMs)),
        frameGpuMsPerRound: samples.map(s => round3(median(s.reports.map(r => r.frameMs).filter(v => v !== null)))),
        frameGpuP90Ms: round3([...frameMs].sort((a, b) => a - b)[Math.floor(frameMs.length * 0.9)] ?? null),
        wallMs: round3(median(samples.flatMap(s => s.wall.slice(1)))),
        passes,
        passOrder: [...passNames],
        counters: counterMedians,
        shadow
    };
};

/**
 * @param {object} result - The run result.
 */
const printTable = (result) => {
    const names = Object.keys(result.variants);
    const sums = names.map(n => result.variants[n]);
    const col = 11;
    const label = 40;
    const fmt = v => (v === null || v === undefined ? 'n/a' : (Number.isInteger(v) || Math.abs(v) >= 1e4 ? String(Math.round(v)) : v.toFixed(3)));
    const header = `${''.padEnd(label)}${names.map(n => n.slice(0, col - 1).padStart(col)).join('')}` +
        `${names.slice(1).map(n => `d(${n.slice(0, col - 4)})`.padStart(col)).join('')}`;
    const line = (title, values) => {
        const deltas = values.slice(1).map(v => (v === null || values[0] === null || v === undefined || values[0] === undefined ? null : v - values[0]));
        return `${title.slice(0, label - 1).padEnd(label)}${values.map(v => fmt(v).padStart(col)).join('')}${deltas.map(v => fmt(v).padStart(col)).join('')}`;
    };
    console.log(`\n${result.config.example} ${result.config.params} | canvas ${result.device.canvas.join('x')} | ${result.device.adapter}`);
    console.log(`settled ${result.settle.settled} after ${(result.settle.settleMs / 1000).toFixed(1)} s | ${rounds} rounds x ${frames} frames, ${settleFrames} settle frames (>= ${settleMinMs} ms), passDetail ${result.config.passDetail}, unthrottled ${result.config.unthrottled}`);
    console.log(header);
    console.log(line('frame GPU ms (median)', sums.map(s => s.frameGpuMs)));
    console.log(line('frame GPU ms (p90)', sums.map(s => s.frameGpuP90Ms)));
    console.log(line('frame wall ms (median)', sums.map(s => s.wallMs)));
    names.forEach((n, i) => console.log(`  ${n} per round: ${sums[i].frameGpuMsPerRound.join(', ')}`));
    const order = [];
    for (const s of sums) for (const p of s.passOrder) if (!order.includes(p)) order.push(p);
    console.log('passes (median over frames that ran the pass; [% of frames per variant] when not every frame)');
    for (const p of order) {
        const pcts = sums.map(s => s.passes[p]?.presentPct ?? 0);
        const tag = pcts.some(v => v < 100) ? ` [${pcts.join('/')}%]` : '';
        console.log(line(`  ${p}${tag}`, sums.map(s => s.passes[p]?.median ?? null)));
    }
    console.log('counters (median)');
    const counterNames = [...new Set(sums.flatMap(s => Object.keys(s.counters)))];
    for (const c of counterNames) console.log(line(`  ${c}`, sums.map(s => s.counters[c] ?? null)));
    if (sums.some(s => s.shadow)) {
        console.log('shadow workload (totals over all rounds; per frame = over sampled frames)');
        const keys = [
            ['updates', 'pages scheduled'],
            ['updatesPerFrame', 'pages scheduled / frame'],
            ['rasterPages', 'pages admitted to raster'],
            ['rasterPagesPerFrame', 'pages admitted / frame'],
            ['rasterTriangles', 'triangles admitted'],
            ['rasterTrianglesPerFrame', 'triangles admitted / frame'],
            ['rasterDropped', 'raster readbacks dropped'],
            ['pageRasterMsPerMtri', 'PageRaster mean ms / Mtri'],
            ['pageIndicesMsPerMtri', 'PageIndices mean ms / Mtri']
        ];
        for (const [key, title] of keys) console.log(line(`  ${title}`, sums.map(s => s.shadow?.[key] ?? null)));
    }
    const bound = names.filter((n, i) => sums[i].wallMs !== null && sums[i].frameGpuMs && sums[i].wallMs > 1.5 * sums[i].frameGpuMs);
    if (bound.length) {
        console.log(`\nWARNING: wall time > 1.5x GPU time for ${bound.join(', ')}${result.config.unthrottled ? '' : ' (vsync-bound)'}: the GPU idles between ` +
            'frames and changes clocks between rounds, so GPU-time medians are unreliable' +
            `${result.config.unthrottled ? ' (CPU-bound even unthrottled; use more rounds).' : '. Rerun with --unthrottled.'}`);
    }
};

// ---------------------------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------------------------

/** @type {import('puppeteer').Browser|null} */
let browser = null;

const run = async () => {
    await ensureServer();
    if (outDir) fs.mkdirSync(outDir, { recursive: true });

    browser = await launch({
        // the settle wait and long samples are single page.evaluate calls: let them run until
        // their own limits (the overall --timeout bounds the run) instead of puppeteer's 180 s
        protocolTimeout: timeoutMs,
        ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: 'chrome' }),
        headless: false,
        defaultViewport: { width, height, deviceScaleFactor: 2 },
        args: [
            '--enable-unsafe-webgpu',
            '--enable-features=WebGPUDeveloperFeatures',
            '--ignore-gpu-blocklist',
            '--force-device-scale-factor=2',
            `--window-size=${width},${height + 120}`,
            // a throttled background tab would skew frame times
            '--disable-background-timer-throttling',
            '--disable-renderer-backgrounding',
            '--disable-backgrounding-occluded-windows',
            ...(unthrottled ? ['--disable-gpu-vsync', '--disable-frame-rate-limit'] : [])
        ]
    });
    const page = await browser.newPage();
    page.on('pageerror', err => console.error(`page error: ${err.message}`));
    let errors = 0;
    page.on('console', (message) => {
        if (message.type() === 'error' && errors++ < 20) console.error(`console error: ${message.text()}`);
    });

    console.log(`Opening ${url}`);
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => {
        const app = window.pc?.AppBase?.getApplication('application-canvas');
        return !!app && app.frame > 0 && !!app.root.findComponents('camera').length;
    }, { timeout: settleTimeoutMs, polling: 250 });

    const device = await page.evaluate(installHelpers, {
        counters,
        everyFrame: flags.get('every-frame') ? String(flags.get('every-frame')) : null,
        detail: !flags.get('no-detail')
    });
    console.log(`Canvas ${device.canvas.join('x')} at DPR ${device.dpr}, ${device.adapter}, atomic-vec2u-min-max ${device.supportsAtomicVec2uMinMax}`);

    const runJs = (body, isExpression = false) => page.evaluate((b, e) => {
        const ab = window.__ab;
        return ab.run(ab.compile(b, e));
    }, body, isExpression);

    if (flags.get('pose')) await runJs(String(flags.get('pose')));
    console.log('Waiting for streaming to settle...');
    const settle = await page.evaluate((t, q) => window.__ab.settle(t, q), settleTimeoutMs, quietMs);
    console.log(`Settled: ${settle.settled} after ${(settle.settleMs / 1000).toFixed(1)} s (playable at ${(settle.playableMs / 1000).toFixed(1)} s), ${settle.fetched} pages fetched, demand settled ${settle.demandSettled}`);
    if (flags.get('setup')) await runJs(String(flags.get('setup')));

    /** @type {Record<string, object[]>} */
    const samples = Object.fromEntries(variants.map(([name]) => [name, []]));
    for (let r = 0; r < rounds; r++) {
        for (let k = 0; k < variants.length; k++) {
            const [name, body] = variants[(r + k) % variants.length];
            await runJs(body); // eslint-disable-line no-await-in-loop
            await page.evaluate((n, ms) => window.__ab.frames(n, ms), settleFrames, settleMinMs); // eslint-disable-line no-await-in-loop
            // eslint-disable-next-line no-await-in-loop
            const sample = await page.evaluate((n, t) => window.__ab.sample(n, t), frames, Math.max(30000, frames * 200));
            samples[name].push(sample);
            const gpu = median(sample.reports.map(x => x.frameMs).filter(v => v !== null));
            console.log(`round ${r + 1} ${name}: ${sample.reports.length} reports, frame GPU median ${gpu?.toFixed(3) ?? 'n/a'} ms`);
            if (screenshots) {
                // eslint-disable-next-line no-await-in-loop
                await page.screenshot({ path: path.join(outDir, `${name}-r${r + 1}.png`) });
            }
        }
    }

    const result = {
        config: {
            example: exampleKey,
            url,
            params: query.toString(),
            rounds,
            frames,
            settleFrames,
            settleMinMs,
            passDetail: !flags.get('no-detail'),
            unthrottled,
            variants: Object.fromEntries(variants),
            counters: Object.fromEntries(counters),
            everyFrame: flags.get('every-frame') ?? null,
            pose: flags.get('pose') ?? null,
            setup: flags.get('setup') ?? null,
            date: new Date().toISOString()
        },
        device,
        settle,
        variants: Object.fromEntries(variants.map(([name]) => [name, summarise(samples[name])]))
    };
    const shadowLabel = await page.evaluate(() => window.__ab.shadowDemand()?.label ?? null);
    if (shadowLabel) result.shadowLabel = shadowLabel;

    printTable(result);
    console.log(`\nJSON ${JSON.stringify(result)}`);
    if (outDir) {
        fs.writeFileSync(path.join(outDir, 'results.json'), JSON.stringify(result, null, 2));
        console.log(`Wrote ${path.join(outDir, 'results.json')}`);
    }
};

const timer = setTimeout(() => {
    console.error('Timed out');
    browser?.close().finally(() => {
        stopServer();
        process.exit(1);
    });
}, timeoutMs);

const shutdown = () => {
    browser?.close().finally(() => {
        stopServer();
        process.exit(130);
    });
};
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

run().then(async () => {
    clearTimeout(timer);
    await browser?.close();
    stopServer();
}, async (err) => {
    clearTimeout(timer);
    console.error(err);
    await browser?.close().catch(() => {});
    stopServer();
    process.exitCode = 1;
});
