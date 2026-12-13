// Run from the repository root. See examples/assets/meshlets/README.md for the bake command.
import { writeFileSync } from 'node:fs';

import sharp from 'sharp';

import { waterLevel } from '../../src/examples/graphics/meshlet-waterpark/settings.mjs';

let seed = 712;
const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
};
const { sin, cos, PI } = Math;
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const mul = (a, k) => a.map(v => v * k);
const unit = a => mul(a, 1 / Math.hypot(...a));
const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x];
const up = [0, 1, 0];
const front = [0, 0, 1];

// Tileable layers of mineral deposits, water streaks and ceramic glaze.
const texture = (ceramic) => {
    const pixels = Buffer.alloc(512 * 512 * 3);
    const noise = Array.from({ length: 65536 }, random);
    const sample = (x, y, w, h) => {
        const get = (a, b) => noise[(a % w) + (b % h) * 256];
        const i = Math.floor(x *= w / 512);
        const j = Math.floor(y *= h / 512);
        x -= i;
        y -= j;
        return (get(i, j) * (1 - x) + get(i + 1, j) * x) * (1 - y) +
            (get(i, j + 1) * (1 - x) + get(i + 1, j + 1) * x) * y;
    };
    for (let y = 0; y < 512; y++) {
        for (let x = 0; x < 512; x++) {
            const tile = noise[(x >> 5) + (y >> 5) * 16];
            const streak = sample(x, y, 64, 4);
            const stain = Math.max(0, sample(x, y, 5, 6) + 0.55 * streak + 0.3 * sample(x, y, 32, 32) - 1.05);
            const edge = Math.min(x % 32, y % 32);
            const base = ceramic ? (edge < 2 ? 143 : 248 - tile * 28 + (edge === 2 ? 12 : 0)) : 238 - 16 * streak;
            const value = base - random() * (ceramic ? 9 : 22) - 130 * stain;
            for (let c = 0; c < 3; c++) {
                pixels[(y * 512 + x) * 3 + c] = Math.max(0, Math.min(255, value - (c === 1 ? 0 : stain * 20)));
            }
        }
    }
    return sharp(pixels, { raw: { width: 512, height: 512, channels: 3 } }).png().toBuffer();
};

// Bevel each glaze edge down to the grout. Small changes of slope across each fired
// tile break up the reflected windows. Water films collect in irregular patches.
function glazeMaps() {
    const size = 1024;
    const normal = Buffer.alloc(size * size * 3);
    const orm = Buffer.alloc(size * size * 3);
    const slopes = Array.from({ length: 512 }, () => (random() - 0.5) * 0.034);
    const bevel = t => [0.0, 0.31, 0.18, 0.06][t] ?? 0;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const i = (y * size + x) * 3;
            const a = (x + 62) % 64;
            const b = (y + 62) % 64;
            const edge = Math.min(a, b, 63 - a, 63 - b);
            const tileIndex = ((x + 62 >> 6) % 16 + ((y + 62 >> 6) % 16) * 16) * 2;
            const u = x * 2 * PI / size;
            const v = y * 2 * PI / size;
            const wet = Math.min(1, Math.max(0, 0.6 + 1.3 * sin(u * 2 + cos(v * 4)) +
                0.8 * cos(v * 3 + sin(u * 5)) + 0.19 * sin(u * 16 + v * 11) + 0.08 * sin(u * 65 - v * 37)));
            const dx = bevel(63 - a) - bevel(a) + slopes[tileIndex] + (a - 32) * 0.00038 + 0.003 * sin(v * 34 + u * 7);
            const dy = bevel(b) - bevel(63 - b) + slopes[tileIndex + 1] - (b - 32) * 0.00038 + 0.004 * sin(u * 24 + v * 15);
            normal[i] = Math.round(127.5 + dx * 127);
            normal[i + 1] = Math.round(127.5 + dy * 127);
            normal[i + 2] = Math.round(127.5 + Math.sqrt(1 - dx * dx - dy * dy) * 127);
            orm[i] = 255;
            orm[i + 1] = edge < 2 ? 188 : 68 - 52 * wet + 6 * random();
            orm[i + 2] = 0;
        }
    }
    return [normal, orm].map(bytes => sharp(bytes, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer());
}

const batches = [];
const material = (hex, textureIndex = 1, roughness = 0.75, metal = 0) => {
    const rgb = hex.match(/../g).map(v => (parseInt(v, 16) / 255) ** 2.2);
    const pbr = { baseColorFactor: [...rgb, 1], metallicFactor: metal, roughnessFactor: roughness };
    if (textureIndex !== null) pbr.baseColorTexture = { index: textureIndex };
    const batch = { pbr, positions: [], normals: [], coords: [], indices: [] };
    batches.push(batch);
    return batch;
};
const plaster = material('f5e3bd');
const tile = material('e3ece5', 0);
const aqua = material('4ea19c', 0);
const navy = material('124659', 0);
const steel = material('365157', 1, 0.45, 0.35);
const chrome = material('d5dfd7', null, 0.16, 0.88);
const coral = material('e56845', 1, 0.22);
const yellow = material('f1ba64', 1, 0.24);
const green = material('548243');
const black = material('152831', null);
const fluorescent = material('f1ffff', null);
const enamel = material('d5e8db', 1, 0.23);
const flume = material('55b9bb', 1, 0.2);

function quad(m, a, b, c, d, normals, uv) {
    const i = m.positions.length / 3;
    const u = sub(b, a);
    const v = sub(d, a);
    const n = unit(cross(u, v));
    m.positions.push(...a, ...b, ...c, ...d);
    m.normals.push(...(normals ?? [n, n, n, n]).flat());
    const size = m.pbr.baseColorTexture?.index === 0 ? 3.2 : 5;
    const w = Math.hypot(...u) / size;
    const h = Math.hypot(...v) / size;
    m.coords.push(...(uv ?? [0, h, w, h, w, 0, 0, 0]));
    m.indices.push(i, i + 1, i + 2, i, i + 2, i + 3);
}

function block(m, p, axes) {
    for (let i = 0; i < 3; i++) {
        for (const sign of [-1, 1]) {
            const u = mul(axes[(i + 1) % 3], sign);
            const v = axes[(i + 2) % 3];
            const a = add(p, mul(sub(mul(axes[i], sign), add(u, v)), 0.5));
            quad(m, a, add(a, u), add(add(a, u), v), add(a, v));
        }
    }
}
const box = (m, x, y, z, w, h, d) => block(m, [x, y, z], [[w, 0, 0], [0, h, 0], [0, 0, d]]);
function beam(m, a, b, w, d = w) {
    const v = sub(b, a);
    const u = unit(cross(v, Math.abs(unit(v)[1]) > 0.99 ? front : up));
    block(m, mul(add(a, b), 0.5), [mul(u, w), v, mul(unit(cross(u, v)), d)]);
}

// Sweep a circular profile along a path, keeping the flume lip level through bends.
function pipe(m, path, r, sides = 12, arc = PI, inside = false) {
    let prev;
    let prevNormals;
    let length = 0;
    for (let j = 0; j < path.length; j++) {
        const t = unit(sub(path[Math.min(j + 1, path.length - 1)], path[Math.max(0, j - 1)]));
        const x = unit(cross(Math.abs(t[1]) > 0.999 ? front : up, t));
        const y = cross(t, x);
        const ring = [];
        const normals = [];
        const next = length + (j ? Math.hypot(...sub(path[j], path[j - 1])) : 0);
        for (let i = 0; i <= sides; i++) {
            const angle = (2 * i / sides - 1) * arc * (inside ? -1 : 1);
            const n = add(mul(x, sin(angle)), mul(y, -cos(angle)));
            ring.push(add(path[j], mul(n, r)));
            normals.push(mul(n, inside ? -1 : 1));
            if (i && j) {
                const u = 2 * arc * r / sides / 3.2;
                quad(m, prev[i - 1], prev[i], ring[i], ring[i - 1],
                    [prevNormals[i - 1], prevNormals[i], normals[i], normals[i - 1]],
                    [(i - 1) * u, length / 3.2, i * u, length / 3.2, i * u, next / 3.2, (i - 1) * u, next / 3.2]);
            }
        }
        prev = ring;
        prevNormals = normals;
        length = next;
    }
}
const line = (m, a, b, r, sides) => pipe(m, [a, b], r, sides);
const curve = (count, fn) => Array.from({ length: count + 1 }, (_, i) => fn(i / count));

// Competition basin, drainage grates and lane guides.
box(tile, 0, -1.55, 0, 32, 0.3, 54);
for (let i = -3; i <= 3; i++) {
    box(navy, i * 2, -1.39, 0, 0.22, 0.03, 35);
    for (const s of [-1, 1]) box(navy, i * 2, -1.39, s * 17.5, 1.2, 0.03, 0.2);
}
for (const s of [-1, 1]) {
    box(tile, 12 * s, -0.55, 0, 8, 2, 54);
    box(tile, 0, -0.55, 23 * s, 16, 2, 8);
    box(aqua, 7.99 * s, 0.22, 0, 0.04, 0.44, 38);
    box(aqua, 0, 0.22, 18.99 * s, 16, 0.44, 0.04);
    box(tile, 8.15 * s, 0.47, 0, 0.56, 0.1, 38);
    box(tile, 0, 0.47, 19.15 * s, 17, 0.1, 0.56);
    box(steel, 8.58 * s, 0.45, 0, 0.23, 0.02, 38);
    for (let j = -189; j < 190; j++) box(chrome, 8.58 * s, 0.46, j / 10, 0.24, 0.02, 0.045);
    for (const z of [-13, 0, 13]) {
        for (const dz of [-0.32, 0.32]) {
            pipe(chrome, [[7.68 * s, -1, z + dz], ...curve(20, t => [s * (8.02 - 0.34 * cos(PI * t)), 1 + 0.42 * sin(PI * t), z + dz]), [s * 8.36, 0.46, z + dz]], 0.045);
        }
        for (let i = -3; i < 3; i++) box(chrome, s * 7.68, 0.28 * i, z, 0.12, 0.045, 0.65);
    }
    box(plaster, 16 * s, 6, 0, 0.4, 12, 54);
    box(plaster, 0, 6, 27 * s, 32, 12, 0.4);
    box(aqua, 15.76 * s, 2, 0, 0.12, 3.2, 54);
    box(aqua, 0, 2, 26.76 * s, 32, 3.2, 0.12);
    for (const x of [9.7, 15.3]) {
        line(steel, [x * s, 8, -27], [x * s, 8, 27], 0.16);
        line(coral, [x * s, 8.4, -27], [x * s, 8.4, 27], 0.1);
    }
    box(plaster, s * 12.8, 11.9, 0, 6.6, 0.4, 54);
    // Two storeys of repeating vaulted arcades.
    for (let z = -27; z <= 27; z += 6) {
        const x = s * 10.5;
        box(tile, x, 5.8, z, 1.4, 11.6, 1.3);
        box(aqua, x, 1.8, z, 1.48, 2.8, 1.38);
        box(navy, x, 0.7, z, 1.54, 0.5, 1.46);
        box(yellow, x, 3.25, z, 1.5, 0.1, 1.4);
        box(plaster, x, 4.42, z, 1.7, 0.22, 1.54);
        if (z === 27) continue;
        for (const base of [4.5, 9]) {
            for (let j = 0; j < 24; j++) {
                const point = (a, radius) => [x, base + sin(a) * radius, z + 3 + cos(a) * radius];
                const a = j * PI / 24;
                const b = (j + 1) * PI / 24;
                beam(plaster, point(a, 2.53), point(b, 2.53), 1.55, 0.44);
                beam(aqua, point(a, 2.32), point(b, 2.32), 1.59, 0.09);
            }
        }
        box(plaster, x, 7.25, z + 3, 1.6, 0.65, 6);
        box(steel, x, 7.55, z + 3, 1.65, 0.1, 6);
        box(navy, s * 15.65, 1.91, z + 3, 0.16, 2.92, 2);
        // Recessed twin fluorescent fittings, several dead tubes down the gallery.
        box(steel, s * 12.9, 6.36, z + 3, 0.38, 0.12, 3.3);
        for (const end of [1.5, 4.5]) line(steel, [s * 12.9, 6.4, z + end], [s * 12.9, 11.8, z + end], 0.019);
        for (const offset of [-0.09, 0.09]) {
            const tube = (z === -9 || z === 3 || (z === 15 && s < 0)) ? enamel : fluorescent;
            line(tube, [s * 12.9 + offset, 6.26, z + 1.42], [s * 12.9 + offset, 6.26, z + 4.58], 0.046);
        }
        box(black, s * 15.54, 1.81, z + 3, 0.08, 2.72, 1.72);
    }
}
box(plaster, 0, 11.9, 0, 3, 0.4, 54);
// Missing roof panels break up the light into separate shafts.
for (const s of [-1, 1]) {
    for (let z = -24; z <= 24; z += 6) {
        if ((s < 0 ? [-18, -6, 0, 6, 12] : [-12, 6, 18]).includes(z)) continue;
        box(plaster, 5.5 * s, 12, z, 8, 0.2, 6);
    }
}
for (let z = -27; z <= 27; z += 1.5) {
    box(steel, 0, 11.78, z, 20, 0.32, 0.13);
    if ((z + 27) % 6) continue;
    box(plaster, 0, 11.65, z, 21, 0.66, 0.5);
    box(steel, 0, 10.1, z, 21, 0.16, 0.18);
    for (let i = -7; i < 7; i++) {
        beam(steel, [i * 1.5, i % 2 ? 10.1 : 11.6, z], [(i + 1) * 1.5, i % 2 ? 11.6 : 10.1, z], 0.09);
    }
}
for (const x of [-6, -4, 4, 6]) box(steel, x, 11.9, 0, 0.11, 0.21, 54);

// Spiral flume. Closed fibreglass tube above, open runout below.
function slide(path, shell, lip, closed) {
    const arc = closed ? PI : 1.77;
    pipe(shell, path, 1.15, 48, arc);
    pipe(shell, path, 1.09, 48, arc, true);
    for (let j = 0; j < path.length; j += 8) {
        const p = path[j];
        const t = unit(sub(path[Math.min(j + 1, path.length - 1)], path[Math.max(j - 1, 0)]));
        const v = unit(cross(up, t));
        const w = cross(t, v);
        pipe(lip, curve(48, (k) => {
            const a = arc * (2 * k - 1);
            return add(p, add(mul(v, 1.12 * sin(a)), mul(w, -1.12 * cos(a))));
        }), j === path.length - 1 ? 0.115 : 0.067, 8);
        if (j % 32 === 0 && p[1] > 1.6 && !(closed && j === 32)) {
            line(steel, [p[0], -1.4, p[2]], add(p, [0, -1, 0]), 0.19, 24);
            for (const s of [-1, 1]) {
                beam(steel, add(p, [0, -1.58, 0]), add(add(p, mul(v, s * 0.94)), [0, -0.68, 0]), 0.13);
            }
        }
    }
    if (!closed) {
        for (const s of [-1, 1]) {
            pipe(lip, path.map((p, j) => {
                const t = unit(sub(path[Math.min(j + 1, path.length - 1)], path[Math.max(j - 1, 0)]));
                return add(p, add(mul(unit(cross(up, t)), s * 1.1), [0, 0.22, 0]));
            }), 0.085);
        }
    }
}
const helix = curve(128, t => [1 + 5.15 * cos(2 * PI * t) + 0.35, 8 - 5 * t, -5 + 5.5 * sin(2 * PI * t)]);
slide([...curve(32, t => [6.5, 9 - t, -17 + 12 * t]).slice(0, -1), ...helix], coral, yellow, true);
slide(curve(48, t => [6.5 - 4 * (1 - cos(PI * t)) / 2, 3 - 2.15 * t, -5 + 14 * t]), coral, yellow, false);
slide(curve(96, t => [-2 - 4 * (1 - cos(t * 2 * PI)) / 2, 6.4 - 5.65 * t, -17 + 23 * t]), flume, enamel, false);

function rail(a, b, n) {
    for (const y of [0.45, 1]) line(chrome, add(a, [0, y, 0]), add(b, [0, y, 0]), 0.036);
    for (const p of curve(n, k => add(a, mul(sub(b, a), k)))) line(chrome, p, add(p, up), 0.04);
}
for (const [x, y] of [[6.5, 7.84], [-2, 5.26]]) {
    box(plaster, x, y - 0.2, -19, 5, 0.4, 4);
    box(coral, x, y - 0.2, -16.98, 5.1, 0.24, 0.08);
    for (const s of [-1, 1]) {
        rail([x + 2.4 * s, y, -21], [x + 2.4 * s, y, -17], 5);
        for (const z of [-17.3, -20.6]) line(steel, [x + 2 * s, -1.4, z], [x + 2 * s, y, z], 0.17);
    }
    rail([x - 2.4, y, -21], [x + 2.4, y, -21], 7);
    for (let i = 0; i < 31; i++) box(steel, x - 2.3 + i * 0.24, y - i * (y - 0.45) / 31, -22, 0.26, 0.11, 2);
    for (const z of [-21, -23]) rail([x - 2.3, y, z], [x + 5, 0.45, z], 12);
}

// Sunburst and enamel lettering on the end wall.
const alphabet = {
    T: ['11111', '00100', '00100', '00100', '00100', '00100', '00100'],
    I: ['111', '010', '010', '010', '010', '010', '111'],
    D: ['11110', '10001', '10001', '10001', '10001', '10001', '11110'],
    A: ['01110', '10001', '10001', '11111', '10001', '10001', '10001'],
    L: ['10000', '10000', '10000', '10000', '10000', '10000', '11111']
};
let cursor = -8;
for (const letter of 'TIDAL') {
    const rows = alphabet[letter];
    const origin = cursor;
    rows.forEach((row, y) => {
        for (let x = 0; x < row.length; x++) {
            if (row[x] === '1') box(coral, origin + x * 0.6, 10 - y * 0.6, -26.55, 0.61, 0.61, 0.42);
        }
    });
    cursor += (rows[0].length + 1) * 0.6;
}
for (let i = 0; i < 3; i++) {
    pipe([aqua, yellow, coral][i], curve(160, t => [30 * t - 15, 4 + i * 0.46 + sin(t * 9 * PI) * 0.38, -26.75]), 0.19);
}

// Trailing plants taking over the gallery.
for (let i = 0; i < 72; i++) {
    const x = (random() > 0.5 ? 1 : -1) * 9.49;
    const z = random() * 50 - 25;
    const h = 0.4 + random() ** 2 * 3.9;
    for (let j = 0; j < 3; j++) {
        const offset = random() - 0.5;
        const path = curve(10, t => [x + 0.1 * sin(t * 8 + j), 7.6 - t * h * (1 - j * 0.16), z + offset + 0.18 * sin(t * 5)]);
        pipe(green, path, 0.012, 4);
        for (const p of path) {
            const a = random() * 2 * PI;
            const v = [sin(a) * 0.18, -random() * 0.24, cos(a) * 0.18];
            const w = [cos(a) * 0.09, 0, -sin(a) * 0.09];
            const mid = add(p, mul(v, 0.36));
            for (const s of [-1, 1]) quad(green, p, add(mid, mul(w, s)), add(p, v), sub(mid, mul(w, s)));
        }
    }
}
// Sagging strings of pool flags and the torn end of a second line.
for (const [z, height, drop, count] of [[9, 6.8, 1.25, 32], [-14, 9, 0.75, 32], [15, 5.7, 3.6, 5]]) {
    const point = t => [-9.9 + 19.8 * t, height - drop * sin(t * PI * 32 / count * (count === 5 ? 0.5 : 1)), z];
    pipe(steel, curve(48, k => point(k * count / 32)), 0.017, 6);
    for (let j = 0; j < count; j++) {
        if (j === 6 || j === 19 || j === 20 || j === 11) continue;
        const p = point((j + 0.5) / 32);
        const end = add(p, [0.06 * sin(j), -0.52, 0.18 * cos(j)]);
        const m = [coral, tile, aqua, yellow][j % 4];
        for (const s of [-1, 1]) {
            quad(m, point((j + 0.5 - s * 0.39) / 32), point((j + 0.5 + s * 0.39) / 32),
                add(end, [s * 0.015, 0, 0]), add(end, [-s * 0.015, 0, 0]));
        }
    }
}

// Lifeguard stand with a sun-bleached slatted seat.
for (const s of [-1, 1]) {
    const x = 9 + s * 0.39;
    for (const dir of [-1, 1]) {
        line(chrome, [x, 0.46, 6 + dir * 0.89], [x, 2.65, 6 + dir * 0.3], 0.05);
    }
    pipe(chrome, [[x, 2.55, 6.3], [x, 2.93, 6.3], [x, 2.93, 5.7], [x, 2.55, 5.7]], 0.044);
}
for (let i = 0; i < 7; i++) box(plaster, 9, 0.74 + i * 0.28, 6.82 - i * 0.077, 0.84, 0.075, 0.21);
box(coral, 9, 2.59, 6, 0.89, 0.14, 0.72);
for (let i = 0; i < 4; i++) box(coral, 9, 2.76 + i * 0.18, 5.67 - i * 0.04, 0.86, 0.15, 0.09);

// Tile fragments and leaves caught against the grates.
for (let i = 0; i < 560; i++) {
    const x = (random() < 0.5 ? -1 : 1) * (8.66 + random() ** 2 * 1.2);
    const z = random() * 36 - 18;
    const a = random() * PI;
    const size = 0.03 + random() * 0.15;
    block([green, tile, plaster, aqua][i % 4], [x, 0.47, z], [
        [cos(a) * size, 0, sin(a) * size], [0, 0.034, 0], [-sin(a) * 0.08, 0, cos(a) * 0.08]
    ]);
}
// Discarded life rings.
const ringHeight = waterLevel + 0.04;
for (const [x, y, z] of [[-4.7, ringHeight, 12.6], [-8.94, 0.58, 7], [0.4, ringHeight, 10.5], [0, ringHeight, -3]]) {
    for (let i = 0; i < 8; i++) {
        pipe(i % 2 ? coral : enamel, curve(10, t => [x + 0.52 * cos((i + t) * PI / 4), y, z + 0.52 * sin((i + t) * PI / 4)]), 0.155);
    }
}

// A single multi-primitive mesh keeps the bake independent of DCC exporters.
const chunks = [];
const bufferViews = [];
const accessors = [];
let offset = 0;
function append(bytes) {
    const index = bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength }) - 1;
    const padding = Buffer.alloc((4 - bytes.byteLength % 4) % 4);
    chunks.push(bytes, padding);
    offset += bytes.byteLength + padding.length;
    return index;
}
function accessor(values, stride) {
    const data = stride === 1 ? new Uint32Array(values) : new Float32Array(values);
    const min = Array(stride).fill(Infinity);
    const max = Array(stride).fill(-Infinity);
    data.forEach((v, i) => {
        min[i % stride] = Math.min(min[i % stride], v);
        max[i % stride] = Math.max(max[i % stride], v);
    });
    return accessors.push({
        bufferView: append(Buffer.from(data.buffer)),
        componentType: stride === 1 ? 5125 : 5126,
        count: values.length / stride,
        type: stride === 1 ? 'SCALAR' : `VEC${stride}`,
        min,
        max
    }) - 1;
}
const primitives = batches.map((m, i) => ({
    attributes: { POSITION: accessor(m.positions, 3), NORMAL: accessor(m.normals, 3), TEXCOORD_0: accessor(m.coords, 2) },
    indices: accessor(m.indices, 1),
    material: i
}));
const images = [];
for (const bytes of await Promise.all([texture(true), texture(false), ...glazeMaps()])) {
    images.push({ bufferView: append(bytes), mimeType: 'image/png' });
}
const json = JSON.stringify({
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives }],
    materials: batches.map((m) => {
        const surface = { pbrMetallicRoughness: m.pbr };
        if (m === coral || m === yellow || m === flume || m === enamel) surface.name = 'Ride';
        if (m.pbr.baseColorTexture?.index === 0) {
            surface.normalTexture = { index: 2 };
            m.pbr.metallicRoughnessTexture = { index: 3 };
            m.pbr.roughnessFactor = 1;
        }
        if (m === fluorescent) {
            surface.emissiveFactor = [0.65, 0.94, 1];
            surface.extensions = { KHR_materials_emissive_strength: { emissiveStrength: 18 } };
        }
        return surface;
    }),
    extensionsUsed: ['KHR_materials_emissive_strength'],
    textures: images.map((image, source) => ({ source })),
    images,
    buffers: [{ byteLength: offset }],
    bufferViews,
    accessors
});
const header = Buffer.from(json.padEnd(Math.ceil(json.length / 4) * 4));
const words = (...values) => Buffer.from(new Uint32Array(values).buffer);
writeFileSync(process.argv[2], Buffer.concat([
    words(0x46546c67, 2, header.length + offset + 28, header.length, 0x4e4f534a),
    header, words(offset, 0x004e4942), ...chunks
]));
