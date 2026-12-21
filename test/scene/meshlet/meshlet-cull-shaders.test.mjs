import { expect } from 'chai';

import { NullGraphicsDevice } from '../../../src/platform/graphics/null/null-graphics-device.js';
import {
    CULL_PARAMS_VEC4S, CUT_BUDGET, INDIRECT_DRAW_U32S, SHADOW_RASTER, MATERIAL_RECORD, MATERIAL_RECORD_U32S, MESHLET_BUCKET_COUNT,
    MESHLET_CELL_CULL_WORKGROUP, MESHLET_CELL_SIZE, MESHLET_COUNTER, MESHLET_COUNTER_CLEAR_U32S, MESHLET_CULL_SLICE,
    MESHLET_GPU, MESHLET_GPU_U32S, MESHLET_DISPATCH_WIDTH, MESHLET_INDEX_WRITE_WORKGROUP, MESHLET_LIST_WORKGROUP,
    MESHLET_SW_MAX_TRIANGLE_PIXELS, MESHLET_VISIBLE_CELLS_BASE, OBJECT_DATA, OBJECT_DATA_U32S, PRIMITIVE_DATA, RECORD_U32S, TEX_RESIDENCY_U32S
} from '../../../src/scene/meshlet/constants.js';
import { MeshletCullShaders } from '../../../src/scene/meshlet/meshlet-cull-shaders.js';
import * as commonWGSL from '../../../src/scene/meshlet/shaders/meshlet-cull-common-wgsl.js';
import * as cullWGSL from '../../../src/scene/meshlet/shaders/meshlet-cull-wgsl.js';
import * as cutWGSL from '../../../src/scene/meshlet/shaders/meshlet-cut-wgsl.js';
import * as pageWGSL from '../../../src/scene/meshlet/shaders/meshlet-page-wgsl.js';
import * as rootWGSL from '../../../src/scene/meshlet/shaders/meshlet-root-admit-wgsl.js';
import { MAX_SHADOW_REFRESHES, meshletShadowBoundsWGSL, meshletShadowProbeWGSL } from '../../../src/scene/meshlet/shaders/meshlet-shadow-probe-wgsl.js';
import * as rasterWGSL from '../../../src/scene/meshlet/shaders/meshlet-shadow-raster-wgsl.js';
import * as swRasterWGSL from '../../../src/scene/meshlet/shaders/meshlet-sw-raster-wgsl.js';
import { publishShadowScratchWGSL, publishShadowWGSL } from '../../../src/scene/meshlet/shaders/meshlet-virtual-shadow-wgsl.js';
import { jsdomSetup, jsdomTeardown } from '../../jsdom.mjs';

// The cull shaders cannot run headless, but their text is a contract with the JS that binds and
// reads the buffers they write. These tests check the interpolated layout, so a change to
// constants.js that the shaders silently disagree with fails here rather than as garbage geometry.
describe('meshlet cull shaders', function () {

    // every compute entry point, by export name
    const compute = Object.fromEntries([cullWGSL, cutWGSL, rootWGSL, rasterWGSL]
    .flatMap(module => Object.entries(module))
    .filter(([, text]) => typeof text === 'string' && text.includes('@compute')));

    // the shared snippets, with the entry point template instantiated
    const commonSnippets = Object.fromEntries(Object.entries(commonWGSL)
    .map(([name, snippet]) => [name, typeof snippet === 'function' ? snippet(64) : snippet]));

    const count = (text, re) => (text.match(re) ?? []).length;

    // the u32 indices a shader reads or writes in a buffer: `buffer[N]`, or `buffer[N + bucket]`
    // reported as the bucket block's last word
    const indices = (text, buffer) => Array.from(text.matchAll(new RegExp(`\\b${buffer}\\[(\\d+)u( \\+ bucket)?\\]`, 'g')))
    .map(([, index, bucket]) => Number(index) + (bucket ? MESHLET_BUCKET_COUNT - 1 : 0));

    it('interpolate every constant', function () {
        expect(Object.keys(compute)).to.include.members(['meshletCullWGSL', 'meshletCutQueueWGSL', 'meshletRootAdmitWGSL']);
        for (const [name, text] of Object.entries({ ...compute, ...commonSnippets })) {
            expect(text, name).to.not.match(/\$\{|undefined|NaN/);
        }
    });

    it('bind at most eight storage buffers per stage, the WebGPU guaranteed minimum', function () {
        // a storage binding past the adapter's limit disables the pipeline outright; two views of
        // one buffer count twice
        for (const [name, text] of Object.entries(compute)) {
            expect(count(text, /var<storage/g), name).to.be.at.most(8);
        }
    });

    it('meter the hybrid cull\'s hardware subset before occlusion, and demote only what the software raster draws', function () {
        const text = cullWGSL.meshletCullWGSL;
        const meter = text.indexOf(`counters[${MESHLET_COUNTER.HW_DEMAND_BASE}u + bucket]`);
        expect(meter, 'hardware demand counted').to.be.above(-1);
        // the whole cut in the frustum, not just the visible part
        expect(meter).to.be.below(text.indexOf('let visibleNow = hzbVisible'));
        // in the hybrid variant only: the hardware cull is unchanged
        const block = text.lastIndexOf('#ifdef MESHLET_SW_RASTER', meter);
        expect(text.indexOf('#endif', block)).to.be.above(meter);
        expect(text.indexOf('#else', block)).to.satisfy(i => i === -1 || i > meter);
        // counted by one dispatch per frame (the culler picks it), not by phase
        expect(text).to.include('!swSized && uniform.swCountDemand != 0u');
        // a demoted cluster cannot hold a triangle the software raster skips, off axis included
        expect(text).to.include(`swEligible && swScreenPx <= ${MESHLET_SW_MAX_TRIANGLE_PIXELS / 2}.0`);
        expect(text).to.include('let swSized = swFits && clusterPx <= uniform.swMaxPixels');
        expect(text).to.include('if (swFits) {');
        expect(text).to.include(`counters[${MESHLET_COUNTER.SW_DEMOTED}u]`);
        expect(cullWGSL.indexWriteWGSL).to.include(`counters[${MESHLET_COUNTER.DROPPED}u]`);
    });

    it('draw a phase\'s software resolves only when the phase has software clusters', function () {
        const text = swRasterWGSL.meshletSwRasterArgsWGSL;
        expect(text).to.include('uniform drawSlot : u32;');
        expect(text).to.include('var<storage, read_write> indirectDraw : array<u32>;');
        // one indexed full-screen triangle, one instance when the phase drew any cluster
        expect(text).to.include(`let base = uniform.drawSlot * ${INDIRECT_DRAW_U32S}u;`);
        expect(text).to.include('indirectDraw[base + 0u] = 3u;');
        expect(text).to.include('indirectDraw[base + 1u] = select(0u, 1u, count > start);');
        for (let i = 2; i < INDIRECT_DRAW_U32S; i++) expect(text).to.include(`indirectDraw[base + ${i}u] = 0u;`);
    });

    it('size each workgroup by the constant its dispatch is computed from', function () {
        const size = text => Number(/@workgroup_size\((\d+)/.exec(text)[1]);
        expect(size(cullWGSL.cellCullWGSL)).to.equal(MESHLET_CELL_CULL_WORKGROUP);
        expect(size(cullWGSL.meshletCullWGSL)).to.equal(MESHLET_CULL_SLICE);
        expect(size(cullWGSL.indexWriteWGSL)).to.equal(MESHLET_INDEX_WRITE_WORKGROUP);
        expect(size(rootWGSL.meshletRootClassifyWGSL), 'one lane per instance of a cell').to.equal(MESHLET_CELL_SIZE);
        for (const name of ['meshletCutQueueWGSL', 'meshletCutEmitWGSL', 'meshletRootScatterWGSL', 'meshletRootAdmitWGSL']) {
            expect(size(compute[name]), name).to.equal(MESHLET_LIST_WORKGROUP);
        }
        // the GPU-sized list dispatches round up by the same workgroup
        const listGroups = `+ ${MESHLET_LIST_WORKGROUP - 1}u) / ${MESHLET_LIST_WORKGROUP}u`;
        expect(cutWGSL.meshletCutQueueArgsWGSL).to.include(listGroups);
        expect(rootWGSL.meshletRootBandArgsWGSL).to.include(listGroups);
    });

    it('lay out every 2D dispatch grid through the shared helpers', function () {
        // the grid's width lives only in the two shared snippets, so a writer and its reader agree
        const width = new RegExp(`\\b${MESHLET_DISPATCH_WIDTH}u`);
        expect(commonWGSL.meshletDispatchGroupWGSL).to.match(width);
        expect(commonWGSL.meshletDispatchArgsWGSL).to.match(width);
        for (const [name, text] of Object.entries(compute)) {
            const own = text.split(commonWGSL.meshletDispatchGroupWGSL).join('').split(commonWGSL.meshletDispatchArgsWGSL).join('');
            expect(own, name).to.not.match(width);
            if (/indirectDispatch\[/.test(own)) {
                expect(own, `${name} writes its args through meshletWriteDispatch`).to.not.match(/indirectDispatch\[base/);
            }
        }
    });

    it('stay within the parameter rows the culler uploads', function () {
        for (const [name, text] of Object.entries({ ...compute, ...commonSnippets })) {
            for (const row of indices(text, 'cullParams')) {
                expect(row, name).to.be.below(CULL_PARAMS_VEC4S);
            }
        }
    });

    it('charge the cut budget in the counter words its enum names', function () {
        const used = new Set();
        for (const text of Object.values(compute)) {
            for (const index of indices(text, 'counters')) used.add(index);
        }
        // a per-bucket index reads as its last bucket's word
        expect(used).to.include.members([CUT_BUDGET.INDICES_BASE + MESHLET_BUCKET_COUNT - 1, CUT_BUDGET.RECORDS, CUT_BUDGET.REJECTED_RECORDS, CUT_BUDGET.QUEUE]);
        for (const text of Object.values(compute)) expect(text).to.not.include('cutBudget');
    });

    it('keep the per-frame counters inside the cleared block and the cell list after it', function () {
        for (const [name, text] of Object.entries({ ...compute, ...commonSnippets })) {
            for (const index of indices(text, 'counters')) {
                expect(index, name).to.be.below(MESHLET_COUNTER_CLEAR_U32S);
            }
        }
        expect(MESHLET_VISIBLE_CELLS_BASE).to.be.at.least(MESHLET_COUNTER_CLEAR_U32S);
        expect(Math.max(...Object.values(MESHLET_COUNTER))).to.be.below(MESHLET_COUNTER_CLEAR_U32S);
    });

    it('append phase 2 after phase 1, snapshotting where it starts instead of resetting', function () {
        const text = cullWGSL.resetPhase2WGSL;
        // stores only the snapshot words: records, cursors and committed ends carry on
        const stored = Array.from(text.matchAll(/atomicStore\(&counters\[(\d+)u/g)).map(([, i]) => Number(i));
        expect(stored.sort((a, b) => a - b)).to.deep.equal([MESHLET_COUNTER.PHASE1_RECORDS, MESHLET_COUNTER.PHASE1_COMMITTED_BASE]);
        expect(text).to.include(`counters[${MESHLET_COUNTER.PHASE1_COMMITTED_BASE}u + b], atomicLoad(&counters[${MESHLET_COUNTER.COMMITTED_BASE}u + b])`);
        expect(text).to.include(`b < ${MESHLET_BUCKET_COUNT}u`);
        // finalize draws each bucket from its phase-1 end, and counts only the phase's records
        const finalize = cullWGSL.finalizeArgsWGSL;
        expect(finalize).to.include(`counters[${MESHLET_COUNTER.PHASE1_COMMITTED_BASE}u + bucket]`);
        expect(finalize).to.include('indirectDraw[base + 2u] = bucketBase + start;');
        expect(finalize).to.include(`counters[${MESHLET_COUNTER.PHASE1_RECORDS}u]`);
        // the index write covers the phase's own records, from the snapshot
        expect(cullWGSL.indexWriteWGSL).to.include(`counters[${MESHLET_COUNTER.PHASE1_RECORDS}u]`);
        expect(cullWGSL.indexWriteWGSL).to.include('let recordIndex = phaseFirstRecord() +');
        // the snapshot words are part of the per-frame clear, so phase 1 and single-phase views read zero
        expect(MESHLET_COUNTER.PHASE1_COMMITTED_BASE + MESHLET_BUCKET_COUNT).to.be.at.most(MESHLET_COUNTER_CLEAR_U32S);
    });

    it('declare one index capacity per bucket wherever indices are reserved', function () {
        for (const name of ['meshletCullWGSL', 'meshletCutQueueWGSL', 'meshletRootAdmitWGSL']) {
            expect(count(compute[name], /uniform indexCapacity\d : u32;/g), name).to.equal(MESHLET_BUCKET_COUNT);
        }
        // finalize writes one draw per bucket, with the whole cut's record demand
        expect(count(cullWGSL.finalizeArgsWGSL, /writeDraw\(uniform\.drawSlot\d/g)).to.equal(MESHLET_BUCKET_COUNT);
        expect(indices(cullWGSL.finalizeArgsWGSL, 'counters')).to.include.members([CUT_BUDGET.RECORDS, CUT_BUDGET.REJECTED_RECORDS]);
    });

    it('charge and record demand before checking capacity, and claim only what fits', function () {
        const order = (text, ...anchors) => {
            const at = anchors.map(a => text.indexOf(a));
            at.forEach((i, k) => expect(i, anchors[k]).to.be.at.least(0));
            expect(at, anchors.join(' < ')).to.deep.equal([...at].sort((a, b) => a - b));
        };
        // an overflowing frame still reports its whole demand, so the CPU grows the buffers to it
        order(cutWGSL.meshletCutQueueWGSL, `counters[${MESHLET_COUNTER.DEMAND_BASE}u + bucket], indexNeed`, '> uniform.recordCapacity');
        order(rootWGSL.meshletRootAdmitWGSL, `counters[${MESHLET_COUNTER.DEMAND_BASE}u + bucket], indices`, 'if (!fits)', 'atomicOr(&claimBits');
        order(rootWGSL.meshletRootAdmitWGSL, 'if (!fits)', `counters[${MESHLET_COUNTER.CUT_QUEUE_END}u], queueNeed`);
        // the cull reserves a record before the indices it then draws
        order(cullWGSL.meshletCullWGSL, 'recordIndex >= uniform.recordCapacity', `counters[${MESHLET_COUNTER.CURSOR_BASE}u + bucket]`);
    });

    it('encode drawn indices the way the vertex stages decode them', function () {
        expect(cullWGSL.indexWriteWGSL).to.include('(recordIndex << 8u) | localVert');
        expect(pageWGSL.meshletDecodeDrawIndexWGSL).to.include('vec2u(index >> 8u, index & 0xFFu)');
        // a mirrored instance reverses each triangle's winding in place
        const sourceCorners = Array.from({ length: 6 }, (_, corner) => corner - corner % 3 + (3 - corner % 3) % 3);
        expect(sourceCorners).to.deep.equal([0, 2, 1, 3, 5, 4]);
        expect(cullWGSL.indexWriteWGSL).to.include('select(corner, corner - triangleCorner + (3u - triangleCorner) % 3u, mirrored)');
    });

    // WGSL std layout rules: scalars align 4, vec2 8, vec3/vec4/mat 16; an array's alignment
    // is its element's, its size the padded element size times the count; a struct is padded
    // to its largest alignment. The typed views must land every field exactly where the CPU
    // enums say the flat buffers put it.
    const wgslLayout = (fields) => {
        const scalar = { u32: [4, 4], f32: [4, 4], vec2u: [8, 8], vec3f: [16, 12], vec4f: [16, 16], mat4x4f: [16, 64] };
        const typeOf = (type) => {
            const array = /^array<(\w+), (\d+)>$/.exec(type);
            if (!array) return scalar[type];
            const [align, size] = scalar[array[1]];
            return [align, Math.ceil(size / align) * align * Number(array[2])];
        };
        const offsets = {};
        let offset = 0;
        let structAlign = 1;
        for (const [name, type] of fields) {
            const [align, size] = typeOf(type);
            offset = Math.ceil(offset / align) * align;
            offsets[name] = offset;
            offset += size;
            structAlign = Math.max(structAlign, align);
        }
        return { offsets, size: Math.ceil(offset / structAlign) * structAlign };
    };
    const enumName = field => field.replace(/([A-Z])/g, '_$1').toUpperCase();
    const expectLayout = (fields, enums, wordsPerRecord) => {
        const { offsets, size } = wgslLayout(fields);
        expect(size, 'record stride').to.equal(wordsPerRecord * 4);
        for (const [field] of fields) {
            const key = enumName(field);
            if (!(key in enums)) continue;   // reserved / padding fields have no enum
            expect(offsets[field] / 4, `${field} -> ${key}`).to.equal(enums[key]);
        }
    };

    it('lay the typed struct views out exactly as the CPU-side enums describe the flat buffers', function () {
        expectLayout(pageWGSL.MESHLET_OBJECT_STRUCT, OBJECT_DATA, OBJECT_DATA_U32S);
        expectLayout(pageWGSL.MESHLET_PRIMITIVE_STRUCT, PRIMITIVE_DATA, OBJECT_DATA_U32S);
        // meshlet records are read as words: every field has an accessor, inside the record
        for (const [key, word] of Object.entries(MESHLET_GPU)) {
            expect(pageWGSL.meshletRecordPoolWGSL, `${key} has an accessor`).to.include(`, ${word}u)`);
            expect(word, key).to.be.below(MESHLET_GPU_U32S);
        }
        expectLayout(pageWGSL.MESHLET_MATERIAL_STRUCT, MATERIAL_RECORD, MATERIAL_RECORD_U32S);
        expect(wgslLayout(pageWGSL.MESHLET_RECORD_STRUCT).size).to.equal(RECORD_U32S * 4);
        expect(wgslLayout(pageWGSL.MESHLET_TEX_RESIDENCY_STRUCT).size).to.equal(TEX_RESIDENCY_U32S * 4);
        // every enum field is covered by a struct field (nothing addressable only from the CPU)
        for (const [fields, enums] of [[pageWGSL.MESHLET_OBJECT_STRUCT, OBJECT_DATA], [pageWGSL.MESHLET_PRIMITIVE_STRUCT, PRIMITIVE_DATA]]) {
            const covered = new Set(fields.map(([f]) => enumName(f)));
            Object.keys(enums).forEach(k => expect(covered.has(k), `${k} has a struct field`).to.equal(true));
        }
    });

    it('read each primitive field from the instance-struct word its enum names', function () {
        // meshletPrimitiveData reinterprets a primitive row through the instance struct: map each
        // assignment's source back to a word of the row
        const accessor = pageWGSL.meshletObjectDataWGSL;
        const component = { x: 0, y: 1, z: 2, w: 3, xyz: 0 };
        const wordsRow = Number(/let words = bitcast<vec4u>\(row\.matrixRows\[(\d)\]\);/.exec(accessor)[1]);
        const sourceWord = (source) => {
            let m = /^row\.matrixRows\[(\d)\](?:\.(\w+))?$/.exec(source);
            if (m) return Number(m[1]) * 4 + (m[2] ? component[m[2]] : 0);
            m = /^words\.(\w)$/.exec(source);
            if (m) return wordsRow * 4 + component[m[1]];
            if (source === 'row.primitive') return OBJECT_DATA.PRIMITIVE;
            throw new Error(`unrecognised source ${source}`);
        };
        const assigned = Object.fromEntries(Array.from(accessor.matchAll(/primitive\.(\w+) = ([^;]+);/g), ([, field, source]) => [enumName(field), sourceWord(source)]));
        expect(Object.keys(assigned)).to.have.members(Object.keys(PRIMITIVE_DATA));
        for (const [key, word] of Object.entries(PRIMITIVE_DATA)) {
            expect(assigned[key], key).to.equal(word);
        }
    });

    it('unpack the texture residency word as its field table documents', function () {
        // the documented packing, low bits first, drives the accessors' shifts and masks
        const [, , comment] = pageWGSL.MESHLET_TEX_RESIDENCY_STRUCT[0];
        const fields = Array.from(comment.matchAll(/(\w+):(\d+)/g), ([, name, bits]) => [name, Number(bits)]);
        expect(fields.reduce((sum, [, bits]) => sum + bits, 0)).to.equal(32);
        const accessors = { fineSlotLayer: 'meshletTexSlotLayer', family: 'meshletTexFamily', tailStart: 'meshletTexTailStart', sizeBias: 'meshletTexSizeBias' };
        let shift = 0;
        for (const [name, bits] of fields) {
            const fn = new RegExp(`fn ${accessors[name]}\\(r : MeshletTexResidency\\) -> u32 \\{ return ([^;]+); \\}`).exec(pageWGSL.meshletStructsWGSL)[1];
            const m = /^\(?r\.slotFamilyBias(?: >> (\d+)u\))?(?: & 0x([0-9A-F]+)u)?$/.exec(fn);
            expect(m, `${accessors[name]}: ${fn}`).to.not.equal(null);
            expect(Number(m[1] ?? 0), `${name} shift`).to.equal(shift);
            const mask = m[2] ? parseInt(m[2], 16) : 2 ** (32 - shift) - 1;
            expect(mask, `${name} mask`).to.equal(2 ** bits - 1);
            shift += bits;
        }
    });

    describe('MeshletCullShaders', function () {

        let device;

        beforeEach(function () {
            jsdomSetup();
            device = new NullGraphicsDevice(document.createElement('canvas'));
            device.supportsCompute = true;
        });

        afterEach(function () {
            device.destroy();
            device = null;
            jsdomTeardown();
        });

        it('writes tile masks only on the raster paths and clears stale masks before early exits', function () {
            for (const bounds of ['', meshletShadowBoundsWGSL]) {
                const set = new MeshletCullShaders(device, meshletShadowProbeWGSL, bounds, rasterWGSL.shadowMaskWGSL);
                const code = set.meshletCull.definition.cshader;
                expect(count(code, /var<storage/g)).to.be.at.most(8);
                expect(code).to.include('shadowMasks[selectedIndex] = vec2u(0u)');
                expect(code.indexOf('shadowMasks[selectedIndex] = vec2u(0u)')).to.be.below(code.indexOf('let coneCutoff'));
                expect(code).to.include('shadowMasks[selectedIndex] = hits');
                expect(code.includes('boundsTouchTile')).to.equal(!!bounds);
                expect(set.sphereReference).to.equal(null);
                expect(set.cutEmit.definition.cshader).to.include('slot + emitted > uniform.recordCapacity');
                set.destroy();
            }
        });

        it('rasterize virtual shadow pages in compute into one cleared u32 block per scheduled page', function () {
            const { shadowComputeRasterWGSL: raster, shadowScratchClearWGSL: clear, shadowCheckScratchWGSL: check } = rasterWGSL;
            const texels = SHADOW_RASTER.TILE * SHADOW_RASTER.TILE;
            expect(rasterWGSL.SHADOW_PAGE_TEXELS).to.equal(texels);
            // the empty value is the bits of depth 1.0, the hardware path's depth clear
            const one = new Uint32Array(new Float32Array([1]).buffer)[0];
            expect(clear).to.include(`shadowScratch[id.y * ${texels}u + id.x] = ${one}u`);
            // nearest wins, both sides, the hardware draw's offset and its depth clip
            expect(raster).to.include('atomicMin(&shadowScratch[rowBase + u32(x)], bits)');
            expect(raster).to.include('meshletClusterError(mref) * objectData[instance].maxScale * length(uniform.shadowZ.xyz)');
            expect(raster).to.include('if (z < 0.0 || z > 1.0) { continue; }');
            expect(raster).not.to.include('cullBack');
            // the page's block, addressed with the hardware atlas's rows (row 0 is the +up edge)
            expect(raster).to.include(`let pageBase = record.bucket * ${texels}u`);
            expect(raster).to.include('vec2f(ndc.x + 1.0, 1.0 - ndc.y)');
            // workgroup memory within the WebGPU guaranteed 16 KiB
            const words = [...raster.matchAll(/var<workgroup> \w+: array<(\w+), (\d+)>/g)]
            .reduce((sum, [, type, n]) => sum + Number(n) * (type === 'vec2f' ? 2 : 1), 0);
            expect(words * 4).to.be.below(16384);
            expect(check).to.include('if (tile >= uniform.shadowCount) { return; }');
            // the publish pass reads the same block of batch page i, or the hardware atlas
            expect(publishShadowScratchWGSL).to.include(`shadowScratch[i * ${texels}u + gid.y * ${SHADOW_RASTER.TILE}u + gid.x]`);
            expect(publishShadowWGSL).to.include('textureLoad(shadowDepth');
            expect(publishShadowWGSL).not.to.include('shadowScratch');
            // the compute raster has no index arena: more records fit, and its default triangle
            // budget keeps the hardware's per-batch work
            expect(SHADOW_RASTER.COMPUTE_MAX_COPIES).to.be.above(SHADOW_RASTER.MAX_COPIES);
            expect(SHADOW_RASTER.COMPUTE_MAX_TRIANGLES).to.equal(SHADOW_RASTER.MAX_TRIANGLES);
            expect(MAX_SHADOW_REFRESHES).to.be.at.most(SHADOW_RASTER.GRID * SHADOW_RASTER.GRID);
        });

        it('compiles every compute shader once and releases them with the placeholder HZB', function () {
            const set = new MeshletCullShaders(device);
            const names = ['cellCull', 'cutQueue', 'cutQueueArgs', 'cutEmit', 'rootClassify', 'rootBandArgs', 'rootScatter',
                'rootAdmit', 'dispatchArgs', 'meshletCull', 'finalizeArgs', 'indexWrite', 'resetPhase2'];
            for (const name of names) {
                expect(set[name], name).to.exist;
                expect(set[name].definition.cshader, `${name} is a compute shader`).to.be.a('string');
            }
            expect(set.dummyHzb.width).to.equal(1);
            set.destroy();
            for (const name of [...names, 'dummyHzb']) {
                expect(set[name], name).to.equal(null);
            }
        });
    });
});
