import { Debug } from '../../../core/debug.js';
import {
    ADDRESS_REPEAT, BUFFERUSAGE_COPY_DST, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR,
    PIXELFORMAT_RGBA8, isCompressedPixelFormat, pixelFormatInfo
} from '../../../platform/graphics/constants.js';
import { StorageBuffer } from '../../../platform/graphics/storage-buffer.js';
import { Texture } from '../../../platform/graphics/texture.js';
import { TextureUtils } from '../../../platform/graphics/texture-utils.js';
import {
    MATERIAL_SLOT_ABSENT, MATERIAL_TEXTURE_SLOTS, MESHLET_TEX_NO_MINLOD, TEXEL_RATE_PER_MIP, TEX_RESIDENCY_U32S
} from '../constants.js';
import { transcodeKtx2 } from './meshlet-ktx2.js';
import { FETCH_PRIORITY_FINE } from '../streaming/meshlet-fetch-scheduler.js';
import { MeshletTextureSource } from './meshlet-texture-source.js';

/**
 * @import { GraphicsDevice } from '../../../platform/graphics/graphics-device.js'
 * @import { MeshletFetchOptions } from '../meshlet-world.js'
 * @import { MeshletFetchScheduler } from '../streaming/meshlet-fetch-scheduler.js'
 * @import { MeshletTranscodeFn } from './meshlet-ktx2.js'
 */

const MESHLET_TEX_FAMILIES = ['srgb', 'srgba', 'normal', 'linear'];
const FAMILY_SRGB = 0;
const FAMILY_NORMAL = 2;
const FAMILY_LINEAR = 3;
const FAMILY_IS_SRGB = [true, true, false, false];
// only srgba carries alpha: the opaque families transcode to the smaller opaque formats (BC1)
const FAMILY_HAS_ALPHA = [false, true, false, false];
const TAIL_MAX_SIZE = 256;
const MIN_MIP_SIZE = 4;
/** Largest fine-pool texture a family allocates, whatever the budget says (one GPU resource). */
const MAX_FINE_TEXTURE_BYTES = 1024 * 1024 * 1024;

const familyOfArray = (array) => {
    const prefix = String(array.name ?? '').split('_')[0];
    const index = MESHLET_TEX_FAMILIES.indexOf(prefix);
    if (index >= 0) return index;
    return array.type === 'normal' ? FAMILY_NORMAL : (array.type === 'srgb' ? FAMILY_SRGB : FAMILY_LINEAR);
};

const log2i = v => Math.round(Math.log2(v));

/**
 * Where a source texture array lands: its family, and the sizes that decide its place in the
 * family arrays.
 *
 * @param {object} array - The manifest's texture array.
 * @param {number} maxFineSize - Largest size the fine pool holds.
 * @returns {{ family: number, srcSize: number, tailTop: number, topSize: number }} The family;
 * the source size; the tail's top size; and the finest size the fine pool holds of it, where
 * the source-mip space the residency, marks and shader work in starts (mip 0 = topSize).
 */
const arrayLayout = (array, maxFineSize) => {
    const srcSize = Math.max(array.width ?? 1, array.height ?? 1);
    const tailTop = Math.min(srcSize >> array.tailMip, TAIL_MAX_SIZE);
    return {
        family: familyOfArray(array),
        srcSize,
        tailTop,
        topSize: Math.max(Math.min(srcSize, maxFineSize), tailTop)
    };
};

/**
 * Packs a texture's residency word0: slot layer (0xFFFF = none), family, its own fine/tail
 * boundary and its level offset inside the family arrays - see the class comment.
 *
 * @param {object} tex - The texture entry.
 * @param {number} slot - Fine slot layer, or MATERIAL_SLOT_ABSENT.
 * @returns {number} The packed word.
 */
const texResidencyWord0 = (tex, slot) => (slot & 0xFFFF) | (tex.family << 16) | ((tex.tailStart & 0x3F) << 18) | (tex.sizeBias << 24);

// processMarks bookkeeping and tunables
const MAX_SOURCE_MIPS = 32;   // fineMask is one bit per source mip; also the (texture, mip) key stride
// The network scheduler releases a request as soon as its bytes arrive. Bound the entire
// fetch -> Basis -> upload lifetime too. Leave room for parallel small requests, but only
// queue four 4K images' worth of work at once per world.
const MAX_FINE_REQUESTS = 16;
const MAX_FINE_PIXELS = 4 * 4096 * 4096;
const CHURN_THRESHOLD = 2;    // evictions per frame above which the fine pool is thrashing
const MIP_BIAS_ATTACK = 0.5;  // mips per frame the pressure bias rises while thrashing
const MIP_BIAS_DECAY = 0.05;  // mips per frame it relaxes once evictions stop - 10x slower, hysteresis
const MIP_BIAS_MAX = 8;       // 8 levels coarser than any top is already under every tail

/**
 * Streamed-texture state of a meshlet world.
 *
 * Two tiers per texture family (srgb / srgba / normal / linear - a family is one transcode
 * format):
 * - The always-resident tail: every texture gets one layer holding its manifest tail mips
 *   (<= 256 px). One HTTP range request per source array loads it; it is the terminal
 *   fallback, so no pinning is ever needed.
 * - The demand-streamed fine pool: one array per family whose layers are sized to the family's
 *   largest source resolution and hold only the mips above the tail. A texture smaller than a
 *   layer takes a square tile of one (a quarter per halving of its size, allocated as a
 *   quadtree per layer), so a 1024 px texture costs a sixteenth of a 4096 px layer, not all
 *   of it; the shader maps its UVs into the tile. The cull pass feeds
 *   back per-material texel rates (texelRateMarks); {@link processMarks} converts them to desired
 *   source mips, acquires LRU slots and fetches exactly the (layer, mip) byte ranges needed.
 *   VRAM is bounded by {@link poolBytes} - under pressure {@link mipBias} rises, pushing more
 *   textures under the tail top, which frees slots (same convergence as the geometry cut).
 *
 * Per-texture GPU state lives in the texResidency buffer, 3 u32 per flat texture index:
 * - word0: fineSlotLayer:16 (0xFFFF = tail-only) | familyIndex:2 | tailStart:6 | sizeBias:8
 *   (sizeBias = log2(familySlotSize / srcSize) - the level offset of a smaller texture
 *   inside its family arrays; tailStart = the texture's own fine/tail boundary in source
 *   mips, since its tail top may sit below the family's tail size)
 * - word1: minLod:16 (finest resident mip in source-mip space; 0x7FFF = nothing resident
 *   yet - the shader falls back to material factors) | tailLayer:16
 * - word2: tileX:16 | tileY:16, the texture's tile in its fine layer, in units of its own size
 *   (0 for a texture as large as the layer)
 *
 * The virtual mip chain the shader walks is [fine levels | tail levels]. A tile's mip m sits at
 * level m of its layer, so the fine levels need no offset; the tail levels apply the
 * sizeBias, so fine and tail sampling are seamless.
 *
 * @ignore
 */
class MeshletTextures {
    /** @type {Array<{ family: number, srcSize: number, topSize: number, array: object, layer: number, source: MeshletTextureSource, tailLayer: number, tailTop: number, tailStart: number, sizeBias: number, fineMask: number, slot: number }>} */
    textures = [];

    /**
     * Largest source size streamed into the fine pool. A family's slot is sized to its largest
     * texture, so one very large texture would make every slot that large and leave a budget
     * room for few of them; textures above this size stream their mips down to it and no
     * further. Defaults to 2048.
     *
     * @type {number}
     */
    maxFineSize = 2048;

    /**
     * Per family: tail + fine-pool state. size/levels describe the tail array; slotSize/
     * slotLevels the fine pool (slotLevels 0 = family has no above-tail mips).
     *
     * @type {Array<object>}
     */
    families = [];

    /** @type {StorageBuffer|null} */
    residencyBuffer = null;

    /**
     * Per (material row, slot) sampling descriptor, `vec4u(slotWord, residency word 0,
     * residency word 1, residency word 2)`, rebuilt from {@link residencyCpu} whenever residency changes. The
     * fragment shader reads its slot's descriptor in one load whose address it knows up front,
     * instead of the dependent chain material table -> texture index -> residency (each hop a
     * full memory round-trip before the texture fetch can even start). See
     * {@link setMaterialSlots}.
     *
     * @type {StorageBuffer|null}
     */
    slotDescBuffer = null;

    /** @type {Uint32Array|null} - slot words per (row, slot), the descriptors' source. */
    _slotWords = null;

    /** @type {Uint32Array|null} - CPU mirror of {@link slotDescBuffer}. */
    _slotDesc = null;

    /** @type {((family: number, tail: Texture, fine: Texture|null) => void)|null} */
    onFamilyTexturesReady = null;

    /**
     * Total texture VRAM budget in bytes - the always-resident tail arrays and the demand-
     * streamed fine slot pool, not the pool alone, since the tails are typically as large again.
     * The tails are sized by the asset and cannot be traded away, so they come off the top and
     * the fine pool gets what remains, split across families by demand.
     *
     * @type {number}
     */
    poolBytes = 96 * 1024 * 1024;

    /** @type {number} - bytes held by the resident tail arrays created so far. */
    tailBytes = 0;

    /** @type {number} - pressure output: added to every desired source mip (0 = no pressure). */
    mipBias = 0;

    // stats
    fineFetches = 0;

    fineEvictions = 0;

    /** @type {number} - fine mip fetches that failed. */
    fineFailures = 0;

    slotDenials = 0;

    wantedAboveTail = 0;

    /** @type {GraphicsDevice} */
    device;

    /** @type {MeshletTranscodeFn|null} - required before any texture can be uploaded. */
    transcode;

    /** @type {MeshletFetchScheduler|null} - null selects the page-wide default. */
    scheduler;

    /**
     * Per texture, residency word 0 then word 1 (see the class description): the CPU mirror of
     * {@link residencyBuffer}.
     *
     * @type {Uint32Array}
     */
    residencyCpu = new Uint32Array(0);

    /** @type {MeshletTextureSource[]} - one per registered resource. @private */
    _sources = [];

    /**
     * Per registered texture array: its manifest entry, source, flat index of its first layer,
     * owning manifest and whether its tail load finished.
     *
     * @type {Array<{ array: object, source: MeshletTextureSource, firstTexIndex: number, owner: object, tailDone: boolean }>}
     * @private
     */
    _arrays = [];

    /** @type {Int32Array|null} - per (material row, slot), the flat texture index or -1. @private */
    _rowTex = null;

    /** @type {Int16Array|null} - per (material row, slot), the tiling bias. @private */
    _rowTilingBias = null;

    /** @type {Int32Array|null} - (material row, texture index, tiling bias) per lightmap. @private */
    _lightmapSlots = null;

    /** @type {Set<number>} - fine fetches in flight, keyed texIndex * MAX_SOURCE_MIPS + mip. @private */
    _inFlight = new Set();

    /** @private */
    _finePixelsInFlight = 0;

    /** @type {number[][]} - Scratch request keys by level above the tail. @private */
    _fineCandidates = [];

    /** @type {Uint16Array|null} - per texture, this frame's desired texel rate. @private */
    _desiredTexelRate = null;

    /** @type {Set<number>} - eviction search scratch: regions holding a wanted texture. @private */
    _regionWanted = new Set();

    /** @type {Map<number, number>} - eviction search scratch: region -> latest use. @private */
    _regionLastUsed = new Map();

    /** @private */
    _warnedFineFailure = false;

    _dirty = false;

    _destroyed = false;

    /** @private */
    _noFinePoolWarned = false;

    /** @type {boolean} - finalize has run; resources added since are appended. */
    finalized = false;

    /** @type {number} - arrays whose tail load has started (the rest were appended and wait). @private */
    _tailsStarted = 0;

    /** @type {number} - arrays whose tail region has not finished loading (or failing). @private */
    _tailsPending = 0;

    /**
     * Every tail region requested so far has been fetched, transcoded and uploaded, or has
     * failed: the always-resident low-resolution mips are in place.
     *
     * @type {boolean}
     */
    get tailsLoaded() {
        return this._tailsPending === 0;
    }

    /**
     * Tail-loading state of one resource's textures.
     *
     * @param {object} textureManifest - The manifest the resource was registered with.
     * @returns {{ pending: number, totalBytes: number, loadedBytes: number }} Arrays whose tail
     * has not finished (or failed), and the tail regions' total and finished byte sizes.
     */
    tailStatus(textureManifest) {
        let pending = 0, totalBytes = 0, loadedBytes = 0;
        for (const entry of this._arrays) {
            if (entry.owner !== textureManifest) continue;
            const bytes = entry.array.tail?.byteLength ?? 0;
            totalBytes += bytes;
            if (entry.tailDone) {
                loadedBytes += bytes;
            } else {
                pending++;
            }
        }
        return { pending, totalBytes, loadedBytes };
    }

    /** @type {number} - textures with residency entries and family layers assigned. @private */
    _assigned = 0;

    _frame = 0;

    _lastEvictions = 0;

    /**
     * @param {GraphicsDevice} device - The device.
     * @param {MeshletTranscodeFn|null} [transcode] - The KTX2 transcoder (see
     * {@link transcodeKtx2}); required before any texture can be uploaded.
     * @param {MeshletFetchScheduler|null} [scheduler] - The scheduler container fetches go
     * through; null selects the page-wide default.
     */
    constructor(device, transcode = null, scheduler = null) {
        this.device = device;
        this.transcode = transcode;
        this.scheduler = scheduler;
    }

    /**
     * Registers a resource's texture manifest. Call during world finalize, in resource order -
     * the returned base is the world-global flat index of the resource's first texture (the
     * material-record slot words rebase by it).
     *
     * @param {object} textureManifest - The parsed MAG_texture_streaming manifest ({ arrays }).
     * @param {string} baseUrl - Directory the manifest's container URIs are relative to.
     * @param {MeshletFetchOptions|null} [fetchOptions] - How the containers are fetched (see
     * MeshletWorld#addStreamedResource).
     * @returns {number} The resource's texture base index.
     */
    addResource(textureManifest, baseUrl, fetchOptions = null) {
        const base = this.textures.length;
        const source = new MeshletTextureSource(baseUrl, fetchOptions, this.scheduler);
        this._sources.push(source);
        for (const array of textureManifest.arrays ?? []) {
            if (array.containerVersion !== 2) {
                Debug.warnOnce(`MeshletTextures: array '${array.name}' has an unsupported containerVersion (${array.containerVersion}) and is skipped.`);
                continue;
            }
            const { family, srcSize, tailTop, topSize } = arrayLayout(array, this.maxFineSize);
            // owner: the manifest identifies the resource across rebuilds (a carried texture
            // system keeps it), so per-resource tail progress survives a rebuild
            this._arrays.push({ array, source, firstTexIndex: this.textures.length, owner: textureManifest, tailDone: false });
            for (let layer = 0; layer < array.layers.length; layer++) {
                this.textures.push({
                    family,
                    srcSize,
                    topSize,
                    array,
                    layer,
                    source,
                    tailLayer: 0,
                    tailTop,
                    tailStart: log2i(topSize / tailTop), // source mip where the tail begins
                    sizeBias: 0,                         // level offset in family arrays (finalize)
                    fineMask: 0,                         // bit per source mip resident in the tile
                    slot: -1,                            // fine layer of its tile, or -1
                    tile: -1,                            // tile id (see _acquireTile), or -1
                    tileX: 0,                            // tile position, in units of its size
                    tileY: 0,
                    lastUsed: 0                          // frame it was last wanted above its tail
                });
            }
        }
        return base;
    }

    /** @type {number} - registered textures across resources. */
    get textureCount() {
        return this.textures.length;
    }

    /**
     * Provides the material-row - texture-slot map (rows x 4 flat texture indices, -1 =
     * absent), used to turn per-material feedback marks into per-texture demand, plus a
     * per-slot tiling bias: 16 * log2 of the slot's KHR_texture_transform scale, subtracted
     * from that slot's mark. The cull measures texel rate in mesh UV space, but a tiled
     * texture repeats across that span, so the sampler lands on coarser mips than the mark
     * suggests - without the correction the streamer fetches mips nothing samples.
     *
     * @param {Int32Array} rowTex - The map.
     * @param {Int16Array} [rowTilingBias] - Per-slot tiling bias, subtracted from that slot's mark.
     */
    setMaterialSlotMap(rowTex, rowTilingBias = null) {
        this._rowTex = rowTex;
        this._rowTilingBias = rowTilingBias;
    }

    /**
     * Registers per-instance lightmap references against material visibility feedback. Multiple
     * instances can share a material while sampling different atlases or atlas regions.
     *
     * @param {Int32Array} slots - Triples of material row, flat texture index and atlas tiling bias.
     */
    setLightmapSlotMap(slots) {
        this._lightmapSlots = slots;
    }

    /**
     * Builds the residency buffer and family placeholders, assigns tail layers and size
     * biases, and starts the async tail load. Call once after every resource is added.
     */
    finalize() {
        const device = this.device;

        const familyLayers = [0, 0, 0, 0];
        const familyTailSize = [0, 0, 0, 0];
        const familySlotSize = [0, 0, 0, 0];
        const familyFineTex = [0, 0, 0, 0];
        for (const tex of this.textures) {
            tex.tailLayer = familyLayers[tex.family]++;
            familyTailSize[tex.family] = Math.max(familyTailSize[tex.family], tex.tailTop);
            familySlotSize[tex.family] = Math.max(familySlotSize[tex.family], tex.topSize);
            if (tex.topSize > tex.tailTop) familyFineTex[tex.family]++;
        }

        for (let f = 0; f < MESHLET_TEX_FAMILIES.length; f++) {
            const tailSize = Math.max(familyTailSize[f], MIN_MIP_SIZE);
            const slotSize = Math.max(familySlotSize[f], tailSize);
            const placeholder = new Texture(device, {
                name: `MeshletTexPlaceholder-${MESHLET_TEX_FAMILIES[f]}`,
                width: 4,
                height: 4,
                arrayLength: 1,
                format: PIXELFORMAT_RGBA8,
                mipmaps: false,
                levels: [[new Uint8Array(64).fill(255)]]
            });
            this.families.push({
                tail: null,
                fine: null,
                placeholder,
                layerCount: familyLayers[f],
                fineDemandTex: familyFineTex[f],
                size: tailSize,
                levels: log2i(tailSize / MIN_MIP_SIZE) + 1,
                slotSize: slotSize,
                slotLevels: log2i(slotSize / tailSize), // fine levels above the tail top
                fineDemandLayers: 0,  // layers the fine-demanding textures fill, packed as tiles
                fineDemandTiled: 0,   // fine-demanding textures smaller than a layer
                slotCount: 0,         // fine layers
                free: [],             // per tile depth, the free tile ids (see _acquireTile)
                pendingFree: [],      // (tile id, depth) pairs released this frame
                holders: null,        // Set of the texture indices holding a tile
                noEvict: []           // per tile depth, the frame an eviction search last failed
            });
        }

        for (const tex of this.textures) {
            tex.sizeBias = log2i(this.families[tex.family].slotSize / tex.topSize);
            this._countFineDemand(tex);
        }

        // residency: everything starts "nothing resident" - the shader uses factors only
        this._rebuildResidency();
        this.finalized = true;
        this._loadTails();
    }

    /**
     * Whether a resource's textures can join this system after finalize without a cold
     * rebuild. The family arrays' size, level count and slot size are fixed at finalize, so a
     * texture whose tail top exceeds its family's tail size or whose source size exceeds the
     * family's slot size needs a fresh system; the layer counts can grow.
     *
     * @param {object} textureManifest - The resource's MAG_texture_streaming manifest.
     * @returns {boolean} True when {@link appendResource} can take it.
     */
    canAppend(textureManifest) {
        if (!this.finalized || this._destroyed) return false;
        for (const array of textureManifest.arrays ?? []) {
            if (array.containerVersion !== 2) continue;
            const { family, tailTop, topSize } = arrayLayout(array, this.maxFineSize);
            const fam = this.families[family];
            if (tailTop > fam.size || topSize > fam.slotSize) return false;
        }
        return true;
    }

    /**
     * Registers a resource's texture manifest after finalize - the retained system of a
     * previous world taking the resources a rebuild appended - assigning each new texture a
     * new layer of its family tail. Call {@link appendFinalize} once every appended resource is
     * registered. Requires {@link canAppend}.
     *
     * @param {object} textureManifest - The parsed MAG_texture_streaming manifest ({ arrays }).
     * @param {string} baseUrl - URL directory the manifest's container URIs are relative to.
     * @param {MeshletFetchOptions|null} [fetchOptions] - How the containers are fetched.
     * @returns {number} The flat texture index of the resource's first texture.
     */
    appendResource(textureManifest, baseUrl, fetchOptions = null) {
        Debug.assert(this.finalized, 'MeshletTextures: appendResource before finalize');
        const base = this.addResource(textureManifest, baseUrl, fetchOptions);
        for (let i = base; i < this.textures.length; i++) {
            const tex = this.textures[i];
            const fam = this.families[tex.family];
            tex.tailLayer = fam.layerCount++;
            tex.sizeBias = log2i(fam.slotSize / tex.topSize);
            if (tex.topSize > tex.tailTop) fam.fineDemandTex++;
            this._countFineDemand(tex);
        }
        return base;
    }

    /**
     * Completes a round of {@link appendResource}: extends the residency buffer, grows the tail
     * arrays that ran out of layers and starts the new tails loading. Everything already
     * resident stays resident.
     */
    appendFinalize() {
        if (this._destroyed || this._assigned === this.textures.length) return;
        this._rebuildResidency();
        for (let f = 0; f < this.families.length; f++) {
            const fam = this.families[f];
            if (fam.tail && fam.layerCount > fam.tail.arrayLength) this._growTail(f);
            // the fine pool was sized for the demand at its creation; the appended textures
            // raised it (a family created before their tails land sizes itself for them)
            if (fam.fine && this._fineSlotCount(fam) > fam.slotCount) this._growFine(f);
        }
        this._loadTails();
    }

    /**
     * (Re)creates the residency buffer for the current texture count, keeping the entries of
     * textures already assigned and initialising the rest to "nothing resident".
     *
     * @private
     */
    _rebuildResidency() {
        const count = this.textures.length;
        const residency = new Uint32Array(Math.max(count, 1) * TEX_RESIDENCY_U32S);
        residency.set(this.residencyCpu.subarray(0, Math.min(this.residencyCpu.length, residency.length)));
        for (let i = this._assigned; i < count; i++) {
            const tex = this.textures[i];
            residency[i * TEX_RESIDENCY_U32S] = texResidencyWord0(tex, MATERIAL_SLOT_ABSENT);
            residency[i * TEX_RESIDENCY_U32S + 1] = MESHLET_TEX_NO_MINLOD | (tex.tailLayer << 16);
            residency[i * TEX_RESIDENCY_U32S + 2] = 0;
        }
        this._assigned = count;
        this.residencyCpu = residency;
        this.residencyBuffer?.destroy();
        this.residencyBuffer = new StorageBuffer(this.device, residency.byteLength, BUFFERUSAGE_COPY_DST);
        this.residencyBuffer.write(0, residency);
        this._dirty = false;
        this._writeSlotDescs();
        this._desiredTexelRate = null;
    }

    /**
     * Replaces a family's tail array with one holding at least its current layer count (grown
     * geometrically so appends amortise), copying every existing layer across.
     *
     * @param {number} family - Family index.
     * @private
     */
    _growTail(family) {
        const info = this.families[family];
        const old = info.tail;
        const layers = Math.max(info.layerCount, Math.ceil(old.arrayLength * 1.5));
        const tail = this._createFamilyTexture(family, old.name, info.size, layers, old.format, true);
        this._copyLayers(old, tail, old.numLevels, info.size);
        this.tailBytes += tail.gpuSize - old.gpuSize;
        old.destroy();
        info.tail = tail;
        this.onFamilyTexturesReady?.(family, tail, info.fine);
    }

    /**
     * Creates one of a family's texture arrays.
     *
     * @param {number} family - Family index.
     * @param {string} name - The texture name.
     * @param {number} size - Width and height of its top level.
     * @param {number} layers - Array layers.
     * @param {number} format - Engine pixel format.
     * @param {boolean} tail - A tail array (sampled without anisotropy) rather than a fine pool.
     * @returns {Texture} The texture.
     * @private
     */
    _createFamilyTexture(family, name, size, layers, format, tail) {
        return new Texture(this.device, {
            name,
            width: size,
            height: size,
            arrayLength: layers,
            format,
            srgb: FAMILY_IS_SRGB[family],
            mipmaps: true,
            addressU: ADDRESS_REPEAT,
            addressV: ADDRESS_REPEAT,
            minFilter: FILTER_LINEAR_MIPMAP_LINEAR,
            magFilter: FILTER_LINEAR,
            ...(tail ? { anisotropy: 1 } : null)
        });
    }

    /**
     * Copies every layer of a family array's leading levels into its larger replacement, on a
     * command buffer submitted at once - ordered before any upload that follows, so a mip
     * landing right after the growth cannot be overwritten by the copy of its old content.
     *
     * @param {Texture} src - The array being replaced.
     * @param {Texture} dst - Its replacement, with at least as many layers.
     * @param {number} levels - Levels to copy.
     * @param {number} size - Size of level 0.
     * @private
     */
    _copyLayers(src, dst, levels, size) {
        const wgpu = this.device.wgpu;
        const encoder = wgpu.createCommandEncoder();
        // a block-compressed level smaller than a block (the 2x2 and 1x1 mips) is copied at its
        // physical, block-rounded size: the copy must cover whole blocks, and a 2-texel extent
        // fails validation and takes the entire command buffer with it
        const block = isCompressedPixelFormat(src.format) ? 4 : 1;
        for (let level = 0; level < levels; level++) {
            const levelSize = Math.ceil(Math.max(size >> level, 1) / block) * block;
            encoder.copyTextureToTexture(
                { texture: src.impl.gpuTexture, mipLevel: level, origin: [0, 0, 0] },
                { texture: dst.impl.gpuTexture, mipLevel: level, origin: [0, 0, 0] },
                { width: levelSize, height: levelSize, depthOrArrayLayers: src.arrayLength }
            );
        }
        wgpu.queue.submit([encoder.finish()]);
    }

    /**
     * Adds a texture's fine demand to its family's: the share of a fine layer its tile covers.
     *
     * @param {object} tex - The texture entry, with its sizeBias set.
     * @private
     */
    _countFineDemand(tex) {
        if (tex.topSize <= tex.tailTop) return;
        const fam = this.families[tex.family];
        fam.fineDemandLayers += 1 / (1 << (2 * tex.sizeBias));
        if (tex.sizeBias > 0) fam.fineDemandTiled++;
    }

    /**
     * Fine layers a family is entitled to right now: its demand-weighted share of the fine
     * pool bytes, never more layers than its fine-demanding textures fill when packed as tiles
     * (plus one, when some are tiles, for the fragmentation of mixed sizes), capped by the
     * largest array one GPU resource may be and by the device's array-layer limit. Re-derived
     * when the pool is created and whenever appended resources raise the demand.
     *
     * @param {object} info - The family.
     * @returns {number} The layer count, at least 1.
     * @private
     */
    _fineSlotCount(info) {
        const totalDemand = this.families.reduce((n, f) => n + f.fineDemandTex, 0);
        const share = this.finePoolBytes * (info.fineDemandTex / Math.max(totalDemand, 1));
        // tile and layer indices share a texture's 16-bit residency field with the 0xFFFF sentinel
        const maxLayers = Math.min(this.device.wgpu?.limits?.maxTextureArrayLayers ?? 256, 0xFFFF);
        const needed = Math.min(Math.ceil(info.fineDemandLayers - 1e-9) + (info.fineDemandTiled ? 1 : 0), info.fineDemandTex);
        return Math.max(Math.min(Math.floor(share / info.slotBytes), needed, Math.floor(MAX_FINE_TEXTURE_BYTES / info.slotBytes), maxLayers), 1);
    }

    /**
     * Sets up an empty fine pool's tile bookkeeping: every layer one free whole-layer tile.
     *
     * @param {object} info - The family.
     * @param {number} layers - Layers in the pool.
     * @private
     */
    _initFinePool(info, layers) {
        info.slotCount = layers;
        info.free = [new Set()];
        for (let l = 0; l < layers; l++) info.free[0].add(l);
        info.pendingFree = [];
        info.holders = new Set();
        info.noEvict = [];
    }

    /**
     * Regrows a family's fine pool to its current entitlement, keeping every resident tile:
     * the occupied layers are copied GPU-side into the larger array at the same layer index,
     * so texture residency words, in-flight fetches (they upload by layer and tile into
     * whatever `fine` is when they land) and the LRU state all carry over unchanged. Only the
     * new layers join the free tiles.
     *
     * @param {number} family - Family index.
     * @private
     */
    _growFine(family) {
        const info = this.families[family];
        const old = info.fine;
        const slotCount = this._fineSlotCount(info);
        if (!old || slotCount <= info.slotCount) return;
        const fine = this._createFamilyTexture(family, old.name, info.slotSize, slotCount, old.format, false);
        // only the above-tail levels are ever written
        this._copyLayers(old, fine, info.slotLevels, info.slotSize);

        const whole = this._freeTiles(info, 0);
        for (let l = info.slotCount; l < slotCount; l++) whole.add(l);
        info.slotCount = slotCount;
        old.destroy();
        info.fine = fine;
        this.onFamilyTexturesReady?.(family, info.tail, fine);
    }

    /**
     * The textures bound for a family right now - real arrays once the format is known,
     * placeholders before that.
     *
     * @param {number} family - Family index.
     * @returns {{ tail: Texture, fine: Texture }} The textures to bind.
     */
    familyTextures(family) {
        const info = this.families[family];
        return { tail: info.tail ?? info.placeholder, fine: info.fine ?? info.placeholder };
    }

    /**
     * Uploads the residency buffer when the CPU mirror changed. Call once per frame.
     */
    flush() {
        if (this._dirty && !this._destroyed) {
            this._dirty = false;
            this.residencyBuffer.write(0, this.residencyCpu);
            this._writeSlotDescs();
        }
    }

    /**
     * Captures the world's material slot words and builds {@link slotDescBuffer} from them.
     * Call once the material table is final and the residency buffer covers every texture.
     *
     * @param {Uint32Array} materialTable - The world's material table.
     * @param {number} rowCount - Material rows in the table.
     * @param {number} recordU32s - u32s per material record.
     * @param {number} slotWordsOffset - Offset of the slot words in a record, in u32s.
     */
    setMaterialSlots(materialTable, rowCount, recordU32s, slotWordsOffset) {
        const count = Math.max(rowCount, 1) * MATERIAL_TEXTURE_SLOTS;
        const words = new Uint32Array(count).fill(MATERIAL_SLOT_ABSENT);
        for (let row = 0; row < rowCount; row++) {
            for (let s = 0; s < MATERIAL_TEXTURE_SLOTS; s++) {
                words[row * MATERIAL_TEXTURE_SLOTS + s] = materialTable[row * recordU32s + slotWordsOffset + s];
            }
        }
        this._slotWords = words;
        this._slotDesc = new Uint32Array(count * 4);
        this.slotDescBuffer?.destroy();
        this.slotDescBuffer = new StorageBuffer(this.device, this._slotDesc.byteLength, BUFFERUSAGE_COPY_DST);
        this._writeSlotDescs();
    }

    /**
     * Refreshes the slot descriptors from the current residency and uploads them.
     *
     * @private
     */
    _writeSlotDescs() {
        const words = this._slotWords;
        if (!words || !this.slotDescBuffer) return;
        const desc = this._slotDesc;
        const residency = this.residencyCpu;
        const textureCount = residency.length / TEX_RESIDENCY_U32S;
        for (let i = 0; i < words.length; i++) {
            const word = words[i];
            const tex = word & 0xFFFF;
            const resident = tex !== MATERIAL_SLOT_ABSENT && tex < textureCount;
            desc[i * 4] = word;
            desc[i * 4 + 1] = resident ? residency[tex * TEX_RESIDENCY_U32S] : 0;
            desc[i * 4 + 2] = resident ? residency[tex * TEX_RESIDENCY_U32S + 1] : MESHLET_TEX_NO_MINLOD;
            desc[i * 4 + 3] = resident ? residency[tex * TEX_RESIDENCY_U32S + 2] : 0;
        }
        this.slotDescBuffer.write(0, desc);
    }

    /** @type {number} - fine layers in use across families, counting each tile as its share. */
    get slotsUsed() {
        let used = 0;
        for (const fam of this.families) {
            if (!fam.holders) continue;
            for (const texIndex of fam.holders) used += 1 / (1 << (2 * this.textures[texIndex].sizeBias));
        }
        return used;
    }

    /** @type {number} - total fine layers across families. */
    get slotsTotal() {
        return this.families.reduce((n, fam) => n + fam.slotCount, 0);
    }

    /**
     * Bytes the fine pool may use: the budget less the resident tails. Families are created as
     * their formats land, so a family created later sees the tails allocated before it - the
     * split converges as the asset loads and is re-derived on the next rebuild.
     *
     * @type {number}
     */
    get finePoolBytes() {
        return Math.max(this.poolBytes - this.tailBytes, 0);
    }

    /** @type {number} - total texture VRAM held: resident tails plus occupied fine slots. */
    get bytesUsed() {
        return this.tailBytes + this.poolBytesUsed;
    }

    /** @type {number} - bytes of the fine-slot budget currently held by occupied slots. */
    get poolBytesUsed() {
        let bytes = 0;
        for (const fam of this.families) {
            if (!fam.holders) continue;
            for (const texIndex of fam.holders) bytes += fam.slotBytes / (1 << (2 * this.textures[texIndex].sizeBias));
        }
        return bytes;
    }

    /**
     * Converts a frame's per-material texel-rate marks from the cull pass into per-texture
     * fine-mip demand: acquire slots, fetch missing (layer, mip) ranges, touch the LRU, release
     * slots whose demand fell back under the tail, and update the pressure bias.
     *
     * A mark is `TEXEL_RATE_PER_MIP * log2(screen pixels / mesh-space UV extent)` - how many
     * levels below a texture's top the sampler will land, in sixteenths. Worked example, a
     * 1024 px texture (log2 = 10) whose tail holds mips 2 and up (tailStart 2): a mark of 144
     * is 144 / 16 = 9 levels down, so the sampler wants mip 10 - 9 = 1, which is above the
     * tail - fetch mip 1 (and nothing finer). A mark of 96 wants mip 4, inside the tail - the
     * texture keeps no fine slot. Under pressure mipBias adds to the wanted mip, so a rising
     * bias pushes textures back under their tails and frees their slots.
     *
     * @param {Uint32Array} texelRateMarks - One mark per material row.
     */
    processMarks(texelRateMarks) {
        if (this._destroyed || !this._rowTex) return;
        this._frame++;

        // per-texture desired texel rate = max across the materials referencing it, with each
        // slot's texture-transform bias applied (tiled textures resolve coarser than the
        // pre-transform mark suggests)
        const desiredTexelRate = this._desiredTexelRate ??= new Uint16Array(this.textures.length);
        desiredTexelRate.fill(0);
        const rows = Math.min(texelRateMarks.length, this._rowTex.length / MATERIAL_TEXTURE_SLOTS);
        for (let row = 0; row < rows; row++) {
            const texelRate = texelRateMarks[row];
            if (!texelRate) continue;
            for (let s = 0; s < MATERIAL_TEXTURE_SLOTS; s++) {
                const texIndex = this._rowTex[row * MATERIAL_TEXTURE_SLOTS + s];
                if (texIndex < 0) continue;
                const slotTexelRate = Math.max(texelRate - (this._rowTilingBias ? this._rowTilingBias[row * MATERIAL_TEXTURE_SLOTS + s] : 0), 0);
                if (slotTexelRate > desiredTexelRate[texIndex]) desiredTexelRate[texIndex] = slotTexelRate;
            }
        }

        const lightmapSlots = this._lightmapSlots;
        if (lightmapSlots) {
            for (let offset = 0; offset < lightmapSlots.length; offset += 3) {
                const mark = texelRateMarks[lightmapSlots[offset]];
                if (!mark) continue;
                const textureIndex = lightmapSlots[offset + 1];
                const rate = Math.min(Math.max(mark - lightmapSlots[offset + 2], 0), 65535);
                desiredTexelRate[textureIndex] = Math.max(desiredTexelRate[textureIndex], rate);
            }
        }

        // recycle last frame's evictions now - the residency rewrite has been on the GPU for
        // a frame, so nothing samples the recycled slot's old content any more
        for (const fam of this.families) {
            const pending = fam.pendingFree;
            for (let k = 0; k < pending.length; k += 2) this._releaseTile(fam, pending[k], pending[k + 1]);
            pending.length = 0;
        }

        let wantedAboveTail = 0;
        let denials = 0;
        for (let i = 0; i < this.textures.length; i++) {
            const tex = this.textures[i];
            const texelRate = desiredTexelRate[i];
            const desiredMip = this._desiredMip(tex, texelRate);
            // seen this frame, has mips above its tail at all, and wants one of them
            const wantsFine = texelRate > 0 && tex.tailStart > 0 && desiredMip < tex.tailStart;
            if (!wantsFine) continue;
            wantedAboveTail++;
            const fam = this.families[tex.family];
            // no pool yet (or a budget of 0)
            if (!fam.fine) {
                denials++;
                continue;
            }

            if (tex.slot < 0) {
                const tile = this._acquireTile(fam, tex.sizeBias, desiredTexelRate);
                if (tile < 0) {
                    denials++;
                    continue;
                }
                this._assignTile(i, fam, tile);
            }
            tex.lastUsed = this._frame;

            // Rebuild the shortlist from current demand. Prioritize the first level above
            // every visible tail before spending the budget on full-resolution images.
            if (this._inFlight.size >= MAX_FINE_REQUESTS) continue;
            for (let m = tex.tailStart - 1; m >= desiredMip; m--) {
                const key = i * MAX_SOURCE_MIPS + m;
                if ((tex.fineMask & (1 << m)) || this._inFlight.has(key)) continue;
                const candidates = this._fineCandidates[tex.tailStart - 1 - m] ??= [];
                if (candidates.length >= MAX_FINE_REQUESTS) break;
                candidates.push(key);
            }
        }
        for (const candidates of this._fineCandidates) {
            if (!candidates) continue;
            for (const key of candidates) {
                if (this._inFlight.size >= MAX_FINE_REQUESTS) break;
                const index = Math.floor(key / MAX_SOURCE_MIPS);
                const mip = key % MAX_SOURCE_MIPS;
                const pixels = (this.textures[index].topSize >> mip) ** 2;
                // Allow a single oversized level to make progress even above the budget.
                if (this._finePixelsInFlight && this._finePixelsInFlight + pixels > MAX_FINE_PIXELS) continue;
                this._fetchFineMip(index, mip, key, pixels);
            }
            candidates.length = 0;
        }
        this.wantedAboveTail = wantedAboveTail;
        this.slotDenials = denials;

        // pressure: eviction churn means the hot set exceeds the pool and slots ping-pong -
        // bias mips coarser (fast) until the churn stops, then decay slowly (hysteresis).
        // Steady denials at full occupancy without churn are the expected saturated state:
        // the held slots keep full sharpness and the rest stay on their tails.
        const churn = this.fineEvictions - this._lastEvictions;
        this._lastEvictions = this.fineEvictions;
        if (churn > CHURN_THRESHOLD) {
            this.mipBias = Math.min(this.mipBias + MIP_BIAS_ATTACK, MIP_BIAS_MAX);
        } else if (churn === 0) {
            this.mipBias = Math.max(this.mipBias - MIP_BIAS_DECAY, 0);
        }
    }

    /**
     * The source mip a texture's sampler lands on for a texel rate, under the current pressure
     * bias: `log2(size) - texelRate / TEXEL_RATE_PER_MIP + mipBias`, floored and clamped at 0
     * (a mark asking for more texels than the texture has still means its top mip).
     *
     * @param {object} tex - The texture entry.
     * @param {number} texelRate - Its desired texel rate this frame.
     * @returns {number} The wanted source mip.
     * @private
     */
    _desiredMip(tex, texelRate) {
        return Math.max(Math.floor(log2i(tex.topSize) - texelRate / TEXEL_RATE_PER_MIP + this.mipBias), 0);
    }

    /**
     * The free tile set of a family at a tile depth, created on first use.
     *
     * @param {object} fam - The family.
     * @param {number} depth - Tile depth: 0 is a whole layer, each level down a quarter.
     * @returns {Set<number>} The free tile ids at that depth.
     * @private
     */
    _freeTiles(fam, depth) {
        while (fam.free.length <= depth) fam.free.push(new Set());
        return fam.free[depth];
    }

    /**
     * Takes a free tile at a depth, splitting the smallest free larger tile when none is free.
     * A tile id at depth d is `layer << 2d | quadrant path`, two bits per level from the
     * layer down, so a tile's parent is `id >> 2` and its children are `id << 2 | 0..3`.
     * Failing that, evicts the least recently wanted group of tiles that frees one (see
     * {@link _evictForTile}); the freed tile is handed out next frame, after the residency
     * rewrite reached the GPU, so this frame's requester is denied.
     *
     * @param {object} fam - The family.
     * @param {number} depth - The tile depth wanted (the texture's sizeBias).
     * @param {Uint16Array} desiredTexelRate - This frame's per-texture demand (protects hot tiles).
     * @returns {number} The tile id, or -1.
     * @private
     */
    _acquireTile(fam, depth, desiredTexelRate) {
        const free = fam.free;
        for (let d = Math.min(depth, free.length - 1); d >= 0; d--) {
            const tiles = free[d];
            if (!tiles.size) continue;
            let tile = tiles.values().next().value;
            tiles.delete(tile);
            // split down to the wanted size, keeping the first quadrant each time
            for (; d < depth; d++) {
                tile <<= 2;
                const quarters = this._freeTiles(fam, d + 1);
                quarters.add(tile | 1);
                quarters.add(tile | 2);
                quarters.add(tile | 3);
            }
            return tile;
        }
        this._evictForTile(fam, depth, desiredTexelRate);
        return -1;
    }

    /**
     * Evicts the holders of one tile-sized region so it frees for a request at `depth`: the
     * region is a tile at that depth (with every smaller holder inside it), or the larger tile
     * of a holder that contains one. Regions holding a texture wanted this frame are
     * protected; of the rest, the one whose most recent use is oldest goes. One search per
     * depth per frame is enough when it finds nothing - nothing frees until the next frame.
     *
     * @param {object} fam - The family.
     * @param {number} depth - The tile depth wanted.
     * @param {Uint16Array} desiredTexelRate - This frame's per-texture demand.
     * @private
     */
    _evictForTile(fam, depth, desiredTexelRate) {
        if (fam.noEvict[depth] === this._frame) return;
        const wanted = this._regionWanted;
        const lastUsed = this._regionLastUsed;
        wanted.clear();
        lastUsed.clear();
        for (const texIndex of fam.holders) {
            const key = this._regionKey(this.textures[texIndex], depth);
            if (desiredTexelRate[texIndex] > 0) wanted.add(key);
            lastUsed.set(key, Math.max(lastUsed.get(key) ?? 0, this.textures[texIndex].lastUsed));
        }
        let best = -1;
        let bestUsed = Infinity;
        for (const [key, used] of lastUsed) {
            if (!wanted.has(key) && used < bestUsed) {
                bestUsed = used;
                best = key;
            }
        }
        if (best < 0) {
            fam.noEvict[depth] = this._frame;
            return;
        }
        for (const texIndex of fam.holders) {
            if (this._regionKey(this.textures[texIndex], depth) === best) this._releaseHolder(fam, texIndex);
        }
        this.fineEvictions++;
    }

    /**
     * The region an eviction for a tile at `depth` would clear to free a holder's tile: its
     * ancestor at that depth, or its own tile when that is larger. Keyed with the region's
     * depth, as tile ids repeat across depths.
     *
     * @param {object} tex - The holding texture.
     * @param {number} depth - The tile depth wanted.
     * @returns {number} The region key.
     * @private
     */
    _regionKey(tex, depth) {
        const d = tex.sizeBias;
        return d >= depth ? (tex.tile >> (2 * (d - depth))) * 16 + depth : tex.tile * 16 + d;
    }

    /**
     * Points a texture at a tile it now holds.
     *
     * @param {number} texIndex - Flat texture index.
     * @param {object} fam - Its family.
     * @param {number} tile - The tile id, at the texture's depth (sizeBias).
     * @private
     */
    _assignTile(texIndex, fam, tile) {
        const tex = this.textures[texIndex];
        const depth = tex.sizeBias;
        let x = 0;
        let y = 0;
        for (let d = depth - 1; d >= 0; d--) {
            const quadrant = (tile >> (2 * d)) & 3;
            x = (x << 1) | (quadrant & 1);
            y = (y << 1) | (quadrant >> 1);
        }
        tex.tile = tile;
        tex.slot = tile >> (2 * depth);
        tex.tileX = x;
        tex.tileY = y;
        fam.holders.add(texIndex);
        const r = texIndex * TEX_RESIDENCY_U32S;
        this.residencyCpu[r] = texResidencyWord0(tex, tex.slot);
        this.residencyCpu[r + 2] = x | (y << 16);
        this._dirty = true;
    }

    /**
     * Takes a texture's tile away: its residency falls back to the tail, and the tile frees
     * next frame, after the residency rewrite reached the GPU - until then nothing may write
     * it, so it waits in pendingFree.
     *
     * @param {object} fam - The family.
     * @param {number} texIndex - The holding texture.
     * @private
     */
    _releaseHolder(fam, texIndex) {
        const tex = this.textures[texIndex];
        fam.pendingFree.push(tex.tile, tex.sizeBias);
        fam.holders.delete(texIndex);
        tex.slot = -1;
        tex.tile = -1;
        tex.fineMask = 0;
        const r = texIndex * TEX_RESIDENCY_U32S;
        this.residencyCpu[r] = texResidencyWord0(tex, MATERIAL_SLOT_ABSENT);
        this.residencyCpu[r + 2] = 0;
        const tailMin = this.residencyCpu[r + 1] & 0xFFFF;
        if (tailMin !== MESHLET_TEX_NO_MINLOD) {
            this.residencyCpu[r + 1] = (tex.tailStart & 0xFFFF) | (tex.tailLayer << 16);
        }
        this._dirty = true;
    }

    /**
     * Returns a tile to the free sets, merging it with its three siblings into their parent
     * while they are all free.
     *
     * @param {object} fam - The family.
     * @param {number} tile - The tile id.
     * @param {number} depth - Its depth.
     * @private
     */
    _releaseTile(fam, tile, depth) {
        while (depth > 0) {
            const tiles = this._freeTiles(fam, depth);
            const first = tile & ~3;
            let siblings = 0;
            for (let q = 0; q < 4; q++) {
                if ((first | q) !== tile && tiles.has(first | q)) siblings++;
            }
            if (siblings < 3) break;
            for (let q = 0; q < 4; q++) tiles.delete(first | q);
            tile = first >> 2;
            depth--;
        }
        this._freeTiles(fam, depth).add(tile);
    }

    /**
     * Fetches, transcodes and uploads one fine (texture, source mip) into the texture's fine
     * slot, then refines minLod when the resident chain grew contiguously finer.
     *
     * @param {number} texIndex - Flat texture index.
     * @param {number} sourceMip - Source-space mip to load.
     * @param {number} key - Unique texture and mip request key.
     * @param {number} pixels - Work reserved until the upload completes.
     * @private
     */
    _fetchFineMip(texIndex, sourceMip, key, pixels) {
        const tex = this.textures[texIndex];
        // source-mip m maps to manifest mip (m + array.tailMip - tailStart); with the packer's
        // absolute tail cap the two spaces coincide and this is just m
        const manifestMip = sourceMip + (tex.array.tailMip - tex.tailStart);
        const r = tex.array.mipRanges?.[tex.layer]?.[manifestMip];
        if (!r) return;
        this._inFlight.add(key);
        this._finePixelsInFlight += pixels;
        const fam = this.families[tex.family];
        const tile = tex.tile;
        // Allow two missed feedback samples for transient occlusion. A resident slot
        // alone does not imply demand, as cold tiles can stay allocated indefinitely.
        const stillWanted = () => !this._destroyed && tex.slot >= 0 && tex.tile === tile && this._frame - tex.lastUsed <= 2;
        tex.source.fetchRegion(tex.array.container.uri, r[0], r[1], FETCH_PRIORITY_FINE, stillWanted).then((bytes) => {
            if (!bytes || !stillWanted()) return null;
            return transcodeKtx2(this.transcode, this.device, bytes.slice(0), FAMILY_HAS_ALPHA[tex.family]);
        }).then((result) => {
            if (!result || !stillWanted() || !fam.fine) return;
            this._uploadTile(fam, tex, new Uint8Array(result.levels[0]), sourceMip);
            tex.fineMask |= 1 << sourceMip;
            this.fineFetches++;
            // minLod refines only contiguously from the tail downwards - a gap would make the
            // shader sample an unwritten level
            let minLod = tex.tailStart;
            while (minLod > 0 && (tex.fineMask & (1 << (minLod - 1)))) minLod--;
            const cur = this.residencyCpu[texIndex * TEX_RESIDENCY_U32S + 1] & 0xFFFF;
            if (cur !== MESHLET_TEX_NO_MINLOD && minLod < cur) {
                this.residencyCpu[texIndex * TEX_RESIDENCY_U32S + 1] = (minLod & 0xFFFF) | (tex.tailLayer << 16);
                this._dirty = true;
            }
        }).catch((err) => {
            // shipped in release builds: a texture stuck on its tail otherwise gives no clue why
            if (!this._warnedFineFailure) {
                this._warnedFineFailure = true;
                console.warn(`MeshletTextures: fine mip fetch failed (${tex.array.name} layer ${tex.layer} mip ${sourceMip}): ${err.message}`);
            }
            this.fineFailures++;
        }).finally(() => {
            this._inFlight.delete(key);
            this._finePixelsInFlight -= pixels;
        });
    }

    /**
     * Uploads one source mip into a texture's tile: mip m of a tile lies at level m of its
     * layer, offset by the tile position at that level's size. Fine mips are at least 8 px
     * (twice a tail top of at least 4), so a tile's origin stays on the 4x4 block grid.
     *
     * @param {object} fam - The family.
     * @param {object} tex - The texture entry, holding a tile.
     * @param {Uint8Array} data - The transcoded mip.
     * @param {number} mip - Its source mip.
     * @private
     */
    _uploadTile(fam, tex, data, mip) {
        if (tex.sizeBias === 0) {
            fam.fine.impl.uploadTypedArrayData(this.device, data, mip, tex.slot);
            return;
        }
        const size = Math.max(tex.topSize >> mip, 1);
        const info = pixelFormatInfo.get(fam.fine.format);
        const blocks = Math.ceil(size / 4);
        const extent = info.blockSize ? blocks * 4 : size;
        this.device.wgpu.queue.writeTexture(
            { texture: fam.fine.impl.gpuTexture, mipLevel: mip, origin: [tex.tileX * size, tex.tileY * size, tex.slot] },
            data,
            info.blockSize ?
                { offset: 0, bytesPerRow: info.blockSize * blocks, rowsPerImage: blocks } :
                { offset: 0, bytesPerRow: info.size * size, rowsPerImage: size },
            { width: extent, height: extent, depthOrArrayLayers: 1 }
        );
    }

    /**
     * @param {number} family - Family index.
     * @param {number} mipSize - A mip's pixel size.
     * @returns {number} The tail-array level holding that size.
     * @private
     */
    _tailLevel(family, mipSize) {
        return log2i(this.families[family].size) - log2i(mipSize);
    }

    /**
     * Creates a family's tail array and fine slot pool once its transcode format is known.
     * The fine pool's slot count comes from the byte budget, split across families by their
     * fine-texture demand.
     *
     * @param {number} family - Family index.
     * @param {number} format - Engine pixel format (linear id) from the first transcode.
     * @private
     */
    _createFamilyTextures(family, format) {
        const info = this.families[family];
        if (info.tail || this._destroyed) return;
        const name = MESHLET_TEX_FAMILIES[family];

        info.tail = this._createFamilyTexture(family, `MeshletTail-${name}`, info.size, Math.max(info.layerCount, 1), format, true);

        this.tailBytes += info.tail.gpuSize;

        if (info.slotLevels > 0 && info.fineDemandTex > 0 && this.finePoolBytes <= 0 && !this._noFinePoolWarned) {
            // a configuration problem the application must act on, so it ships in release builds
            this._noFinePoolWarned = true;
            console.warn(`MeshletTextures: the texture budget (${(this.poolBytes / 1048576).toFixed(0)} MB) is used up by the always-resident tails (${(this.tailBytes / 1048576).toFixed(0)} MB); no fine (high-resolution) mips will stream. Raise app.systems.meshlet.texturePoolBytes.`);
        }
        if (info.slotLevels > 0 && info.fineDemandTex > 0 && this.finePoolBytes > 0) {
            // bytes of one slot = its above-tail mip chain in the transcoded block format
            let slotBytes = 0;
            for (let l = 0; l < info.slotLevels; l++) {
                const size = info.slotSize >> l;
                slotBytes += TextureUtils.calcLevelGpuSize(size, size, 1, format);
            }
            info.slotBytes = slotBytes;
            this._initFinePool(info, this._fineSlotCount(info));

            info.fine = this._createFamilyTexture(family, `MeshletFine-${name}`, info.slotSize, info.slotCount, format, false);
        }

        this.onFamilyTexturesReady?.(family, info.tail, info.fine);
    }

    /**
     * Fetches every array's tail region, transcodes each (layer, mip) and uploads it into the
     * family tail array; a texture's residency entry goes live when all its mips landed.
     *
     * @private
     */
    _loadTails() {
        const from = this._tailsStarted;
        this._tailsStarted = this._arrays.length;
        for (let a = from; a < this._arrays.length; a++) {
            const entry = this._arrays[a];
            const { array, source, firstTexIndex } = entry;
            this._tailsPending++;
            /** @type {Promise<any>[]} */
            const layerJobs = [];
            source.fetchTail(array).then((tailBuffer) => {
                if (!tailBuffer || this._destroyed) return;
                const mipCount = array.layers[0].length;
                for (let layer = 0; layer < array.layers.length; layer++) {
                    const texIndex = firstTexIndex + layer;
                    const tex = this.textures[texIndex];
                    const jobs = [];
                    for (let mip = array.tailMip; mip < mipCount; mip++) {
                        const mipSize = Math.max(tex.srcSize >> mip, 1);
                        if (mipSize > TAIL_MAX_SIZE || mipSize < MIN_MIP_SIZE) continue;
                        const bytes = source.sliceMip(tailBuffer, array.tail.byteOffset, array, layer, mip);
                        if (!bytes) continue;
                        jobs.push(transcodeKtx2(this.transcode, this.device, bytes, FAMILY_HAS_ALPHA[tex.family]).then((result) => {
                            if (this._destroyed) return;
                            this._createFamilyTextures(tex.family, result.format);
                            const level = this._tailLevel(tex.family, mipSize);
                            this.families[tex.family].tail.impl.uploadTypedArrayData(this.device, new Uint8Array(result.levels[0]), level, tex.tailLayer);
                        }));
                    }
                    layerJobs.push(Promise.all(jobs).then(() => {
                        if (this._destroyed || jobs.length === 0) return;
                        // all tail mips resident: minLod = the tail's finest source mip
                        this.residencyCpu[texIndex * TEX_RESIDENCY_U32S + 1] = (tex.tailStart & 0xFFFF) | (tex.tailLayer << 16);
                        this._dirty = true;
                    }).catch((err) => {
                        Debug.warnOnce(`MeshletTextures: tail load failed for '${array.name}' layer ${layer}: ${err.message}`);
                    }));
                }
                return Promise.all(layerJobs);
            }).catch((err) => {
                Debug.warnOnce(`MeshletTextures: tail fetch failed for '${array.name}': ${err.message}`);
            }).finally(() => {
                entry.tailDone = true;
                this._tailsPending--;
            });
        }
    }

    destroy() {
        this._destroyed = true;
        this._sources.forEach(s => s.destroy());
        this._sources = [];
        this.families.forEach((f) => {
            f.tail?.destroy();
            f.fine?.destroy();
            f.placeholder.destroy();
        });
        this.families = [];
        this.residencyBuffer?.destroy();
        this.residencyBuffer = null;
        this.slotDescBuffer?.destroy();
        this.slotDescBuffer = null;
    }
}

export { MeshletTextures, MESHLET_TEX_FAMILIES };
