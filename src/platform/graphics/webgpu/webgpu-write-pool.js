import { DebugHelper } from '../../../core/debug.js';

/**
 * @import { WebgpuGraphicsDevice } from './webgpu-graphics-device.js'
 * @import { StorageBuffer } from '../storage-buffer.js'
 */

/** Bytes per staging buffer. */
const BUFFER_BYTES = 4 * 1024 * 1024;

/** Most staging buffers kept; past them, writes go through the queue until one is free again. */
const MAX_BUFFERS = 16;

/**
 * Uploads many separate ranges a frame to storage buffers through pooled, mapped staging buffers:
 * the write counterpart of WebgpuReadbackPool.
 *
 * `GPUQueue.writeBuffer` passes its bytes through the browser's command stream to the GPU
 * process. A few megabytes a frame fill it, and the calling thread then blocks until the GPU
 * process has caught up, up to a whole frame each time. Bytes copied into a mapped buffer bypass
 * the stream. (UploadStream stages one range per submit; this gathers any number.)
 *
 * Writes take effect at {@link flush}, which submits them at once, ahead of the frame's own
 * commands. Owned by its consumer (not the device); call destroy() when done.
 *
 * @ignore
 */
class WebgpuWritePool {
    /** @type {WebgpuGraphicsDevice} */
    device;

    /** @type {GPUBuffer[]} - mapped, ready to fill. @private */
    _free = [];

    /** @type {number} - staging buffers in existence. @private */
    _count = 0;

    /** @type {{ buffer: GPUBuffer, bytes: Uint8Array, used: number, copies: any[] }|null} @private */
    _current = null;

    /** @type {{ buffer: GPUBuffer, bytes: Uint8Array, used: number, copies: any[] }[]} - filled since the last flush. @private */
    _filled = [];

    /** @type {GPUDevice|null} - the device the buffers belong to. @private */
    _wgpu = null;

    /** @private */
    _destroyed = false;

    /**
     * @param {WebgpuGraphicsDevice} device - The graphics device.
     */
    constructor(device) {
        this.device = device;
    }

    destroy() {
        this._destroyed = true;
        this._reset();
    }

    /**
     * Destroys every buffer that is not in flight; those are destroyed when their mapping settles.
     *
     * @private
     */
    _reset() {
        if (this._current) this._filled.push(this._current);
        for (const { buffer } of this._filled) buffer.destroy();
        for (const buffer of this._free) buffer.destroy();
        this._filled.length = 0;
        this._free.length = 0;
        this._current = null;
        this._count = 0;
    }

    /**
     * Copies a range into staging memory, to land in the target at the next {@link flush}. The
     * data may be reused as soon as this returns.
     *
     * @param {StorageBuffer} target - The buffer to write to.
     * @param {number} offset - Byte offset in it, a multiple of 4.
     * @param {ArrayBufferView} data - The bytes, a multiple of 4 of them.
     */
    write(target, offset, data) {
        const size = data.byteLength;
        const wgpu = this.device.wgpu;
        if (this._wgpu !== wgpu) {
            // a new device after a context loss
            this._reset();
            this._wgpu = wgpu;
        }
        if (this._current && this._current.used + size > BUFFER_BYTES) {
            this._filled.push(this._current);
            this._current = null;
        }
        if (!this._current && !(size <= BUFFER_BYTES && this._begin())) {
            // Every buffer is in flight. Staged writes were made first, so they go first.
            this.flush();
            target.write(offset, data);
            return;
        }
        const current = /** @type {NonNullable<typeof this._current>} */ (this._current);
        current.bytes.set(new Uint8Array(data.buffer, data.byteOffset, size), current.used);
        current.copies.push(target, offset, current.used, size);
        current.used += size;
    }

    /**
     * Starts filling a free staging buffer.
     *
     * @returns {boolean} False when none is free and no more may be created.
     * @private
     */
    _begin() {
        let buffer = this._free.pop();
        if (!buffer) {
            if (this._count >= MAX_BUFFERS) return false;
            this._count++;
            buffer = this.device.wgpu.createBuffer({
                size: BUFFER_BYTES,
                usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
                mappedAtCreation: true
            });
            DebugHelper.setLabel(buffer, 'WebgpuWritePool');
        }
        this._current = { buffer, bytes: new Uint8Array(buffer.getMappedRange()), used: 0, copies: [] };
        return true;
    }

    /**
     * Submits the writes made since the last flush. Queue writes already made land before them,
     * and everything submitted later sees them.
     */
    flush() {
        if (this._current) {
            this._filled.push(this._current);
            this._current = null;
        }
        const filled = this._filled;
        if (!filled.length) return;
        this._filled = [];
        const { device } = this;
        const wgpu = device.wgpu;
        const encoder = wgpu.createCommandEncoder();
        for (const { buffer, copies } of filled) {
            buffer.unmap();
            for (let i = 0; i < copies.length; i += 4) {
                encoder.copyBufferToBuffer(buffer, copies[i + 2], copies[i].impl.buffer, copies[i + 1], copies[i + 3]);
            }
        }
        wgpu.queue.submit([encoder.finish()]);
        for (const { buffer } of filled) {
            device.mapBufferAsync(buffer, GPUMapMode.WRITE).then((mapped) => {
                if (mapped && !this._destroyed && this._wgpu === wgpu) {
                    this._free.push(buffer);
                } else {
                    buffer.destroy();
                    if (this._wgpu === wgpu) this._count--;
                }
            });
        }
    }
}

export { WebgpuWritePool };
