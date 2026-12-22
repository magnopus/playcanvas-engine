/**
 * A flat, named blob store - the storage backend of a {@link ByteCache}. Names are short ASCII
 * strings chosen by the cache; values are raw bytes. Every method is asynchronous and a failure
 * to find a name is reported as a null read, never a rejection.
 *
 * This base class stores nothing: every read misses and every write is discarded. Subclass it to
 * add a backend.
 *
 * @category Asset
 */
class ByteStore {
    /**
     * Prepares the store for use. Called once by the owning cache before any other method.
     *
     * @returns {Promise<void>} Resolves when the store is ready; rejects when it cannot be used.
     */
    open() {
        return Promise.resolve();
    }

    /**
     * Reads a value.
     *
     * @param {string} name - The value's name.
     * @returns {Promise<ArrayBuffer|null>} The bytes, or null when the name is not stored.
     */
    read(name) {
        return Promise.resolve(null);
    }

    /**
     * Writes a value, replacing any value already stored under the name.
     *
     * @param {string} name - The value's name.
     * @param {Uint8Array} data - The bytes. The store may keep a reference, or transfer the
     * buffer to a worker (detaching it), so the caller must not use them afterwards.
     * @returns {Promise<void>} Resolves when the value is stored.
     */
    write(name, data) {
        return Promise.resolve();
    }

    /**
     * Reads part of a value.
     *
     * @param {string} name - The value's name.
     * @param {number} offset - First byte.
     * @param {number} length - Byte count.
     * @returns {Promise<ArrayBuffer|null>} The bytes, or null when the name is not stored or holds
     * fewer than `offset + length` bytes. The base implementation reads the whole value; stores
     * that can read a range cheaply override it.
     */
    readRange(name, offset, length) {
        return this.read(name).then((data) => {
            return data && data.byteLength >= offset + length ? data.slice(offset, offset + length) : null;
        });
    }

    /**
     * Reads parts of several values into one buffer. The base implementation makes one
     * {@link ByteStore#readRange} call per part; a store with its own thread assembles them there.
     *
     * @param {{ name: string, offset: number, length: number }[]} parts - The parts, laid out one
     * after the other in the result.
     * @param {number} length - Total bytes of the parts.
     * @returns {Promise<ArrayBuffer|null>} The bytes, or null when any part is not stored.
     */
    async readParts(parts, length) {
        const reads = await Promise.all(parts.map(part => this.readRange(part.name, part.offset, part.length)));
        if (reads.length === 1) return reads[0];
        const out = new Uint8Array(length);
        let at = 0;
        for (const data of reads) {
            if (!data) return null;
            out.set(new Uint8Array(data), at);
            at += data.byteLength;
        }
        return out.buffer;
    }

    /**
     * Whether {@link ByteStore#fetchParts} is available.
     *
     * @type {boolean}
     */
    get canFetch() {
        return false;
    }

    /**
     * Downloads a byte range of a URL straight into the store, cut into equal parts of which the
     * last may be shorter, without the bytes passing through the calling thread. Only stores that
     * report {@link ByteStore#canFetch} implement it.
     *
     * @param {string} url - The absolute URL.
     * @param {object} options - What to fetch and where to store it.
     * @param {number} options.offset - First byte.
     * @param {number} options.partSize - Bytes per part.
     * @param {string[]} options.names - The name to store each part under, in order.
     * @param {string|null} [options.credentials] - Fetch credentials mode.
     * @returns {Promise<{ lengths: number[], size: number }>} The bytes stored per part (0 for one
     * past the end of the file) and the file's total size, or -1 when the server did not say.
     * Rejects when the request or a write fails; parts may have been stored by then.
     */
    fetchParts(url, options) {
        return Promise.reject(new Error('ByteStore: fetchParts is not supported'));
    }

    /**
     * Writes a very large value. The store should write it in steps that yield to the event loop
     * rather than copy it at once, and the value only counts as stored when the promise resolves.
     * The caller must leave `data` attached (not transfer its buffer) until then. The base
     * implementation copies the bytes and calls {@link ByteStore#write}.
     *
     * @param {string} name - The value's name.
     * @param {Uint8Array} data - The bytes.
     * @returns {Promise<void>} Resolves when the value is stored.
     */
    writeLarge(name, data) {
        return this.write(name, data.slice());
    }

    /**
     * Writes a very large value from a buffer the caller lends to the store, for a caller that
     * needs the bytes itself straight afterwards. The store may transfer the buffer (to a worker
     * that copies it there, sparing the main thread the copy), so the caller must use the buffer
     * `returned` resolves with in place of the one it passed. The base implementation hands the
     * same buffer back at once and writes it with {@link ByteStore#writeLarge}.
     *
     * @param {string} name - The value's name.
     * @param {ArrayBuffer} buffer - The bytes.
     * @returns {{ returned: Promise<ArrayBuffer>, stored: Promise<void> }} `returned` resolves with
     * the bytes for the caller, and rejects if the store lost them; `stored` resolves when the
     * value is stored.
     */
    writeLent(name, buffer) {
        return { returned: Promise.resolve(buffer), stored: this.writeLarge(name, new Uint8Array(buffer)) };
    }

    /**
     * Removes a value. Removing a name that is not stored is not an error.
     *
     * @param {string} name - The value's name.
     * @returns {Promise<void>} Resolves when the value is removed.
     */
    remove(name) {
        return Promise.resolve();
    }

    /**
     * Lists the names of every stored value.
     *
     * @returns {Promise<string[]>} The names.
     */
    list() {
        return Promise.resolve([]);
    }

    /**
     * Removes every stored value.
     *
     * @returns {Promise<void>} Resolves when the store is empty.
     */
    clear() {
        return Promise.resolve();
    }
}

export { ByteStore };
