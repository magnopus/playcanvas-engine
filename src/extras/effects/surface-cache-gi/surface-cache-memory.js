/**
 * Hands out ranges of a buffer. What is freed is used again, the smallest hole a range fits first.
 *
 * @ignore
 */
class SurfaceCacheMemory {
    /** The end of the last range in use. */
    end = 0;

    /** The total size of the ranges in use. */
    used = 0;

    /** The holes before the end, in order. @type {{ offset: number, size: number }[]} @private */
    _holes = [];

    /**
     * Forgets all ranges.
     */
    clear() {
        this.end = 0;
        this.used = 0;
        this._holes.length = 0;
    }

    /**
     * @param {number} size - The size of the range.
     * @returns {number} The offset of a range in a hole, or -1 when it fits none.
     */
    reuse(size) {
        const { _holes: holes } = this;
        let best = -1;
        for (let i = 0; i < holes.length; i++) {
            if (holes[i].size >= size && (best < 0 || holes[i].size < holes[best].size)) best = i;
        }
        if (best < 0) return -1;

        const hole = holes[best];
        const { offset } = hole;
        hole.offset += size;
        hole.size -= size;
        if (hole.size === 0) holes.splice(best, 1);
        this.used += size;
        return offset;
    }

    /**
     * @param {number} size - The size of a range.
     * @returns {boolean} Whether it fits a hole.
     */
    fits(size) {
        return this._holes.some(hole => hole.size >= size);
    }

    /**
     * @param {number} size - The size of the range.
     * @returns {number} The offset of a range behind all others.
     */
    append(size) {
        const offset = this.end;
        this.end += size;
        this.used += size;
        return offset;
    }

    /**
     * @param {number} offset - The offset of a range in use.
     * @param {number} size - Its size.
     */
    free(offset, size) {
        const { _holes: holes } = this;
        this.used -= size;

        // the first hole behind it
        let index = 0;
        for (let end = holes.length; index < end;) {
            const middle = (index + end) >> 1;
            if (holes[middle].offset < offset) index = middle + 1;
            else end = middle;
        }

        // merge it with those next to it
        const hole = { offset, size };
        const next = holes[index];
        const previous = holes[index - 1];
        if (next && next.offset === offset + size) {
            hole.size += next.size;
            holes.splice(index, 1);
        }
        if (previous && previous.offset + previous.size === offset) {
            hole.offset = previous.offset;
            hole.size += previous.size;
            holes.splice(--index, 1);
        }
        if (hole.offset + hole.size === this.end) {
            this.end = hole.offset;
        } else {
            holes.splice(index, 0, hole);
        }
    }
}

export { SurfaceCacheMemory };
