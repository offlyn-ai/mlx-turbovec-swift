import Foundation

/// Stable-ID wrapper around `TurboQuantIndex`.
///
/// Maps external `UInt64` IDs to internal positional slots. Supports O(1) removal
/// by ID and allowlist-filtered search — the kernel skips disallowed vectors
/// at block granularity rather than post-filtering.
///
/// Equivalent to FAISS's `IndexIDMap2`: hash-table backed, O(1) delete.
///
/// - Note: This type is not thread-safe. Wrap in an actor or use external
///   synchronization when accessing from multiple threads.
public final class IdMapIndex {
    internal let inner: TurboQuantIndex
    internal var idToSlot: [UInt64: Int] = [:]
    internal var slotToId: [UInt64] = []

    /// Vector dimensionality.
    public var dim: Int? { inner.dim }

    /// Number of vectors in the index.
    public var count: Int { inner.count }

    /// Quantization bit width.
    public var bitWidth: BitWidth { inner.bitWidth }

    /// Create a new ID-mapped index.
    /// - Parameters:
    ///   - dim: Vector dimension. If nil, inferred from first `addWithIds`.
    ///   - bitWidth: Quantization depth. Default `.four`.
    public init(dim: Int? = nil, bitWidth: BitWidth = .four) {
        self.inner = TurboQuantIndex(dim: dim, bitWidth: bitWidth)
    }

    /// Internal init for deserialization.
    internal init(inner: TurboQuantIndex, slotToId: [UInt64]) {
        self.inner = inner
        self.slotToId = slotToId
        self.idToSlot = Dictionary(uniqueKeysWithValues:
            slotToId.enumerated().map { ($1, $0) }
        )
    }

    /// Add vectors with associated external IDs.
    /// - Parameters:
    ///   - vectors: Array of vectors.
    ///   - ids: External IDs, one per vector. Must be unique within the batch and the index.
    public func addWithIds(_ vectors: [[Float]], ids: [UInt64]) throws {
        guard vectors.count == ids.count else {
            throw TurboVecError.dimensionMismatch(expected: vectors.count, got: ids.count)
        }

        for id in ids {
            guard idToSlot[id] == nil else { throw TurboVecError.duplicateId(id) }
        }
        guard Set(ids).count == ids.count else {
            throw TurboVecError.duplicateId(0)
        }

        let startSlot = inner.count
        try inner.add(vectors)

        for (offset, id) in ids.enumerated() {
            let slot = startSlot + offset
            idToSlot[id] = slot
            slotToId.append(id)
        }
    }

    /// Search for nearest neighbors, returning external IDs.
    /// - Parameters:
    ///   - query: Query vector.
    ///   - k: Number of results.
    ///   - allowlist: Optional array of external IDs to restrict results to.
    /// - Returns: Top-k results sorted by descending score.
    public func search(query: [Float], k: Int, allowlist: [UInt64]? = nil) throws -> [IdSearchHit] {
        let mask: [Bool]?
        if let allowlist = allowlist {
            guard !allowlist.isEmpty else { throw TurboVecError.emptyInput }
            var m = [Bool](repeating: false, count: inner.count)
            for id in allowlist {
                if let slot = idToSlot[id] { m[slot] = true }
            }
            mask = m
        } else {
            mask = nil
        }

        return try inner.search(query: query, k: k, mask: mask).map { hit in
            IdSearchHit(id: slotToId[hit.index], score: hit.score)
        }
    }

    /// Remove a vector by external ID. O(1).
    /// - Returns: `true` if the ID existed and was removed.
    @discardableResult
    public func remove(_ id: UInt64) -> Bool {
        guard let slot = idToSlot[id] else { return false }

        let movedFrom = inner.swapRemove(at: slot)
        idToSlot.removeValue(forKey: id)

        if slot < slotToId.count - 1 {
            let movedId = slotToId[movedFrom]
            slotToId[slot] = movedId
            idToSlot[movedId] = slot
        }
        slotToId.removeLast()
        return true
    }

    /// Check if an external ID is present.
    public func contains(_ id: UInt64) -> Bool {
        idToSlot[id] != nil
    }

    /// Eagerly prepare internal structures.
    public func prepare() { inner.prepare() }

    // MARK: - Persistence

    /// Serialize to `.tvim` format.
    public func write(to url: URL) throws {
        try Persistence.writeIdMap(self).write(to: url)
    }

    /// Load from `.tvim` format.
    public static func load(from url: URL) throws -> IdMapIndex {
        try Persistence.readIdMap(Data(contentsOf: url))
    }
}
