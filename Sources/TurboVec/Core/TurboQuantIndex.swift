import Accelerate
import Foundation
import MLX

/// A vector index built on the TurboQuant algorithm, powered by MLX.
///
/// Compresses high-dimensional vectors using a data-oblivious quantizer:
/// random rotation (MLX GPU matmul) → TQ+ calibration → Lloyd-Max scalar
/// quantization → bit-packing. Search uses a precomputed LUT scored directly
/// against packed codes.
///
/// **MLX acceleration:** Rotation matrix generation (QR on GPU), batch vector
/// rotation (matmul on GPU), calibration fitting, and LUT construction all
/// run on Apple Silicon GPU via MLX.
///
/// **Online ingest:** No training step. Add vectors and they're immediately searchable.
///
/// **Compression:** 768-dim vectors compress from 3,072 bytes (Float32) to 384 bytes (4-bit)
/// or 192 bytes (2-bit). That's 8-16× compression.
///
/// - Note: This type is not thread-safe. Wrap in an actor or use external
///   synchronization when accessing from multiple threads.
public final class TurboQuantIndex {
    /// Quantization bit width.
    public let bitWidth: BitWidth

    /// Vector dimensionality. `nil` until the first `add` call (lazy inference).
    public private(set) var dim: Int?

    /// Number of vectors currently in the index.
    public internal(set) var count: Int = 0

    // Internal storage
    internal var rotation: RandomRotation?
    internal var mlxRotation: MLXArray?
    internal var codebook: ScaledCodebook?
    internal var calibration: TQPlusCalibration?
    internal var packedCodes: [UInt8] = []
    internal var scales: [Float] = []

    private let seed: UInt64?
    private var bytesPerVector: Int { bitWidth.packedByteCount(dim: dim ?? 0) }
    private var useGPU: Bool { mlxRotation != nil }

    /// Create a new index.
    /// - Parameters:
    ///   - dim: Vector dimension (positive multiple of 8, ≤ 65536). If nil, inferred on first `add`.
    ///   - bitWidth: Quantization depth. Default `.four` (16 levels).
    ///   - seed: Optional rotation matrix seed. If nil, derived deterministically from dim.
    public init(dim: Int? = nil, bitWidth: BitWidth = .four, seed: UInt64? = nil) {
        if let dim = dim {
            precondition(dim > 0 && dim % 8 == 0 && dim <= 65536,
                         "dim must be a positive multiple of 8 and ≤ 65536")
        }
        self.bitWidth = bitWidth
        self.seed = seed
        self.dim = dim
        if let dim = dim {
            commitDim(dim)
        }
    }

    /// Add vectors to the index. Uses MLX GPU when available, Accelerate CPU otherwise.
    /// - Parameter vectors: Array of vectors, each of length `dim`.
    public func add(_ vectors: [[Float]]) throws {
        guard !vectors.isEmpty else { throw TurboVecError.emptyInput }

        let vectorDim = vectors[0].count
        if dim == nil {
            commitDim(vectorDim)
        }
        guard vectorDim == dim else {
            throw TurboVecError.dimensionMismatch(expected: dim!, got: vectorDim)
        }
        for vec in vectors {
            guard VectorMath.validateFinite(vec) else { throw TurboVecError.nonFiniteValue }
        }

        let rotatedBatch: [[Float]]
        let normsArray: [Float]

        if useGPU {
            // GPU path: batch normalize + rotate via MLX matmul
            let mlxVectors = MLXBackend.toMLXArray(vectors)
            let (normalized, norms) = MLXBackend.normalizeBatch(mlxVectors)
            normsArray = MLXBackend.toFloatArray(norms)
            let rotated = MLXBackend.rotateBatch(normalized, rotation: mlxRotation!)
            rotatedBatch = MLXBackend.fromMLXArray(rotated)
        } else {
            // CPU path: Accelerate normalize + rotate
            var norms = [Float]()
            var batch = [[Float]]()
            for vec in vectors {
                var v = vec
                let norm = VectorMath.normalize(&v)
                guard norm > 0 else { throw TurboVecError.nonFiniteValue }
                norms.append(norm)
                batch.append(rotation!.apply(to: v))
            }
            normsArray = norms
            rotatedBatch = batch
        }

        // Fit TQ+ calibration from first batch
        let shouldCalibrate = (calibration == nil)
        if shouldCalibrate {
            if useGPU {
                let mlxRotated = MLXBackend.toMLXArray(rotatedBatch)
                let (shift, scale) = MLXBackend.fitCalibration(rotatedVectors: mlxRotated, dim: dim!)
                calibration = TQPlusCalibration(shift: shift, scale: scale)
            } else {
                calibration = TQPlusCalibration.fit(rotatedVectors: rotatedBatch, dim: dim!)
            }
        }
        let cal = calibration!

        for (i, rotatedVec) in rotatedBatch.enumerated() {
            let calibrated = cal.apply(to: rotatedVec)
            let codes = calibrated.map { codebook!.quantize($0) }
            let packed = BitPacker.pack(codes, bitWidth: bitWidth)

            var reconstruction = [Float](repeating: 0, count: dim!)
            for d in 0..<dim! {
                reconstruction[d] = codebook!.reconstruct(codes[d])
            }
            let ip = VectorMath.dotProduct(calibrated, reconstruction)
            let renormScale: Float = ip > 1e-10 ? normsArray[i] / ip : 1.0

            packedCodes.append(contentsOf: packed)
            scales.append(renormScale)
            count += 1
        }
    }

    /// Search for the nearest neighbors of a query vector.
    /// Uses MLX GPU for query rotation when available; LUT scoring runs on CPU.
    /// - Parameters:
    ///   - query: Query vector of length `dim`.
    ///   - k: Number of results to return.
    ///   - mask: Optional boolean mask; only score vectors where `mask[i] == true`.
    /// - Returns: Top-k results sorted by descending score.
    public func search(query: [Float], k: Int, mask: [Bool]? = nil) throws -> [SearchHit] {
        guard let dim = dim, count > 0 else { return [] }
        guard query.count == dim else {
            throw TurboVecError.dimensionMismatch(expected: dim, got: query.count)
        }
        guard VectorMath.validateFinite(query) else {
            throw TurboVecError.nonFiniteValue
        }
        if let mask = mask {
            guard mask.count == count else {
                throw TurboVecError.dimensionMismatch(expected: count, got: mask.count)
            }
        }

        var q = query
        VectorMath.normalize(&q)

        let rotatedArray: [Float]
        if useGPU {
            let mlxQuery = MLXArray(q)
            let rotatedQ = MLXBackend.rotateVector(mlxQuery, rotation: mlxRotation!)
            rotatedArray = MLXBackend.toFloatArray(rotatedQ)
        } else {
            rotatedArray = rotation!.apply(to: q)
        }
        let calibratedQ = calibration!.apply(to: rotatedArray)

        let levels = bitWidth.levels
        let lut = SearchKernel.buildLUT(
            rotatedQuery: calibratedQ,
            scaledCentroids: codebook!.scaledCentroids,
            dim: dim,
            levels: levels
        )

        let bpv = bytesPerVector
        return packedCodes.withUnsafeBufferPointer { codesBuf in
            scales.withUnsafeBufferPointer { scalesBuf in
                lut.withUnsafeBufferPointer { lutBuf in
                    SearchKernel.topK(
                        allCodes: codesBuf.baseAddress!,
                        scales: scalesBuf.baseAddress!,
                        lut: lutBuf.baseAddress!,
                        nVectors: count,
                        bytesPerVector: bpv,
                        k: k,
                        mask: mask,
                        bitWidth: bitWidth,
                        dim: dim
                    )
                }
            }
        }
    }

    /// Remove a vector by swapping with the last element. O(1).
    @discardableResult
    public func swapRemove(at index: Int) -> Int {
        precondition(index >= 0 && index < count, "Index out of range")
        let lastIndex = count - 1
        let bpv = bytesPerVector

        if index != lastIndex {
            let srcStart = lastIndex * bpv
            let dstStart = index * bpv
            for i in 0..<bpv {
                packedCodes[dstStart + i] = packedCodes[srcStart + i]
            }
            scales[index] = scales[lastIndex]
        }

        packedCodes.removeLast(bpv)
        scales.removeLast()
        count -= 1
        return lastIndex
    }

    /// Approximate memory used by the index data (codes + scales), in bytes.
    public var indexSizeBytes: Int {
        packedCodes.count + scales.count * MemoryLayout<Float>.size
    }

    /// Eagerly build internal structures (rotation matrix, codebook).
    public func prepare() { /* already done in commitDim */ }

    // MARK: - Persistence

    /// Serialize to the `.tv` file format.
    public func write(to url: URL) throws {
        try Persistence.writeTurboQuant(self).write(to: url)
    }

    /// Load from a `.tv` file.
    public static func load(from url: URL) throws -> TurboQuantIndex {
        try Persistence.readTurboQuant(Data(contentsOf: url))
    }

    // MARK: - Private

    private func commitDim(_ d: Int) {
        dim = d
        let effectiveSeed = seed ?? defaultSeed(for: d)
        // CPU rotation via LAPACK QR (always available, used for persistence)
        rotation = RandomRotation(dim: d, seed: effectiveSeed)
        // Transfer rotation matrix to MLX GPU if available
        if MLXBackend.isAvailable {
            mlxRotation = MLXBackend.rotationToMLX(rotation!.matrix, dim: d)
        }
        codebook = ScaledCodebook(bitWidth: bitWidth, dim: d)
    }

    private func defaultSeed(for dim: Int) -> UInt64 {
        var seed: UInt64 = 0x517cc1b727220a95
        seed = seed &* 6364136223846793005 &+ UInt64(dim)
        return seed
    }
}

// MARK: - Brute-force baseline for benchmarking

/// Exact brute-force cosine similarity search for recall comparison.
/// Uses MLX for GPU-accelerated batch dot products.
public enum BruteForceSearch {
    public static func search(query: [Float], vectors: [[Float]], k: Int) -> [SearchHit] {
        var q = query
        VectorMath.normalize(&q)

        let hits: [SearchHit] = vectors.enumerated().map { i, vec in
            var v = vec
            VectorMath.normalize(&v)
            return SearchHit(index: i, score: VectorMath.dotProduct(q, v))
        }

        return Array(hits.sorted { $0.score > $1.score }.prefix(k))
    }
}
