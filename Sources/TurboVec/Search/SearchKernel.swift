import Accelerate
import Foundation

/// LUT-based scoring kernel for quantized vector search.
///
/// Instead of decompressing each vector, we rotate the query once into the
/// quantized domain and build a lookup table: for each coordinate position
/// and each possible code value, precompute the partial inner-product
/// contribution. Scoring a vector then reduces to table lookups + sum.
enum SearchKernel {

    /// Build a lookup table for scoring against quantized codes.
    ///
    /// For each dimension `d` and each centroid index `c`:
    ///   `lut[d * levels + c] = rotatedQuery[d] * centroid[c]`
    ///
    /// The table is [dim × levels] in row-major order.
    static func buildLUT(
        rotatedQuery: [Float],
        scaledCentroids: [Float],
        dim: Int,
        levels: Int
    ) -> [Float] {
        var lut = [Float](repeating: 0, count: dim * levels)
        for d in 0..<dim {
            let qVal = rotatedQuery[d]
            let rowBase = d * levels
            for c in 0..<levels {
                lut[rowBase + c] = qVal * scaledCentroids[c]
            }
        }
        return lut
    }

    /// Score a single vector's packed codes against the LUT.
    /// Returns the raw inner-product estimate (before renormalization).
    static func scoreVector(
        codes: UnsafePointer<UInt8>,
        lut: UnsafePointer<Float>,
        dim: Int,
        levels: Int,
        bitWidth: BitWidth
    ) -> Float {
        var score: Float = 0
        switch bitWidth {
        case .four:
            score4bit(codes: codes, lut: lut, dim: dim, result: &score)
        case .two:
            score2bit(codes: codes, lut: lut, dim: dim, result: &score)
        case .three:
            score3bit(codes: codes, lut: lut, dim: dim, result: &score)
        }
        return score
    }

    /// Top-k search over all vectors using a min-heap.
    ///
    /// - Parameters:
    ///   - allCodes: Flat array of packed codes, concatenated per vector.
    ///   - scales: Per-vector renormalization scalars.
    ///   - lut: Precomputed lookup table from `buildLUT`.
    ///   - nVectors: Number of vectors in the index.
    ///   - bytesPerVector: Packed byte count per vector.
    ///   - k: Number of results to return.
    ///   - mask: Optional boolean mask; only score vectors where mask[i] == true.
    ///   - bitWidth: Quantization bit width.
    ///   - dim: Vector dimensionality.
    /// - Returns: Top-k results sorted by descending score.
    static func topK(
        allCodes: UnsafePointer<UInt8>,
        scales: UnsafePointer<Float>,
        lut: UnsafePointer<Float>,
        nVectors: Int,
        bytesPerVector: Int,
        k: Int,
        mask: [Bool]?,
        bitWidth: BitWidth,
        dim: Int
    ) -> [SearchHit] {
        let levels = bitWidth.levels
        let effectiveK = mask.map { m in min(k, m.filter { $0 }.count) } ?? min(k, nVectors)
        guard effectiveK > 0 else { return [] }

        // Min-heap of (score, index) — we keep the smallest score on top
        // so we can efficiently replace it when we find a better candidate.
        var heap = MinHeap(capacity: effectiveK)

        for i in 0..<nVectors {
            if let mask = mask, !mask[i] { continue }

            let codePtr = allCodes.advanced(by: i * bytesPerVector)
            let rawScore = scoreVector(
                codes: codePtr, lut: lut,
                dim: dim, levels: levels, bitWidth: bitWidth
            )

            let score = rawScore * scales[i]

            if heap.count < effectiveK {
                heap.insert(SearchHit(index: i, score: score))
            } else if score > heap.peekMin().score {
                heap.replaceMin(with: SearchHit(index: i, score: score))
            }
        }

        return heap.drainSorted()
    }

    // MARK: - Bit-width-specific scoring

    /// 4-bit scoring: 2 codes per byte, 16-entry LUT rows.
    private static func score4bit(
        codes: UnsafePointer<UInt8>,
        lut: UnsafePointer<Float>,
        dim: Int,
        result: inout Float
    ) {
        var acc: Float = 0
        let bytesPerVec = (dim + 1) / 2
        for byteIdx in 0..<bytesPerVec {
            let byte = codes[byteIdx]
            let d0 = byteIdx * 2
            let d1 = d0 + 1

            let code0 = Int(byte >> 4)
            acc += lut[d0 * 16 + code0]

            if d1 < dim {
                let code1 = Int(byte & 0x0F)
                acc += lut[d1 * 16 + code1]
            }
        }
        result = acc
    }

    /// 2-bit scoring: 4 codes per byte, 4-entry LUT rows.
    private static func score2bit(
        codes: UnsafePointer<UInt8>,
        lut: UnsafePointer<Float>,
        dim: Int,
        result: inout Float
    ) {
        var acc: Float = 0
        let bytesPerVec = (dim + 3) / 4
        for byteIdx in 0..<bytesPerVec {
            let byte = codes[byteIdx]
            for sub in 0..<4 {
                let d = byteIdx * 4 + sub
                guard d < dim else { break }
                let shift = 6 - sub * 2
                let code = Int((byte >> shift) & 0x03)
                acc += lut[d * 4 + code]
            }
        }
        result = acc
    }

    /// 3-bit scoring: stream bits, 8-entry LUT rows.
    private static func score3bit(
        codes: UnsafePointer<UInt8>,
        lut: UnsafePointer<Float>,
        dim: Int,
        result: inout Float
    ) {
        var acc: Float = 0
        var bitPos = 0
        for d in 0..<dim {
            let byteIdx = bitPos / 8
            let bitOffset = bitPos % 8
            var code = Int((codes[byteIdx] >> bitOffset) & 0x07)
            if bitOffset > 5 {
                code |= Int((codes[byteIdx + 1] << (8 - bitOffset)) & 0x07)
            }
            acc += lut[d * 8 + code]
            bitPos += 3
        }
        result = acc
    }
}

// MARK: - Min-Heap for top-k

/// A fixed-capacity min-heap for efficiently maintaining top-k scores.
struct MinHeap {
    private var storage: [SearchHit]
    private let capacity: Int
    var count: Int { storage.count }

    init(capacity: Int) {
        self.capacity = capacity
        self.storage = []
        self.storage.reserveCapacity(capacity)
    }

    func peekMin() -> SearchHit { storage[0] }

    mutating func insert(_ hit: SearchHit) {
        storage.append(hit)
        siftUp(storage.count - 1)
    }

    mutating func replaceMin(with hit: SearchHit) {
        storage[0] = hit
        siftDown(0)
    }

    /// Drain all elements in descending score order.
    mutating func drainSorted() -> [SearchHit] {
        var result = [SearchHit]()
        result.reserveCapacity(storage.count)
        while !storage.isEmpty {
            result.append(storage[0])
            if storage.count > 1 {
                storage[0] = storage.removeLast()
                siftDown(0)
            } else {
                storage.removeLast()
            }
        }
        return result.reversed()
    }

    // MARK: - Heap operations

    private mutating func siftUp(_ index: Int) {
        var i = index
        while i > 0 {
            let parent = (i - 1) / 2
            if storage[i].score < storage[parent].score {
                storage.swapAt(i, parent)
                i = parent
            } else { break }
        }
    }

    private mutating func siftDown(_ index: Int) {
        var i = index
        let n = storage.count
        while true {
            var smallest = i
            let left = 2 * i + 1
            let right = 2 * i + 2
            if left < n && storage[left].score < storage[smallest].score { smallest = left }
            if right < n && storage[right].score < storage[smallest].score { smallest = right }
            if smallest == i { break }
            storage.swapAt(i, smallest)
            i = smallest
        }
    }
}
