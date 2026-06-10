import XCTest
@testable import TurboVec

final class TurboVecTests: XCTestCase {

    // MARK: - VectorMath

    func testDotProduct() {
        let a: [Float] = [1, 2, 3, 4]
        let b: [Float] = [5, 6, 7, 8]
        let result = VectorMath.dotProduct(a, b)
        XCTAssertEqual(result, 70, accuracy: 1e-5)
    }

    func testL2Norm() {
        let v: [Float] = [3, 4]
        XCTAssertEqual(VectorMath.l2Norm(v), 5, accuracy: 1e-5)
    }

    func testNormalize() {
        var v: [Float] = [3, 4]
        let norm = VectorMath.normalize(&v)
        XCTAssertEqual(norm, 5, accuracy: 1e-5)
        XCTAssertEqual(VectorMath.l2Norm(v), 1, accuracy: 1e-5)
    }

    func testMatVecMultiply() {
        let matrix: [Float] = [1, 2, 3, 4, 5, 6]  // 2×3
        let vector: [Float] = [1, 2, 3]
        let result = VectorMath.matVecMultiply(matrix: matrix, vector: vector, rows: 2, cols: 3)
        XCTAssertEqual(result[0], 14, accuracy: 1e-5) // 1*1 + 2*2 + 3*3
        XCTAssertEqual(result[1], 32, accuracy: 1e-5) // 4*1 + 5*2 + 6*3
    }

    // MARK: - BitPacker

    func testPack4bitRoundtrip() {
        let codes: [UInt8] = [0, 15, 7, 3, 12, 8, 1, 14]
        let packed = BitPacker.pack4bit(codes)
        let unpacked = BitPacker.unpack4bit(packed, count: codes.count)
        XCTAssertEqual(unpacked, codes)
    }

    func testPack2bitRoundtrip() {
        let codes: [UInt8] = [0, 1, 2, 3, 0, 2, 1, 3]
        let packed = BitPacker.pack2bit(codes)
        let unpacked = BitPacker.unpack2bit(packed, count: codes.count)
        XCTAssertEqual(unpacked, codes)
    }

    func testPack3bitRoundtrip() {
        let codes: [UInt8] = [0, 1, 2, 3, 4, 5, 6, 7]
        let packed = BitPacker.pack3bit(codes)
        let unpacked = BitPacker.unpack3bit(packed, count: codes.count)
        XCTAssertEqual(unpacked, codes)
    }

    func testPack4bitOddCount() {
        let codes: [UInt8] = [5, 10, 3]
        let packed = BitPacker.pack4bit(codes)
        let unpacked = BitPacker.unpack4bit(packed, count: 3)
        XCTAssertEqual(unpacked, codes)
    }

    // MARK: - Lloyd-Max Codebook

    func testCodebookQuantize4bit() {
        let codebook = LloydMaxCodebook(bitWidth: .four)
        XCTAssertEqual(codebook.centroids.count, 16)
        XCTAssertEqual(codebook.boundaries.count, 15)

        // Extreme negative → code 0
        XCTAssertEqual(codebook.quantize(-10), 0)
        // Extreme positive → code 15
        XCTAssertEqual(codebook.quantize(10), 15)
        // Zero → middle codes (7 or 8)
        let zeroCode = codebook.quantize(0)
        XCTAssert(zeroCode == 7 || zeroCode == 8)
    }

    func testCodebookQuantize2bit() {
        let codebook = LloydMaxCodebook(bitWidth: .two)
        XCTAssertEqual(codebook.centroids.count, 4)

        XCTAssertEqual(codebook.quantize(-5), 0)
        XCTAssertEqual(codebook.quantize(5), 3)
    }

    func testScaledCodebook() {
        let scaled = ScaledCodebook(bitWidth: .four, dim: 768)
        XCTAssertEqual(scaled.sigma, 1.0 / sqrtf(768), accuracy: 1e-6)
        XCTAssertEqual(scaled.scaledCentroids.count, 16)

        // All centroids should be scaled down
        for (i, c) in scaled.scaledCentroids.enumerated() {
            let base = LloydMaxCodebook(bitWidth: .four).centroids[i]
            XCTAssertEqual(c, base * scaled.sigma, accuracy: 1e-6)
        }
    }

    // MARK: - Random Rotation

    func testRotationDeterministic() {
        let r1 = RandomRotation(dim: 16)
        let r2 = RandomRotation(dim: 16)
        XCTAssertEqual(r1.matrix, r2.matrix)
    }

    func testRotationOrthogonal() {
        let dim = 16
        let r = RandomRotation(dim: dim)

        // Q^T @ Q should be close to identity
        for i in 0..<dim {
            for j in 0..<dim {
                var dot: Float = 0
                for k in 0..<dim {
                    dot += r.matrix[i * dim + k] * r.matrix[j * dim + k]
                }
                let expected: Float = (i == j) ? 1.0 : 0.0
                XCTAssertEqual(dot, expected, accuracy: 1e-4,
                               "Q^T @ Q [\(i),\(j)] = \(dot), expected \(expected)")
            }
        }
    }

    func testRotationPreservesNorm() {
        let dim = 32
        let r = RandomRotation(dim: dim)
        var v = [Float](repeating: 0, count: dim)
        var rng = SplitMix64(seed: 123)
        for i in 0..<dim { v[i] = Float(rng.nextUniform()) }

        let normBefore = VectorMath.l2Norm(v)
        let rotated = r.apply(to: v)
        let normAfter = VectorMath.l2Norm(rotated)

        XCTAssertEqual(normBefore, normAfter, accuracy: 1e-4)
    }

    // MARK: - TurboQuantIndex

    func testIndexBasicSearch() throws {
        let dim = 32
        let index = TurboQuantIndex(dim: dim, bitWidth: .four)

        // Create correlated vectors: v0 is the query, v1-v9 are random
        var query = randomVector(dim: dim, seed: 1)
        VectorMath.normalize(&query)

        var vectors = [[Float]]()
        // v0 is very similar to query
        var similar = query
        similar[0] += 0.1
        VectorMath.normalize(&similar)
        vectors.append(similar)

        // Add dissimilar vectors
        for seed in 2...10 {
            vectors.append(randomVector(dim: dim, seed: UInt64(seed * 100)))
        }

        try index.add(vectors)
        XCTAssertEqual(index.count, 10)

        let results = try index.search(query: query, k: 3)
        XCTAssertEqual(results.count, 3)
        // The most similar vector should rank first or near-first
        XCTAssert(results[0].index == 0 || results[1].index == 0,
                  "Expected index 0 (similar vector) in top-2, got \(results.map(\.index))")
    }

    func testIndexLazyDimInference() throws {
        let index = TurboQuantIndex(bitWidth: .four)
        XCTAssertNil(index.dim)

        let vectors = [randomVector(dim: 64, seed: 1)]
        try index.add(vectors)
        XCTAssertEqual(index.dim, 64)
        XCTAssertEqual(index.count, 1)
    }

    func testIndexDimensionMismatch() {
        let index = TurboQuantIndex(dim: 32, bitWidth: .four)
        let wrongDim = [randomVector(dim: 64, seed: 1)]
        XCTAssertThrowsError(try index.add(wrongDim))
    }

    func testIndexSwapRemove() throws {
        let dim = 16
        let index = TurboQuantIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<5).map { randomVector(dim: dim, seed: UInt64($0)) }
        try index.add(vectors)

        XCTAssertEqual(index.count, 5)
        index.swapRemove(at: 1)
        XCTAssertEqual(index.count, 4)
    }

    func testIndexMaskedSearch() throws {
        let dim = 16
        let index = TurboQuantIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<10).map { randomVector(dim: dim, seed: UInt64($0)) }
        try index.add(vectors)

        // Only allow even-indexed vectors
        var mask = [Bool](repeating: false, count: 10)
        for i in stride(from: 0, to: 10, by: 2) { mask[i] = true }

        let results = try index.search(query: vectors[0], k: 5, mask: mask)
        for hit in results {
            XCTAssert(hit.index.isMultiple(of: 2),
                      "Masked search returned odd index \(hit.index)")
        }
    }

    // MARK: - IdMapIndex

    func testIdMapBasic() throws {
        let dim = 32
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<5).map { randomVector(dim: dim, seed: UInt64($0)) }
        let ids: [UInt64] = [100, 200, 300, 400, 500]

        try index.addWithIds(vectors, ids: ids)
        XCTAssertEqual(index.count, 5)
        XCTAssertTrue(index.contains(300))
        XCTAssertFalse(index.contains(999))
    }

    func testIdMapSearch() throws {
        let dim = 32
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<5).map { randomVector(dim: dim, seed: UInt64($0)) }
        let ids: [UInt64] = [100, 200, 300, 400, 500]
        try index.addWithIds(vectors, ids: ids)

        let results = try index.search(query: vectors[0], k: 3)
        XCTAssertEqual(results.count, 3)
        XCTAssert(results.allSatisfy { ids.contains($0.id) })
    }

    func testIdMapAllowlist() throws {
        let dim = 32
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<10).map { randomVector(dim: dim, seed: UInt64($0)) }
        let ids: [UInt64] = Array(1000..<1010)
        try index.addWithIds(vectors, ids: ids)

        let allowed: [UInt64] = [1002, 1005, 1008]
        let results = try index.search(query: vectors[0], k: 5, allowlist: allowed)
        XCTAssertLessThanOrEqual(results.count, 3)
        for hit in results {
            XCTAssert(allowed.contains(hit.id),
                      "Allowlist search returned non-allowed ID \(hit.id)")
        }
    }

    func testIdMapRemove() throws {
        let dim = 16
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<5).map { randomVector(dim: dim, seed: UInt64($0)) }
        let ids: [UInt64] = [10, 20, 30, 40, 50]
        try index.addWithIds(vectors, ids: ids)

        XCTAssertTrue(index.remove(30))
        XCTAssertEqual(index.count, 4)
        XCTAssertFalse(index.contains(30))
        XCTAssertFalse(index.remove(30)) // already removed
    }

    func testIdMapDuplicateRejected() throws {
        let dim = 16
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<2).map { randomVector(dim: dim, seed: UInt64($0)) }
        try index.addWithIds(vectors, ids: [1, 2])
        XCTAssertThrowsError(try index.addWithIds([randomVector(dim: dim, seed: 99)], ids: [1]))
    }

    // MARK: - Persistence

    func testTurboQuantRoundtrip() throws {
        let dim = 32
        let index = TurboQuantIndex(dim: dim, bitWidth: .four)
        try index.add((0..<20).map { randomVector(dim: dim, seed: UInt64($0)) })

        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("test.tv")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        try index.write(to: tmpURL)
        let loaded = try TurboQuantIndex.load(from: tmpURL)

        XCTAssertEqual(loaded.dim, dim)
        XCTAssertEqual(loaded.count, 20)
        XCTAssertEqual(loaded.bitWidth, .four)
        XCTAssertEqual(loaded.packedCodes.count, index.packedCodes.count)
        XCTAssertEqual(loaded.scales, index.scales)
    }

    func testIdMapRoundtrip() throws {
        let dim = 32
        let index = IdMapIndex(dim: dim, bitWidth: .four)
        let vectors = (0..<10).map { randomVector(dim: dim, seed: UInt64($0)) }
        let ids: [UInt64] = Array(100..<110)
        try index.addWithIds(vectors, ids: ids)

        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("test.tvim")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        try index.write(to: tmpURL)
        let loaded = try IdMapIndex.load(from: tmpURL)

        XCTAssertEqual(loaded.count, 10)
        for id in ids {
            XCTAssertTrue(loaded.contains(id))
        }
    }

    func testEmptyIndexPersistence() throws {
        let index = TurboQuantIndex(bitWidth: .two)
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("empty.tv")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        try index.write(to: tmpURL)
        let loaded = try TurboQuantIndex.load(from: tmpURL)
        XCTAssertNil(loaded.dim)
        XCTAssertEqual(loaded.count, 0)
    }

    // MARK: - Recall Quality

    func testRecallAboveThreshold() throws {
        let dim = 128
        let nVectors = 1000
        let k = 10

        let vectors = (0..<nVectors).map { randomVector(dim: dim, seed: UInt64($0)) }
        let index = TurboQuantIndex(dim: dim, bitWidth: .four)
        try index.add(vectors)

        var totalRecall = 0.0
        let nQueries = 20
        for q in 0..<nQueries {
            let query = randomVector(dim: dim, seed: UInt64(q + 50000))
            let approx = try index.search(query: query, k: k)
            let exact = BruteForceSearch.search(query: query, vectors: vectors, k: k)

            let exactSet = Set(exact.map(\.index))
            let overlap = approx.filter { exactSet.contains($0.index) }.count
            totalRecall += Double(overlap) / Double(k)
        }

        let avgRecall = totalRecall / Double(nQueries)
        XCTAssertGreaterThan(avgRecall, 0.5,
                             "Recall@\(k) = \(avgRecall) is below 0.5 threshold")
    }

    // MARK: - Bit width compression

    func testCompressionRatios() {
        let dim = 768
        let rawBytes = dim * 4 // Float32

        let bpv2 = BitWidth.two.packedByteCount(dim: dim) + 4
        let bpv3 = BitWidth.three.packedByteCount(dim: dim) + 4
        let bpv4 = BitWidth.four.packedByteCount(dim: dim) + 4

        XCTAssertGreaterThan(Double(rawBytes) / Double(bpv2), 14, "2-bit should compress >14×")
        XCTAssertGreaterThan(Double(rawBytes) / Double(bpv3), 9, "3-bit should compress >9×")
        XCTAssertGreaterThan(Double(rawBytes) / Double(bpv4), 7, "4-bit should compress >7×")
    }

    // MARK: - Helpers

    private func randomVector(dim: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(seed: seed)
        var v = (0..<dim).map { _ -> Float in
            let u1 = max(Float(rng.nextUniform()), Float.leastNormalMagnitude)
            let u2 = Float(rng.nextUniform())
            return sqrtf(-2.0 * logf(u1)) * cosf(2.0 * .pi * u2)
        }
        VectorMath.normalize(&v)
        return v
    }
}
