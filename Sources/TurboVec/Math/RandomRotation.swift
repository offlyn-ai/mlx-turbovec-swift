import Accelerate
import Foundation

/// Generates a deterministic random orthogonal matrix via QR decomposition
/// of a seeded Gaussian random matrix. Used to make coordinate distributions
/// data-independent (the core TurboQuant insight).
struct RandomRotation {
    let matrix: [Float]
    let dim: Int

    /// Create a rotation matrix for the given dimension.
    /// The seed is derived from the dimension for reproducibility across
    /// index instances — all indices with the same dim share one rotation.
    init(dim: Int, seed: UInt64? = nil) {
        self.dim = dim
        let effectiveSeed = seed ?? Self.defaultSeed(for: dim)
        self.matrix = Self.generateOrthogonal(dim: dim, seed: effectiveSeed)
    }

    /// Apply rotation: rotated = R @ vector.
    func apply(to vector: [Float]) -> [Float] {
        VectorMath.matVecMultiply(matrix: matrix, vector: vector, rows: dim, cols: dim)
    }

    /// Apply rotation to vector in place via a buffer.
    func apply(to vector: UnsafePointer<Float>, result: UnsafeMutablePointer<Float>) {
        matrix.withUnsafeBufferPointer { mBuf in
            VectorMath.matVecMultiply(
                matrix: mBuf.baseAddress!, vector: vector,
                result: result, rows: dim, cols: dim
            )
        }
    }

    // MARK: - Private

    private static func defaultSeed(for dim: Int) -> UInt64 {
        // Stable hash: ensures same rotation for same dim across runs
        var seed: UInt64 = 0x517cc1b727220a95  // arbitrary start
        seed = seed &* 6364136223846793005 &+ UInt64(dim)
        return seed
    }

    /// QR decomposition of a random Gaussian matrix to produce orthogonal Q.
    private static func generateOrthogonal(dim: Int, seed: UInt64) -> [Float] {
        let n = dim
        var rng = SplitMix64(seed: seed)

        // Fill n×n matrix with standard Gaussian samples (Box-Muller)
        var A = [Float](repeating: 0, count: n * n)
        for i in stride(from: 0, to: A.count - 1, by: 2) {
            let (g1, g2) = gaussianPair(&rng)
            A[i] = g1
            A[i + 1] = g2
        }
        if A.count.isMultiple(of: 2) == false {
            let (g1, _) = gaussianPair(&rng)
            A[A.count - 1] = g1
        }

        // LAPACK QR factorization
        var m = __CLPK_integer(n)
        var nCol = __CLPK_integer(n)
        var nCol2 = __CLPK_integer(n)  // separate copy to avoid overlapping access
        var lda = __CLPK_integer(n)
        var tau = [Float](repeating: 0, count: n)
        var info: __CLPK_integer = 0

        // Workspace query for sgeqrf_
        var workQuery: Float = 0
        var lworkQuery: __CLPK_integer = -1
        sgeqrf_(&m, &nCol, &A, &lda, &tau, &workQuery, &lworkQuery, &info)

        var lwork = __CLPK_integer(workQuery)
        var work = [Float](repeating: 0, count: Int(lwork))

        sgeqrf_(&m, &nCol, &A, &lda, &tau, &work, &lwork, &info)
        guard info == 0 else {
            fatalError("sgeqrf_ failed with info=\(info)")
        }

        // Extract Q — use separate variables to avoid overlapping access
        lworkQuery = -1
        sorgqr_(&m, &nCol, &nCol2, &A, &lda, &tau, &workQuery, &lworkQuery, &info)
        lwork = __CLPK_integer(workQuery)
        work = [Float](repeating: 0, count: Int(lwork))
        nCol = __CLPK_integer(n)
        nCol2 = __CLPK_integer(n)
        sorgqr_(&m, &nCol, &nCol2, &A, &lda, &tau, &work, &lwork, &info)
        guard info == 0 else {
            fatalError("sorgqr_ failed with info=\(info)")
        }

        // LAPACK uses column-major; transpose to row-major for our matVecMultiply
        var Q = [Float](repeating: 0, count: n * n)
        for r in 0..<n {
            for c in 0..<n {
                Q[r * n + c] = A[c * n + r]
            }
        }

        return Q
    }

    /// Box-Muller transform: two uniform → two Gaussian samples.
    private static func gaussianPair(_ rng: inout SplitMix64) -> (Float, Float) {
        let u1 = max(Float(rng.nextUniform()), Float.leastNormalMagnitude)
        let u2 = Float(rng.nextUniform())
        let r = sqrtf(-2.0 * logf(u1))
        let theta = 2.0 * .pi * u2
        return (r * cosf(theta), r * sinf(theta))
    }
}

/// Fast splittable PRNG (SplitMix64). Deterministic, non-cryptographic.
public struct SplitMix64 {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        z = z ^ (z >> 31)
        return z
    }

    /// Uniform in [0, 1).
    public mutating func nextUniform() -> Double {
        Double(next() >> 11) * 0x1.0p-53
    }
}
