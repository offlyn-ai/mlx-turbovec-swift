import Foundation
import MLX

/// MLX GPU-accelerated backend for TurboVec operations.
///
/// Uses Apple's MLX framework to run matrix multiplication and batch vector
/// operations on the GPU (Metal). The LAPACK QR decomposition generates
/// the rotation matrix (one-time cost), then MLX handles all runtime matmuls.
///
/// If MLX initialization fails (e.g., Metal not available, test runner without
/// metallib), all operations gracefully fall back to CPU-only Accelerate paths.
///
/// The key speedups when GPU is available:
/// - **Batch rotation:** [N, dim] @ R^T on GPU — much faster than N individual cblas_sgemv calls
/// - **Batch normalization:** parallel L2-normalize on GPU
/// - **Batch LUT construction:** broadcast multiply on GPU
public enum MLXBackend {

    /// Whether MLX GPU acceleration is enabled.
    ///
    /// Defaults to `false`. Call `MLXBackend.enableGPU()` at app startup to
    /// activate GPU-accelerated rotation and batch operations. When `false`,
    /// all operations fall back to CPU-only Accelerate paths.
    ///
    /// In an Xcode-built app (where the Metal shader library is bundled
    /// automatically), calling `enableGPU()` is all that's needed. In a
    /// SwiftPM test runner, the metallib may not be available — leave this
    /// as `false` and the CPU path is used.
    public static var isAvailable: Bool = false

    /// Enable MLX GPU acceleration. Call once at app startup.
    ///
    /// ```swift
    /// // In your App init or didFinishLaunching:
    /// MLXBackend.enableGPU()
    /// ```
    public static func enableGPU() {
        isAvailable = true
    }


    // MARK: - Rotation

    /// Convert a CPU rotation matrix [dim×dim] to an MLXArray for GPU matmul.
    public static func rotationToMLX(_ matrix: [Float], dim: Int) -> MLXArray {
        let arr = MLXArray(matrix, [dim, dim])
        arr.eval()
        return arr
    }

    /// Rotate a batch of vectors on GPU: rotated = vectors @ R^T
    /// - Parameters:
    ///   - vectors: [N, dim] float32 MLXArray
    ///   - rotation: [dim, dim] orthogonal matrix MLXArray
    /// - Returns: [N, dim] rotated vectors
    public static func rotateBatch(_ vectors: MLXArray, rotation: MLXArray) -> MLXArray {
        let result = matmul(vectors, rotation.T)
        result.eval()
        return result
    }

    /// Rotate a single vector on GPU.
    public static func rotateVector(_ vector: MLXArray, rotation: MLXArray) -> MLXArray {
        let v = vector.reshaped(1, vector.size)
        let result = matmul(v, rotation.T).reshaped(vector.size)
        result.eval()
        return result
    }

    // MARK: - Normalization

    /// L2-normalize a batch of vectors on GPU.
    /// Returns (normalized, norms) where norms is [N].
    public static func normalizeBatch(_ vectors: MLXArray) -> (normalized: MLXArray, norms: MLXArray) {
        let squaredSums = sum(vectors * vectors, axis: -1, keepDims: true)
        let norms = sqrt(squaredSums)
        let safeNorms = maximum(norms, MLXArray(Float(1e-10)))
        let normalized = vectors / safeNorms
        normalized.eval()
        norms.eval()
        return (normalized, norms.squeezed(axis: -1))
    }

    // MARK: - Calibration

    /// Compute TQ+ calibration from a batch of rotated vectors on GPU.
    public static func fitCalibration(
        rotatedVectors: MLXArray,
        dim: Int
    ) -> (shift: [Float], scale: [Float]) {
        let sigma: Float = 1.0 / sqrtf(Float(dim))
        let targetLow = -1.645 * sigma
        let targetHigh = 1.645 * sigma
        let targetRange = targetHigh - targetLow

        let sorted = MLX.sorted(rotatedVectors, axis: 0)
        sorted.eval()

        let n = rotatedVectors.dim(0)
        let p5Idx = max(0, Int(Float(n) * 0.05) - 1)
        let p95Idx = min(n - 1, Int(Float(n) * 0.95))

        let p5Row = sorted[p5Idx]
        let p95Row = sorted[p95Idx]
        p5Row.eval()
        p95Row.eval()

        let empiricalLow = p5Row.asArray(Float.self)
        let empiricalHigh = p95Row.asArray(Float.self)

        var shift = [Float](repeating: 0, count: dim)
        var scale = [Float](repeating: 1, count: dim)

        for d in 0..<dim {
            let range = empiricalHigh[d] - empiricalLow[d]
            if range > 1e-10 {
                let s = targetRange / range
                shift[d] = empiricalLow[d] - targetLow / s
                scale[d] = s
            }
        }

        return (shift, scale)
    }

    // MARK: - Conversion helpers

    /// Convert [[Float]] to MLXArray of shape [N, dim].
    public static func toMLXArray(_ vectors: [[Float]]) -> MLXArray {
        let flat = vectors.flatMap { $0 }
        let n = vectors.count
        let dim = vectors.first?.count ?? 0
        return MLXArray(flat, [n, dim])
    }

    /// Convert MLXArray [N, dim] back to [[Float]].
    public static func fromMLXArray(_ array: MLXArray) -> [[Float]] {
        let flat = array.asArray(Float.self)
        let n = array.dim(0)
        let dim = array.dim(1)
        return (0..<n).map { i in
            Array(flat[i * dim..<(i + 1) * dim])
        }
    }

    /// Convert MLXArray [dim] to [Float].
    public static func toFloatArray(_ array: MLXArray) -> [Float] {
        array.asArray(Float.self)
    }
}
