import Accelerate
import Foundation

/// TQ+ per-coordinate calibration.
///
/// After random rotation, each coordinate *approximately* follows Beta((d-1)/2, (d-1)/2)
/// on [-1/√d, 1/√d], which converges to Gaussian N(0, 1/d) for large d. At finite
/// dimensions, individual coordinates drift from the canonical shape.
///
/// TQ+ fits a shift and scale per coordinate from the first batch of vectors,
/// mapping empirical quantiles onto the canonical distribution. The Lloyd-Max
/// codebook then quantizes against the distribution it was designed for.
///
/// Calibration is frozen after the first `fit` call. Subsequent adds reuse it.
struct TQPlusCalibration: Sendable {
    /// Per-coordinate shift (subtract before quantization).
    let shift: [Float]
    /// Per-coordinate scale (divide after shift).
    let scale: [Float]

    /// Identity calibration (no transformation).
    static func identity(dim: Int) -> TQPlusCalibration {
        TQPlusCalibration(
            shift: [Float](repeating: 0, count: dim),
            scale: [Float](repeating: 1, count: dim)
        )
    }

    /// Fit calibration from a batch of rotated vectors.
    /// Maps each coordinate's empirical 5th/95th percentiles to the canonical
    /// Gaussian's 5th/95th percentiles (±1.645σ where σ = 1/√d).
    static func fit(rotatedVectors: [[Float]], dim: Int) -> TQPlusCalibration {
        guard !rotatedVectors.isEmpty else { return .identity(dim: dim) }

        let n = rotatedVectors.count
        let sigma = 1.0 / sqrtf(Float(dim))
        let targetLow = -1.645 * sigma
        let targetHigh = 1.645 * sigma
        let targetRange = targetHigh - targetLow

        var shift = [Float](repeating: 0, count: dim)
        var scale = [Float](repeating: 1, count: dim)

        // Collect values per coordinate and compute quantiles
        var coordValues = [Float](repeating: 0, count: n)

        for d in 0..<dim {
            for i in 0..<n {
                coordValues[i] = rotatedVectors[i][d]
            }
            coordValues.sort()

            let p5Index = max(0, Int(Float(n) * 0.05) - 1)
            let p95Index = min(n - 1, Int(Float(n) * 0.95))
            let empiricalLow = coordValues[p5Index]
            let empiricalHigh = coordValues[p95Index]
            let empiricalRange = empiricalHigh - empiricalLow

            if empiricalRange > 1e-10 {
                let s = targetRange / empiricalRange
                let sh = empiricalLow - targetLow / s
                shift[d] = sh
                scale[d] = s
            }
        }

        return TQPlusCalibration(shift: shift, scale: scale)
    }

    /// Apply calibration to a single rotated vector.
    func apply(to rotated: [Float]) -> [Float] {
        var calibrated = [Float](repeating: 0, count: rotated.count)
        for i in 0..<rotated.count {
            calibrated[i] = (rotated[i] - shift[i]) * scale[i]
        }
        return calibrated
    }

    /// Apply calibration in place (for performance-critical paths).
    func apply(to rotated: UnsafeMutablePointer<Float>, count: Int) {
        shift.withUnsafeBufferPointer { shBuf in
            scale.withUnsafeBufferPointer { scBuf in
                for i in 0..<count {
                    rotated[i] = (rotated[i] - shBuf[i]) * scBuf[i]
                }
            }
        }
    }

    /// Inverse calibration for a query vector (undo the transformation).
    /// When scoring, we can either inverse-calibrate the query or forward-calibrate
    /// the centroids. We choose inverse on the query (done once per search).
    func inverseApply(to vector: [Float]) -> [Float] {
        var result = [Float](repeating: 0, count: vector.count)
        for i in 0..<vector.count {
            result[i] = vector[i] / scale[i] + shift[i]
        }
        return result
    }
}
