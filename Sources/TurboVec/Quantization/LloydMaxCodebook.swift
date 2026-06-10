import Foundation

/// Precomputed Lloyd-Max scalar quantizer for the standard Gaussian N(0,1).
/// The TurboQuant algorithm relies on the fact that after random rotation,
/// each coordinate is approximately Gaussian. The codebook is computed from
/// the math — not from the data — making it data-oblivious.
///
/// At query time, these centroids form the lookup table for scoring.
struct LloydMaxCodebook {
    let bitWidth: BitWidth
    let boundaries: [Float]
    let centroids: [Float]

    init(bitWidth: BitWidth) {
        self.bitWidth = bitWidth
        switch bitWidth {
        case .two:
            self.boundaries = Self.boundaries2bit
            self.centroids = Self.centroids2bit
        case .three:
            self.boundaries = Self.boundaries3bit
            self.centroids = Self.centroids3bit
        case .four:
            self.boundaries = Self.boundaries4bit
            self.centroids = Self.centroids4bit
        }
    }

    /// Quantize a single scalar value to a code in [0, levels).
    func quantize(_ value: Float) -> UInt8 {
        for (i, boundary) in boundaries.enumerated() {
            if value < boundary { return UInt8(i) }
        }
        return UInt8(boundaries.count)
    }

    /// Batch-quantize an array of values.
    func quantize(_ values: [Float]) -> [UInt8] {
        values.map { quantize($0) }
    }

    /// Reconstruct the centroid value for a given code.
    func reconstruct(_ code: UInt8) -> Float {
        centroids[Int(code)]
    }

    // MARK: - Standard Gaussian Lloyd-Max tables
    // From Max (1960) "Quantizing for Minimum Distortion"
    // and Lloyd (1982) "Least Squares Quantization in PCM"

    /// 2-bit (4 levels): MSE distortion ≈ 0.1175
    private static let boundaries2bit: [Float] = [
        -0.9816, 0.0, 0.9816
    ]
    private static let centroids2bit: [Float] = [
        -1.510, -0.4528, 0.4528, 1.510
    ]

    /// 3-bit (8 levels): MSE distortion ≈ 0.03454
    private static let boundaries3bit: [Float] = [
        -1.748, -1.050, -0.501, 0.0, 0.501, 1.050, 1.748
    ]
    private static let centroids3bit: [Float] = [
        -2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152
    ]

    /// 4-bit (16 levels): MSE distortion ≈ 0.009497
    private static let boundaries4bit: [Float] = [
        -2.401, -1.844, -1.437, -1.099, -0.799, -0.521, -0.258, 0.0,
         0.258,  0.521,  0.799,  1.099,  1.437,  1.844,  2.401
    ]
    private static let centroids4bit: [Float] = [
        -2.733, -2.069, -1.618, -1.256, -0.942, -0.657, -0.388, -0.128,
         0.128,  0.388,  0.657,  0.942,  1.256,  1.618,  2.069,  2.733
    ]
}

/// A scaled codebook that applies the dimension-dependent σ = 1/√d factor.
/// In practice, coordinates of a rotated unit vector live in ≈ N(0, 1/d),
/// so we scale the standard Gaussian codebook by σ.
struct ScaledCodebook {
    let base: LloydMaxCodebook
    let sigma: Float
    let scaledBoundaries: [Float]
    let scaledCentroids: [Float]

    init(bitWidth: BitWidth, dim: Int) {
        let b = LloydMaxCodebook(bitWidth: bitWidth)
        let s = 1.0 / sqrtf(Float(dim))
        self.base = b
        self.sigma = s
        self.scaledBoundaries = b.boundaries.map { $0 * s }
        self.scaledCentroids = b.centroids.map { $0 * s }
    }

    func quantize(_ value: Float) -> UInt8 {
        for (i, boundary) in scaledBoundaries.enumerated() {
            if value < boundary { return UInt8(i) }
        }
        return UInt8(scaledBoundaries.count)
    }

    func reconstruct(_ code: UInt8) -> Float {
        scaledCentroids[Int(code)]
    }
}
