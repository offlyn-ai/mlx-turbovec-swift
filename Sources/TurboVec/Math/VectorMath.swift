import Accelerate
import Foundation

/// Accelerate-backed vector math operations.
public enum VectorMath {

    /// Dot product of two Float vectors using vDSP.
    static func dotProduct(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, count: Int) -> Float {
        var result: Float = 0
        vDSP_dotpr(a, 1, b, 1, &result, vDSP_Length(count))
        return result
    }

    /// Dot product of two [Float] arrays.
    static func dotProduct(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        return a.withUnsafeBufferPointer { aBuf in
            b.withUnsafeBufferPointer { bBuf in
                dotProduct(aBuf.baseAddress!, bBuf.baseAddress!, count: a.count)
            }
        }
    }

    /// L2 norm of a vector.
    static func l2Norm(_ v: UnsafePointer<Float>, count: Int) -> Float {
        var sumSq: Float = 0
        vDSP_svesq(v, 1, &sumSq, vDSP_Length(count))
        return sqrtf(sumSq)
    }

    /// L2 norm of an array.
    static func l2Norm(_ v: [Float]) -> Float {
        v.withUnsafeBufferPointer { buf in
            l2Norm(buf.baseAddress!, count: v.count)
        }
    }

    /// Normalize a vector in place, returning the original norm.
    @discardableResult
    public static func normalize(_ v: inout [Float]) -> Float {
        let norm = l2Norm(v)
        guard norm > 0 else { return 0 }
        var divisor = norm
        vDSP_vsdiv(v, 1, &divisor, &v, 1, vDSP_Length(v.count))
        return norm
    }

    /// Matrix-vector multiply: result = matrix @ vector (row-major matrix).
    /// matrix is [rows x cols], vector is [cols], result is [rows].
    static func matVecMultiply(
        matrix: UnsafePointer<Float>,
        vector: UnsafePointer<Float>,
        result: UnsafeMutablePointer<Float>,
        rows: Int,
        cols: Int
    ) {
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans,
            Int32(rows), Int32(cols),
            1.0, matrix, Int32(cols),
            vector, 1,
            0.0, result, 1
        )
    }

    /// Matrix-vector multiply with array inputs.
    static func matVecMultiply(matrix: [Float], vector: [Float], rows: Int, cols: Int) -> [Float] {
        precondition(matrix.count == rows * cols)
        precondition(vector.count == cols)
        var result = [Float](repeating: 0, count: rows)
        matrix.withUnsafeBufferPointer { mBuf in
            vector.withUnsafeBufferPointer { vBuf in
                result.withUnsafeMutableBufferPointer { rBuf in
                    matVecMultiply(
                        matrix: mBuf.baseAddress!,
                        vector: vBuf.baseAddress!,
                        result: rBuf.baseAddress!,
                        rows: rows, cols: cols
                    )
                }
            }
        }
        return result
    }

    /// Element-wise multiply-add: result[i] += a[i] * b[i].
    static func multiplyAdd(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>,
                            result: UnsafeMutablePointer<Float>, count: Int) {
        vDSP_vma(a, 1, b, 1, result, 1, result, 1, vDSP_Length(count))
    }

    /// Validate that all values are finite (no NaN/Inf).
    static func validateFinite(_ v: [Float]) -> Bool {
        for val in v {
            if !val.isFinite || abs(val) >= 1e16 { return false }
        }
        return true
    }
}
