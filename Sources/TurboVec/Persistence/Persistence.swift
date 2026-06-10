import Foundation

/// File format reader/writer for `.tv` (TurboQuantIndex) and `.tvim` (IdMapIndex).
///
/// Compatible with turbovec Rust v3 format:
/// ```
/// .tv:   [TVPI][v3][bit_width][dim][n_vectors][codes][scales][TQ+ trailer]
/// .tvim: [TVIM][v3][bit_width][dim][n_vectors][codes][scales][TQ+ trailer][slot_to_id]
/// ```
enum Persistence {

    // MARK: - TurboQuantIndex (.tv)

    static func writeTurboQuant(_ index: TurboQuantIndex) throws -> Data {
        writeCore(index, magic: FileMagic.turboQuant)
    }

    static func readTurboQuant(_ data: Data) throws -> TurboQuantIndex {
        var offset = 0
        try validateMagic(data, expected: FileMagic.turboQuant, at: &offset)

        let (bitWidth, dim, nVectors) = try readHeader(data, at: &offset)

        if dim == 0 && nVectors == 0 {
            return TurboQuantIndex(dim: nil, bitWidth: bitWidth)
        }

        let (codes, scales, calibration) = try readPayload(
            data, at: &offset, bitWidth: bitWidth, dim: dim, nVectors: nVectors
        )

        let index = TurboQuantIndex(dim: dim, bitWidth: bitWidth)
        index.packedCodes = codes
        index.scales = scales
        index.count = nVectors
        if let cal = calibration { index.calibration = cal }
        return index
    }

    // MARK: - IdMapIndex (.tvim)

    static func writeIdMap(_ index: IdMapIndex) throws -> Data {
        var data = writeCore(index.inner, magic: FileMagic.idMap)
        for id in index.slotToId {
            appendUInt64(&data, id)
        }
        return data
    }

    static func readIdMap(_ data: Data) throws -> IdMapIndex {
        var offset = 0
        try validateMagic(data, expected: FileMagic.idMap, at: &offset)

        let (bitWidth, dim, nVectors) = try readHeader(data, at: &offset)

        if dim == 0 && nVectors == 0 {
            return IdMapIndex(dim: nil, bitWidth: bitWidth)
        }

        let (codes, scales, calibration) = try readPayload(
            data, at: &offset, bitWidth: bitWidth, dim: dim, nVectors: nVectors
        )

        // slot_to_id table
        guard offset + nVectors * 8 <= data.count else {
            throw TurboVecError.corruptFile("Truncated slot_to_id table")
        }
        var slotToId = [UInt64](repeating: 0, count: nVectors)
        for i in 0..<nVectors {
            slotToId[i] = readUInt64(data, at: &offset)
        }
        guard Set(slotToId).count == nVectors else {
            throw TurboVecError.corruptFile("Duplicate IDs in slot_to_id")
        }

        let inner = TurboQuantIndex(dim: dim, bitWidth: bitWidth)
        inner.packedCodes = codes
        inner.scales = scales
        inner.count = nVectors
        if let cal = calibration { inner.calibration = cal }

        return IdMapIndex(inner: inner, slotToId: slotToId)
    }

    // MARK: - Shared core

    private static func writeCore(_ index: TurboQuantIndex, magic: [UInt8]) -> Data {
        let dim = index.dim ?? 0
        var data = Data()

        data.append(contentsOf: magic)
        data.append(FileMagic.formatVersion)

        data.append(index.bitWidth.rawValue)
        appendUInt32(&data, UInt32(dim))
        appendUInt32(&data, UInt32(index.count))

        if index.count == 0 && dim == 0 {
            appendUInt32(&data, 0) // n_calib = 0
            return data
        }

        data.append(contentsOf: index.packedCodes)
        for s in index.scales { appendFloat32(&data, s) }

        if let cal = index.calibration {
            appendUInt32(&data, UInt32(dim))
            for s in cal.shift { appendFloat32(&data, s) }
            for s in cal.scale { appendFloat32(&data, s) }
        } else {
            appendUInt32(&data, 0)
        }

        return data
    }

    // MARK: - Read helpers

    private static func validateMagic(_ data: Data, expected: [UInt8], at offset: inout Int) throws {
        guard data.count >= 5 else { throw TurboVecError.corruptFile("File too small") }
        let magic = [UInt8](data[0..<4])
        guard magic == expected else {
            let got = String(bytes: magic, encoding: .ascii) ?? "????"
            let exp = String(bytes: expected, encoding: .ascii) ?? "????"
            throw TurboVecError.corruptFile("Invalid magic: expected \(exp), got \(got)")
        }
        offset = 4
        let version = data[offset]; offset += 1
        guard version == FileMagic.formatVersion else {
            throw TurboVecError.corruptFile("Unsupported version \(version)")
        }
    }

    private static func readHeader(_ data: Data, at offset: inout Int) throws
        -> (bitWidth: BitWidth, dim: Int, nVectors: Int)
    {
        guard offset + 9 <= data.count else {
            throw TurboVecError.corruptFile("Truncated header")
        }
        guard let bitWidth = BitWidth(rawValue: data[offset]) else {
            throw TurboVecError.corruptFile("Invalid bit_width \(data[offset])")
        }
        offset += 1
        let dim = Int(readUInt32(data, at: &offset))
        let nVectors = Int(readUInt32(data, at: &offset))

        if dim != 0 {
            guard dim > 0 && dim % 8 == 0 && dim <= 65536 else {
                throw TurboVecError.corruptFile("Invalid dim \(dim)")
            }
        }
        return (bitWidth, dim, nVectors)
    }

    private static func readPayload(
        _ data: Data, at offset: inout Int,
        bitWidth: BitWidth, dim: Int, nVectors: Int
    ) throws -> (codes: [UInt8], scales: [Float], calibration: TQPlusCalibration?) {

        let bpv = bitWidth.packedByteCount(dim: dim)
        let codesSize = bpv * nVectors
        guard offset + codesSize <= data.count else {
            throw TurboVecError.corruptFile("Truncated codes")
        }
        let codes = [UInt8](data[offset..<offset + codesSize])
        offset += codesSize

        guard offset + nVectors * 4 <= data.count else {
            throw TurboVecError.corruptFile("Truncated scales")
        }
        var scales = [Float](repeating: 0, count: nVectors)
        for i in 0..<nVectors { scales[i] = readFloat32(data, at: &offset) }

        guard offset + 4 <= data.count else {
            throw TurboVecError.corruptFile("Truncated TQ+ trailer")
        }
        let nCalib = Int(readUInt32(data, at: &offset))
        var calibration: TQPlusCalibration?
        if nCalib > 0 {
            guard nCalib == dim else {
                throw TurboVecError.corruptFile("nCalib (\(nCalib)) != dim (\(dim))")
            }
            guard offset + dim * 8 <= data.count else {
                throw TurboVecError.corruptFile("Truncated calibration data")
            }
            var shift = [Float](repeating: 0, count: dim)
            var scale = [Float](repeating: 0, count: dim)
            for i in 0..<dim { shift[i] = readFloat32(data, at: &offset) }
            for i in 0..<dim { scale[i] = readFloat32(data, at: &offset) }
            calibration = TQPlusCalibration(shift: shift, scale: scale)
        }

        return (codes, scales, calibration)
    }

    // MARK: - Binary primitives

    private static func appendUInt32(_ data: inout Data, _ value: UInt32) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func appendUInt64(_ data: inout Data, _ value: UInt64) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func appendFloat32(_ data: inout Data, _ value: Float) {
        var v = value.bitPattern.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func readUInt32(_ data: Data, at offset: inout Int) -> UInt32 {
        let v = data[offset..<offset + 4].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        offset += 4
        return UInt32(littleEndian: v)
    }

    private static func readUInt64(_ data: Data, at offset: inout Int) -> UInt64 {
        let v = data[offset..<offset + 8].withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        offset += 8
        return UInt64(littleEndian: v)
    }

    private static func readFloat32(_ data: Data, at offset: inout Int) -> Float {
        let bits = data[offset..<offset + 4].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        offset += 4
        return Float(bitPattern: UInt32(littleEndian: bits))
    }
}
