import Foundation

/// Packs and unpacks quantized codes into compact byte arrays.
enum BitPacker {

    // MARK: - 4-bit packing (2 codes per byte)

    /// Pack 4-bit codes: each byte holds two codes (high nibble, low nibble).
    static func pack4bit(_ codes: [UInt8]) -> [UInt8] {
        let byteCount = (codes.count + 1) / 2
        var packed = [UInt8](repeating: 0, count: byteCount)
        for i in stride(from: 0, to: codes.count - 1, by: 2) {
            packed[i / 2] = (codes[i] << 4) | (codes[i + 1] & 0x0F)
        }
        if codes.count.isMultiple(of: 2) == false {
            packed[byteCount - 1] = codes[codes.count - 1] << 4
        }
        return packed
    }

    /// Unpack 4-bit codes.
    static func unpack4bit(_ packed: [UInt8], count: Int) -> [UInt8] {
        var codes = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            let byteIdx = i / 2
            if i.isMultiple(of: 2) {
                codes[i] = packed[byteIdx] >> 4
            } else {
                codes[i] = packed[byteIdx] & 0x0F
            }
        }
        return codes
    }

    // MARK: - 2-bit packing (4 codes per byte)

    /// Pack 2-bit codes: each byte holds four codes.
    static func pack2bit(_ codes: [UInt8]) -> [UInt8] {
        let byteCount = (codes.count + 3) / 4
        var packed = [UInt8](repeating: 0, count: byteCount)
        for i in 0..<codes.count {
            let byteIdx = i / 4
            let shift = 6 - (i % 4) * 2
            packed[byteIdx] |= (codes[i] & 0x03) << shift
        }
        return packed
    }

    /// Unpack 2-bit codes.
    static func unpack2bit(_ packed: [UInt8], count: Int) -> [UInt8] {
        var codes = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            let byteIdx = i / 4
            let shift = 6 - (i % 4) * 2
            codes[i] = (packed[byteIdx] >> shift) & 0x03
        }
        return codes
    }

    // MARK: - 3-bit packing (8 codes per 3 bytes)

    /// Pack 3-bit codes into a byte stream.
    static func pack3bit(_ codes: [UInt8]) -> [UInt8] {
        let byteCount = (codes.count * 3 + 7) / 8
        var packed = [UInt8](repeating: 0, count: byteCount)
        var bitPos = 0
        for code in codes {
            let byteIdx = bitPos / 8
            let bitOffset = bitPos % 8
            packed[byteIdx] |= (code & 0x07) << bitOffset
            if bitOffset > 5 {
                // Spills into next byte
                packed[byteIdx + 1] |= (code & 0x07) >> (8 - bitOffset)
            }
            bitPos += 3
        }
        return packed
    }

    /// Unpack 3-bit codes.
    static func unpack3bit(_ packed: [UInt8], count: Int) -> [UInt8] {
        var codes = [UInt8](repeating: 0, count: count)
        var bitPos = 0
        for i in 0..<count {
            let byteIdx = bitPos / 8
            let bitOffset = bitPos % 8
            var value = (packed[byteIdx] >> bitOffset) & 0x07
            if bitOffset > 5, byteIdx + 1 < packed.count {
                value |= (packed[byteIdx + 1] << (8 - bitOffset)) & 0x07
            }
            codes[i] = value
            bitPos += 3
        }
        return codes
    }

    // MARK: - Unified interface

    /// Pack codes for the given bit width.
    static func pack(_ codes: [UInt8], bitWidth: BitWidth) -> [UInt8] {
        switch bitWidth {
        case .two:   return pack2bit(codes)
        case .three: return pack3bit(codes)
        case .four:  return pack4bit(codes)
        }
    }

    /// Unpack codes for the given bit width.
    static func unpack(_ packed: [UInt8], count: Int, bitWidth: BitWidth) -> [UInt8] {
        switch bitWidth {
        case .two:   return unpack2bit(packed, count: count)
        case .three: return unpack3bit(packed, count: count)
        case .four:  return unpack4bit(packed, count: count)
        }
    }
}
