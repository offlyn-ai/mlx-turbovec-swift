import Foundation

/// Quantization bit width. Determines compression ratio and recall trade-off.
public enum BitWidth: UInt8, Sendable, Codable {
    case two = 2
    case three = 3
    case four = 4

    /// Number of quantization levels (2^bitWidth).
    public var levels: Int { 1 << Int(rawValue) }

    /// Bytes required to store `dim` quantized coordinates.
    public func packedByteCount(dim: Int) -> Int {
        switch self {
        case .two:   return (dim + 3) / 4    // 4 codes per byte
        case .three: return (dim * 3 + 7) / 8 // 3 bits per code
        case .four:  return (dim + 1) / 2    // 2 codes per byte
        }
    }
}

/// A single search result with score and positional index.
public struct SearchHit: Sendable {
    public let index: Int
    public let score: Float

    public init(index: Int, score: Float) {
        self.index = index
        self.score = score
    }
}

/// A search result with an external ID.
public struct IdSearchHit: Sendable {
    public let id: UInt64
    public let score: Float

    public init(id: UInt64, score: Float) {
        self.id = id
        self.score = score
    }
}

/// File format magic bytes.
enum FileMagic {
    static let turboQuant: [UInt8] = [0x54, 0x56, 0x50, 0x49] // "TVPI"
    static let idMap: [UInt8]      = [0x54, 0x56, 0x49, 0x4D] // "TVIM"
    static let formatVersion: UInt8 = 3
}

/// Errors thrown by TurboVec operations.
public enum TurboVecError: Error, LocalizedError, Sendable {
    case dimensionMismatch(expected: Int, got: Int)
    case emptyInput
    case invalidBitWidth
    case duplicateId(UInt64)
    case unknownId(UInt64)
    case corruptFile(String)
    case notCommitted
    case nonFiniteValue

    public var errorDescription: String? {
        switch self {
        case .dimensionMismatch(let expected, let got):
            return "Dimension mismatch: expected \(expected), got \(got)"
        case .emptyInput:
            return "Input vectors array is empty"
        case .invalidBitWidth:
            return "Bit width must be 2, 3, or 4"
        case .duplicateId(let id):
            return "Duplicate ID: \(id)"
        case .unknownId(let id):
            return "Unknown ID: \(id)"
        case .corruptFile(let detail):
            return "Corrupt file: \(detail)"
        case .notCommitted:
            return "Index has no vectors yet; dimension is uncommitted"
        case .nonFiniteValue:
            return "Input contains NaN or Inf values"
        }
    }
}

/// Structured benchmark result for LLM-parseable output.
public struct BenchmarkReport: Codable, Sendable {
    public struct HardwareInfo: Codable, Sendable {
        public let chip: String
        public let cores: Int
        public let memoryGB: Int
        public let os: String
        public init(chip: String, cores: Int, memoryGB: Int, os: String) {
            self.chip = chip; self.cores = cores; self.memoryGB = memoryGB; self.os = os
        }
    }

    public struct TestConfig: Codable, Sendable {
        public let dimensions: Int
        public let bitWidth: Int
        public let numVectors: Int
        public let numQueries: Int
        public let k: Int
        public init(dimensions: Int, bitWidth: Int, numVectors: Int, numQueries: Int, k: Int) {
            self.dimensions = dimensions; self.bitWidth = bitWidth
            self.numVectors = numVectors; self.numQueries = numQueries; self.k = k
        }
    }

    public struct LatencyStats: Codable, Sendable {
        public let p50Ms: Double
        public let p95Ms: Double
        public let p99Ms: Double
        public let meanMs: Double
        public let minMs: Double
        public let maxMs: Double
        public init(p50Ms: Double, p95Ms: Double, p99Ms: Double, meanMs: Double, minMs: Double, maxMs: Double) {
            self.p50Ms = p50Ms; self.p95Ms = p95Ms; self.p99Ms = p99Ms
            self.meanMs = meanMs; self.minMs = minMs; self.maxMs = maxMs
        }
    }

    public struct SearchResult: Codable, Sendable {
        public let latency: LatencyStats
        public let queriesPerSecond: Double
        public let recallAt1: Double
        public let recallAtK: Double
        public init(latency: LatencyStats, queriesPerSecond: Double, recallAt1: Double, recallAtK: Double) {
            self.latency = latency; self.queriesPerSecond = queriesPerSecond
            self.recallAt1 = recallAt1; self.recallAtK = recallAtK
        }
    }

    public struct MemoryUsage: Codable, Sendable {
        public let rawBytes: Int
        public let indexBytes: Int
        public let compressionRatio: Double
        public let bytesPerVector: Double
        public init(rawBytes: Int, indexBytes: Int, compressionRatio: Double, bytesPerVector: Double) {
            self.rawBytes = rawBytes; self.indexBytes = indexBytes
            self.compressionRatio = compressionRatio; self.bytesPerVector = bytesPerVector
        }
    }

    public struct IndexingResult: Codable, Sendable {
        public let totalMs: Double
        public let perVectorUs: Double
        public let vectorsPerSecond: Double
        public init(totalMs: Double, perVectorUs: Double, vectorsPerSecond: Double) {
            self.totalMs = totalMs; self.perVectorUs = perVectorUs; self.vectorsPerSecond = vectorsPerSecond
        }
    }

    public let hardware: HardwareInfo
    public let config: TestConfig
    public let search: SearchResult
    public let memory: MemoryUsage
    public let indexing: IndexingResult
    public let bruteForceBaseline: SearchResult?
    public let timestamp: String
    public let version: String

    public init(hardware: HardwareInfo, config: TestConfig, search: SearchResult,
                memory: MemoryUsage, indexing: IndexingResult,
                bruteForceBaseline: SearchResult?, timestamp: String, version: String) {
        self.hardware = hardware; self.config = config; self.search = search
        self.memory = memory; self.indexing = indexing
        self.bruteForceBaseline = bruteForceBaseline
        self.timestamp = timestamp; self.version = version
    }

    public func jsonString() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        return String(data: data, encoding: .utf8) ?? "{}"
    }
}
