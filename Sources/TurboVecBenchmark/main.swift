import Foundation
import TurboVec

// MARK: - Benchmark Runner

/// Generates structured JSON benchmark reports that can be parsed by an LLM
/// to understand performance characteristics and frame responses with context.
///
/// Usage:
///   swift run TurboVecBenchmark [--dim 768] [--n 10000] [--queries 100] [--k 10] [--bits 4]
///   swift run TurboVecBenchmark --all  (run full suite)
///   swift run TurboVecBenchmark --json output.json  (save report)

struct BenchmarkRunner {
    let dim: Int
    let nVectors: Int
    let nQueries: Int
    let k: Int
    let bitWidth: BitWidth

    func run() throws -> BenchmarkReport {
        print("╔══════════════════════════════════════════════════════════╗")
        print("║  TurboVec Swift Benchmark                              ║")
        print("╠══════════════════════════════════════════════════════════╣")
        print("║  dim=\(pad(dim, 6))  vectors=\(pad(nVectors, 8))  queries=\(pad(nQueries, 5))  ║")
        print("║  k=\(pad(k, 4))  bits=\(pad(Int(bitWidth.rawValue), 1))  compression=\(pad(compressionLabel, 4))             ║")
        print("╚══════════════════════════════════════════════════════════╝")
        print()

        // Generate random test data
        print("▸ Generating \(nVectors) random vectors (d=\(dim))...")
        var rng = SplitMix64(seed: 42)
        let vectors = generateVectors(n: nVectors, dim: dim, rng: &rng)
        let queries = generateVectors(n: nQueries, dim: dim, rng: &rng)

        // Indexing benchmark
        print("▸ Indexing with \(bitWidth.rawValue)-bit quantization...")
        let index = TurboQuantIndex(dim: dim, bitWidth: bitWidth)
        let indexStart = CFAbsoluteTimeGetCurrent()
        try index.add(vectors)
        let indexMs = (CFAbsoluteTimeGetCurrent() - indexStart) * 1000

        let rawBytes = nVectors * dim * 4
        let indexBytes = index.indexSizeBytes
        print("  ✓ Indexed in \(String(format: "%.1f", indexMs))ms")
        print("  ✓ Raw: \(formatBytes(rawBytes)) → Index: \(formatBytes(indexBytes))")
        print("  ✓ Compression: \(String(format: "%.1f", Double(rawBytes) / Double(indexBytes)))×")
        print()

        // Search benchmark
        print("▸ Running \(nQueries) searches (k=\(k))...")
        var latencies = [Double]()
        var turbovecResults = [[SearchHit]]()

        for query in queries {
            let start = CFAbsoluteTimeGetCurrent()
            let results = try index.search(query: query, k: k)
            let elapsed = (CFAbsoluteTimeGetCurrent() - start) * 1000
            latencies.append(elapsed)
            turbovecResults.append(results)
        }

        let searchStats = computeStats(latencies)
        let qps = 1000.0 / searchStats.meanMs
        print("  ✓ Mean: \(String(format: "%.3f", searchStats.meanMs))ms")
        print("  ✓ P50:  \(String(format: "%.3f", searchStats.p50Ms))ms")
        print("  ✓ P99:  \(String(format: "%.3f", searchStats.p99Ms))ms")
        print("  ✓ QPS:  \(String(format: "%.0f", qps))")
        print()

        // Brute-force baseline for recall measurement
        print("▸ Running brute-force baseline for recall...")
        var bfLatencies = [Double]()
        var recall1Sum = 0.0
        var recallKSum = 0.0

        for (qi, query) in queries.enumerated() {
            let start = CFAbsoluteTimeGetCurrent()
            let exact = BruteForceSearch.search(query: query, vectors: vectors, k: k)
            let elapsed = (CFAbsoluteTimeGetCurrent() - start) * 1000
            bfLatencies.append(elapsed)

            let approx = turbovecResults[qi]
            let (r1, rk) = computeRecall(approximate: approx, exact: exact, k: k)
            recall1Sum += r1
            recallKSum += rk
        }

        let recall1 = recall1Sum / Double(nQueries)
        let recallK = recallKSum / Double(nQueries)
        let bfStats = computeStats(bfLatencies)
        let bfQps = 1000.0 / bfStats.meanMs

        print("  ✓ Recall@1:  \(String(format: "%.4f", recall1))")
        print("  ✓ Recall@\(k): \(String(format: "%.4f", recallK))")
        print("  ✓ Brute-force mean: \(String(format: "%.3f", bfStats.meanMs))ms")
        print("  ✓ Speedup: \(String(format: "%.1f", bfStats.meanMs / searchStats.meanMs))×")
        print()

        // Build report
        let hardware = detectHardware()
        let report = BenchmarkReport(
            hardware: hardware,
            config: BenchmarkReport.TestConfig(
                dimensions: dim, bitWidth: Int(bitWidth.rawValue),
                numVectors: nVectors, numQueries: nQueries, k: k
            ),
            search: BenchmarkReport.SearchResult(
                latency: searchStats, queriesPerSecond: qps,
                recallAt1: recall1, recallAtK: recallK
            ),
            memory: BenchmarkReport.MemoryUsage(
                rawBytes: rawBytes, indexBytes: indexBytes,
                compressionRatio: Double(rawBytes) / Double(indexBytes),
                bytesPerVector: Double(indexBytes) / Double(nVectors)
            ),
            indexing: BenchmarkReport.IndexingResult(
                totalMs: indexMs,
                perVectorUs: indexMs * 1000.0 / Double(nVectors),
                vectorsPerSecond: Double(nVectors) / (indexMs / 1000.0)
            ),
            bruteForceBaseline: BenchmarkReport.SearchResult(
                latency: bfStats, queriesPerSecond: bfQps,
                recallAt1: 1.0, recallAtK: 1.0
            ),
            timestamp: ISO8601DateFormatter().string(from: Date()),
            version: "0.1.0"
        )

        print("════════════════════════════════════════════════════════════")
        print("Summary: \(String(format: "%.1f", Double(rawBytes) / Double(indexBytes)))× compression, " +
              "\(String(format: "%.4f", recall1)) R@1, " +
              "\(String(format: "%.1f", bfStats.meanMs / searchStats.meanMs))× faster than brute-force")
        print("════════════════════════════════════════════════════════════")

        return report
    }

    // MARK: - Helpers

    private var compressionLabel: String {
        let raw = dim * 4
        let compressed = bitWidth.packedByteCount(dim: dim) + 4  // + scale
        return "\(raw / compressed)×"
    }

    private func generateVectors(n: Int, dim: Int, rng: inout SplitMix64) -> [[Float]] {
        (0..<n).map { _ in
            var v = (0..<dim).map { _ -> Float in
                // Box-Muller for Gaussian, then normalize
                let u1 = max(Float(rng.nextUniform()), Float.leastNormalMagnitude)
                let u2 = Float(rng.nextUniform())
                return sqrtf(-2.0 * logf(u1)) * cosf(2.0 * .pi * u2)
            }
            VectorMath.normalize(&v)
            return v
        }
    }

    private func computeRecall(approximate: [SearchHit], exact: [SearchHit], k: Int) -> (Double, Double) {
        let exactSet = Set(exact.prefix(k).map(\.index))
        let approxIndices = approximate.prefix(k).map(\.index)

        // R@1: did we get the top-1 right?
        let r1: Double = (!exact.isEmpty && !approxIndices.isEmpty && approxIndices[0] == exact[0].index) ? 1.0 : 0.0

        // R@k: fraction of true top-k present in approximate top-k
        let overlap = approxIndices.filter { exactSet.contains($0) }.count
        let rk = Double(overlap) / Double(min(k, exact.count))

        return (r1, rk)
    }

    private func computeStats(_ values: [Double]) -> BenchmarkReport.LatencyStats {
        let sorted = values.sorted()
        let n = sorted.count
        return BenchmarkReport.LatencyStats(
            p50Ms: sorted[n / 2],
            p95Ms: sorted[Int(Double(n) * 0.95)],
            p99Ms: sorted[Int(Double(n) * 0.99)],
            meanMs: sorted.reduce(0, +) / Double(n),
            minMs: sorted.first ?? 0,
            maxMs: sorted.last ?? 0
        )
    }

    private func detectHardware() -> BenchmarkReport.HardwareInfo {
        var chip = "Unknown"
        var memGB = 0

        #if arch(arm64)
        chip = sysctlString("machdep.cpu.brand_string") ?? "Apple Silicon"
        #else
        chip = sysctlString("machdep.cpu.brand_string") ?? "x86_64"
        #endif

        memGB = Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024 * 1024))

        return BenchmarkReport.HardwareInfo(
            chip: chip,
            cores: ProcessInfo.processInfo.activeProcessorCount,
            memoryGB: memGB,
            os: ProcessInfo.processInfo.operatingSystemVersionString
        )
    }

    private func sysctlString(_ name: String) -> String? {
        var size = 0
        sysctlbyname(name, nil, &size, nil, 0)
        guard size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        sysctlbyname(name, &buffer, &size, nil, 0)
        return String(cString: buffer)
    }
}

// MARK: - Formatting

private func pad(_ value: Int, _ width: Int) -> String {
    String(value).padding(toLength: width, withPad: " ", startingAt: 0)
}

private func pad(_ value: String, _ width: Int) -> String {
    value.padding(toLength: width, withPad: " ", startingAt: 0)
}

private func formatBytes(_ bytes: Int) -> String {
    if bytes >= 1_073_741_824 { return String(format: "%.1f GB", Double(bytes) / 1_073_741_824) }
    if bytes >= 1_048_576 { return String(format: "%.1f MB", Double(bytes) / 1_048_576) }
    if bytes >= 1024 { return String(format: "%.1f KB", Double(bytes) / 1024) }
    return "\(bytes) B"
}

// MARK: - CLI Entry Point

func main() throws {
    let args = CommandLine.arguments
    let dim = intArg(args, "--dim") ?? 768
    let n = intArg(args, "--n") ?? 10_000
    let queries = intArg(args, "--queries") ?? 100
    let k = intArg(args, "--k") ?? 10
    let bits = intArg(args, "--bits") ?? 4
    let jsonPath = stringArg(args, "--json")
    let runAll = args.contains("--all")

    guard let bitWidth = BitWidth(rawValue: UInt8(bits)) else {
        print("Error: --bits must be 2, 3, or 4")
        exit(1)
    }

    if runAll {
        // Full benchmark suite across configurations
        let configs: [(Int, Int, BitWidth)] = [
            (384, 10_000, .two), (384, 10_000, .four),
            (768, 10_000, .two), (768, 10_000, .four),
            (768, 100_000, .four),
            (1536, 10_000, .two), (1536, 10_000, .four),
        ]
        var reports = [BenchmarkReport]()
        for (d, nv, bw) in configs {
            let runner = BenchmarkRunner(dim: d, nVectors: nv, nQueries: queries, k: k, bitWidth: bw)
            let report = try runner.run()
            reports.append(report)
            print()
        }

        if let jsonPath = jsonPath {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(reports)
            try data.write(to: URL(fileURLWithPath: jsonPath))
            print("Full suite saved to \(jsonPath)")
        }
    } else {
        let runner = BenchmarkRunner(dim: dim, nVectors: n, nQueries: queries, k: k, bitWidth: bitWidth)
        let report = try runner.run()

        if let jsonPath = jsonPath {
            let json = try report.jsonString()
            try json.write(toFile: jsonPath, atomically: true, encoding: .utf8)
            print("\nReport saved to \(jsonPath)")
        }

        // Always print JSON to stdout for piping to an LLM
        print("\n--- JSON Report (pipe to model for analysis) ---")
        print(try report.jsonString())
    }
}

private func intArg(_ args: [String], _ flag: String) -> Int? {
    guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
    return Int(args[idx + 1])
}

private func stringArg(_ args: [String], _ flag: String) -> String? {
    guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

try main()
