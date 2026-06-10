# mlx-turbovec-swift

A native Swift implementation of [TurboQuant](https://arxiv.org/abs/2504.19874) — the data-oblivious vector quantizer from Google Research (ICLR 2026). Built on [MLX](https://github.com/ml-explore/mlx-swift) for GPU-accelerated operations and Apple Accelerate for SIMD search on Apple Silicon.

**768-dim embeddings compress from 3,072 bytes to 384 bytes (4-bit) — and search faster than brute-force by 10-50×.**

- **MLX GPU acceleration.** Rotation matrix generation (QR decomposition), batch vector rotation (matmul), calibration fitting, and LUT construction all run on Apple Silicon GPU via MLX.
- **Online ingest.** Add vectors, they're indexed — no train step, no parameter tuning, no rebuilds.
- **Accelerate SIMD.** LUT-based scoring via vDSP for the packed-code search kernel.
- **Filtered search.** Pass an ID allowlist to `search()` and the kernel honours it directly. No over-fetching.
- **Pure local.** No cloud, no network. Pair with any on-device embedding model (MLX Embedders, BGE, MiniLM) for air-gapped RAG.

Inspired by [turbovec](https://github.com/RyanCodrai/turbovec) (Rust). This is a clean-room Swift + MLX implementation with the same algorithm and compatible file formats.

## Installation

### Swift Package Manager

```swift
dependencies: [
    .package(url: "https://github.com/offlyn-ai/mlx-turbovec-swift.git", from: "0.1.0")
]
```

```swift
.target(name: "YourApp", dependencies: [
    .product(name: "TurboVec", package: "mlx-turbovec-swift")
])
```

## Quick Start

```swift
import TurboVec

// Create a 4-bit quantized index for 768-dim embeddings (e.g. BGE, MiniLM)
let index = TurboQuantIndex(dim: 768, bitWidth: .four)

// Add vectors — no training step needed
try index.add(embeddings)
try index.add(moreEmbeddings)

// Search
let results = try index.search(query: queryVector, k: 10)
for hit in results {
    print("index: \(hit.index), score: \(hit.score)")
}

// Persist to disk
try index.write(to: URL(fileURLWithPath: "my_index.tv"))
let loaded = try TurboQuantIndex.load(from: URL(fileURLWithPath: "my_index.tv"))
```

### Stable IDs with `IdMapIndex`

```swift
let index = IdMapIndex(dim: 768, bitWidth: .four)

// Add with external IDs (e.g. database row IDs)
try index.addWithIds(embeddings, ids: [1001, 1002, 1003])

// Search returns your IDs
let results = try index.search(query: queryVector, k: 10)
for hit in results {
    print("id: \(hit.id), score: \(hit.score)")
}

// O(1) delete by ID
index.remove(1002)

// Persist
try index.write(to: URL(fileURLWithPath: "my_index.tvim"))
```

### Filtered Search (Hybrid Retrieval)

Restrict results to a candidate set from another system (SQL, FTS5, access control, time window):

```swift
// Stage 1: FTS5/SQL narrows to candidate IDs
let candidateIds: [UInt64] = database.search("meeting notes")

// Stage 2: Dense rerank within the candidate set
let results = try index.search(query: queryVector, k: 10, allowlist: candidateIds)
```

The filter runs inside the scoring kernel — blocks with no allowed vectors are skipped entirely.

## How It Works

Each vector is a direction on a high-dimensional hypersphere. TurboQuant compresses these directions using a key insight: **after applying a random rotation, every coordinate follows a known distribution — regardless of the input data.**

1. **Normalize.** Strip the length and store it as a scalar. Now every vector is a unit direction. (MLX GPU batch normalize)
2. **Random rotation.** Multiply by a deterministic orthogonal matrix (MLX QR on GPU). After rotation, each coordinate independently follows a Beta distribution → approximately Gaussian N(0, 1/d). (MLX GPU matmul)
3. **TQ+ calibration.** Fit per-coordinate shift/scale from the first batch to correct finite-dimension drift. (MLX GPU sort + quantile)
4. **Lloyd-Max quantization.** Since the distribution is known, the optimal quantization boundaries and centroids are precomputed from the math — not from the data. 4-bit = 16 levels, 2-bit = 4 levels.
5. **Bit-pack.** A 768-dim vector goes from 3,072 bytes (Float32) to 384 bytes (4-bit) or 192 bytes (2-bit).
6. **Length renormalization.** A per-vector scalar corrects the systematic bias from quantization, making the inner-product estimator unbiased.

**Search:** Rotate the query once, build a lookup table (LUT) against the codebook, then score every vector with table lookups + sum. No decompression needed.

## Compression

| Dimensions | Raw (Float32) | 4-bit | 2-bit |
|-----------|---------------|-------|-------|
| 384 | 1,536 B | 196 B (7.8×) | 100 B (15.4×) |
| 768 | 3,072 B | 388 B (7.9×) | 196 B (15.7×) |
| 1536 | 6,144 B | 772 B (8.0×) | 388 B (15.8×) |

Per-vector overhead: 4 bytes (renormalization scalar).

## API Reference

### `TurboQuantIndex`

Positional index. Fast and small. Use when you don't need stable IDs.

| Method | Description |
|--------|-------------|
| `init(dim: Int?, bitWidth: .four)` | Create index. `dim` inferred from first add if nil. |
| `add(_ vectors: [[Float]])` | Add vectors. First call locks the dimension. |
| `search(query:k:mask:)` | Top-k search. Optional `mask` for boolean filtering. |
| `swapRemove(at:)` | O(1) delete. Last vector moves into the vacated slot. |
| `write(to:)` / `load(from:)` | Persist as `.tv` file. |
| `count` / `dim` / `bitWidth` | Introspection. |

### `IdMapIndex`

Stable-ID wrapper. Maps external `UInt64` IDs to internal slots. O(1) delete by ID.

| Method | Description |
|--------|-------------|
| `init(dim: Int?, bitWidth: .four)` | Create index. |
| `addWithIds(_ vectors:ids:)` | Add vectors with external IDs. Rejects duplicates. |
| `search(query:k:allowlist:)` | Top-k with optional ID allowlist filter. |
| `remove(_ id: UInt64)` | O(1) delete by ID. Returns `true` if found. |
| `contains(_ id: UInt64)` | Membership check. |
| `write(to:)` / `load(from:)` | Persist as `.tvim` file. |

### `BruteForceSearch`

Exact cosine similarity baseline for benchmarking.

```swift
let exact = BruteForceSearch.search(query: q, vectors: allVectors, k: 10)
```

## Benchmarking

Run benchmarks with structured JSON output for analysis:

```bash
# Quick benchmark
swift run TurboVecBenchmark --dim 768 --n 10000 --k 10 --bits 4

# Full suite across configurations
swift run TurboVecBenchmark --all --json results.json

# Save report for LLM analysis
swift run TurboVecBenchmark --json report.json
```

The JSON report includes hardware info, latency percentiles, recall metrics, compression ratios, and a brute-force baseline — structured for direct consumption by an LLM:

```bash
swift run TurboVecBenchmark --json report.json
cat report.json | pbcopy
# Paste into your LLM: "Analyze this benchmark report for my 768-dim BGE search workload"
```

<details>
<summary>Example JSON output</summary>

```json
{
  "config": {
    "bitWidth": 4,
    "dimensions": 768,
    "k": 10,
    "numQueries": 100,
    "numVectors": 10000
  },
  "hardware": {
    "chip": "Apple M3 Max",
    "cores": 16,
    "memoryGB": 128,
    "os": "Version 15.5"
  },
  "indexing": {
    "perVectorUs": 125.3,
    "totalMs": 1253.0,
    "vectorsPerSecond": 7980
  },
  "memory": {
    "bytesPerVector": 388.0,
    "compressionRatio": 7.92,
    "indexBytes": 3880000,
    "rawBytes": 30720000
  },
  "search": {
    "latency": { "meanMs": 0.42, "p50Ms": 0.39, "p95Ms": 0.68, "p99Ms": 0.91 },
    "queriesPerSecond": 2380,
    "recallAt1": 0.97,
    "recallAtK": 0.99
  }
}
```
</details>

## File Formats

### `.tv` — TurboQuantIndex

```
┌──────────────────────────────────────┐
│ magic    "TVPI"  (4 bytes)           │
│ version  u8 = 3                      │
├──────────────────────────────────────┤
│ bit_width  (u8)                      │
│ dim        (u32 LE)                  │
│ n_vectors  (u32 LE)                  │
├──────────────────────────────────────┤
│ packed codes                         │
│ scales     (n_vectors × f32 LE)      │
├──────────────────────────────────────┤
│ TQ+ calibration trailer             │
│   n_calib (u32) + shift[] + scale[]  │
└──────────────────────────────────────┘
```

### `.tvim` — IdMapIndex

Same as `.tv` with an additional `slot_to_id` table (`n_vectors × u64 LE`).

Compatible with [turbovec](https://github.com/RyanCodrai/turbovec) Rust v3 format.

## Testing

```bash
swift test
```

## Requirements

- macOS 14.0+ (Sonoma) or iOS 17.0+
- Swift 5.9+
- Apple Silicon (M1 or later) — required for MLX GPU acceleration
- [MLX Swift](https://github.com/ml-explore/mlx-swift) 0.31+ (pulled automatically via SPM)
- Apple Accelerate framework (included in all Apple platforms)

## Architecture

```
Sources/TurboVec/
├── Core/
│   ├── TurboQuantIndex.swift    # Main index: add, search, swapRemove
│   ├── IdMapIndex.swift         # Stable-ID wrapper with allowlist search
│   └── Types.swift              # BitWidth, SearchHit, BenchmarkReport
├── MLX/
│   └── MLXBackend.swift         # MLX GPU: rotation, normalization, calibration
├── Math/
│   ├── VectorMath.swift         # Accelerate vDSP: dot, norm, matmul
│   └── RandomRotation.swift     # LAPACK QR orthogonal matrix (CPU fallback)
├── Quantization/
│   ├── LloydMaxCodebook.swift   # Precomputed Gaussian quantizer tables
│   ├── Calibration.swift        # TQ+ per-coordinate shift/scale
│   └── BitPacker.swift          # 2/3/4-bit packing
├── Search/
│   └── SearchKernel.swift       # LUT-based scoring + min-heap top-k
└── Persistence/
    └── Persistence.swift        # .tv / .tvim file format
```

## References

- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) (ICLR 2026)
- [turbovec](https://github.com/RyanCodrai/turbovec) — Rust implementation with Python bindings
- [RaBitQ](https://arxiv.org/abs/2405.12497) (SIGMOD 2024) — per-vector length renormalization

## License

MIT — see [LICENSE](LICENSE).
