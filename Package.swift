// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "mlx-turbovec-swift",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TurboVec", targets: ["TurboVec"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.0"),
    ],
    targets: [
        .target(
            name: "TurboVec",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/TurboVec",
            swiftSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
            ],
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .executableTarget(
            name: "TurboVecBenchmark",
            dependencies: ["TurboVec"],
            path: "Sources/TurboVecBenchmark"
        ),
        .testTarget(
            name: "TurboVecTests",
            dependencies: ["TurboVec"],
            path: "Tests/TurboVecTests"
        ),
    ]
)
