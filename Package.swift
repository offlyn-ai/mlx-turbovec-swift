// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "turbovec-swift",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TurboVec", targets: ["TurboVec"]),
    ],
    targets: [
        .target(
            name: "TurboVec",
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
