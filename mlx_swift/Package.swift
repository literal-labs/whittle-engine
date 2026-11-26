// swift-tools-version: 6.2
// Whittle 9B's MLX folder (whittle-9b-mlx) on MLX Swift: the model (WhittleMLX, the counterpart of the
// folder's whittle_qwen3_5.py) and the bench's measuring binary. Build with
// tools/mlx_bench/setup.sh --swift (xcodebuild: MLX's Metal kernels need it).

import PackageDescription

let package = Package(
    name: "WhittleMLX",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "WhittleMLX", targets: ["WhittleMLX"]),
        .executable(name: "whittle-mlx-bench", targets: ["whittle-mlx-bench"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/ml-explore/mlx-swift-lm",
            revision: "6759555f2bd8f18c242102d73d149efde9f2f2e0")
    ],
    targets: [
        .target(
            name: "WhittleMLX",
            dependencies: [
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]),
        .executableTarget(
            name: "whittle-mlx-bench",
            dependencies: [
                "WhittleMLX",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]),
    ]
)
