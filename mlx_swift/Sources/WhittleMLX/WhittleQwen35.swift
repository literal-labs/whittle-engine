// Copyright (c) Literal Labs. Literal Labs Non-Production Licence (version 1.0); see LICENSE.md.
// Parts are adapted from mlx-swift-lm's Qwen3.5 model (Copyright (c) 2024 ml-explore, MIT licence).
//
// MLX Swift model for Whittle's ternary-grouped Qwen3.5 (whittle-9b-mlx): the Swift counterpart of
// the pack's whittle_qwen3_5.py, with the same arithmetic and the same Metal kernels.
//
// Per packed linear with input x (bf16, [M, K]):
// 1. rotate each 512-wide block by R = bf16(diag(s) H / sqrt(512));
// 2. code each row: s = 6 * sqrt(sum(x^2) / K) / 127, q = rint(x / s) clamped to +-127;
// 3. acc = q @ W^T with W = T * L (T ternary, L a level per 128-group), as MLX's affine 2-bit
//    quantized matmul: codes T + 1, scales = L, biases = -L;
// 4. y = bf16(acc * s * g) with g the row scale (wscale).
// On the GPU, steps 1-2 are one kernel and, for one row (decode), steps 3-4 another; prefill uses
// MLX's quantized matmul.

import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN

let whittleBlock = 512
let whittleGroup = 128

// MARK: - Configuration

public struct WhittleRotationConfiguration: Codable, Sendable {
    public var block: Int
    public var signs: [Float]
    public var scaleBF16: Float
    public var scaleF32: Float
    public var clipRMS: Float
    public var qmax: Float

    enum CodingKeys: String, CodingKey {
        case block, signs
        case scaleBF16 = "scale_bf16"
        case scaleF32 = "scale_f32"
        case clipRMS = "clip_rms"
        case qmax
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        block = try c.decodeIfPresent(Int.self, forKey: .block) ?? whittleBlock
        signs = try c.decode([Float].self, forKey: .signs)
        scaleBF16 = try c.decode(Float.self, forKey: .scaleBF16)
        scaleF32 = try c.decode(Float.self, forKey: .scaleF32)
        clipRMS = try c.decodeIfPresent(Float.self, forKey: .clipRMS) ?? 6
        qmax = try c.decodeIfPresent(Float.self, forKey: .qmax) ?? 127
    }
}

public struct WhittlePackConfiguration: Codable, Sendable {
    public var format: String
    public var planeRows: Int
    public var mtp: Bool
    public var rotation: WhittleRotationConfiguration

    enum CodingKeys: String, CodingKey {
        case format
        case planeRows = "plane_rows"
        case mtp
        case rotation
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        format = try c.decode(String.self, forKey: .format)
        planeRows = try c.decode(Int.self, forKey: .planeRows)
        mtp = try c.decodeIfPresent(Bool.self, forKey: .mtp) ?? false
        rotation = try c.decode(WhittleRotationConfiguration.self, forKey: .rotation)
    }
}

public struct WhittleTextConfiguration: Codable, Sendable {
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var vocabularySize: Int
    public var fullAttentionInterval: Int
    public var linearNumValueHeads: Int
    public var linearNumKeyHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int
    public var ropeTheta: Float
    public var partialRotaryFactor: Float

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case fullAttentionInterval = "full_attention_interval"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeParameters = "rope_parameters"
    }

    enum RopeKeys: String, CodingKey {
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        fullAttentionInterval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        if c.contains(.ropeParameters) {
            let r = try c.nestedContainer(keyedBy: RopeKeys.self, forKey: .ropeParameters)
            ropeTheta = try r.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000
            partialRotaryFactor = try r.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
        } else {
            ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000
            partialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(hiddenLayers, forKey: .hiddenLayers)
        try c.encode(vocabularySize, forKey: .vocabularySize)
    }
}

public struct WhittleQwen35Configuration: Codable, Sendable {
    public var modelType: String
    public var textConfig: WhittleTextConfiguration
    public var whittle: WhittlePackConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case whittle
    }
}

// MARK: - The rotated int8 code

/// The activation code shared by every packed linear: the 512-block rotation then an int8 code
/// per row. Not a module: it holds the rotation's constants, not checkpoint parameters.
final class WhittleCoder: @unchecked Sendable {
    let signs: MLXArray
    let scaleBF16: Float
    let scaleF32: Float
    let prm: MLXArray
    let c: MLXArray
    let clip: MLXArray
    let qmax: MLXArray

    init(_ r: WhittleRotationConfiguration) {
        signs = MLXArray(r.signs)
        scaleBF16 = r.scaleBF16
        scaleF32 = r.scaleF32
        prm = MLXArray([r.scaleBF16, r.clipRMS, r.qmax])
        c = MLXArray(r.scaleBF16)
        clip = MLXArray(r.clipRMS)
        qmax = MLXArray(r.qmax)
    }

    /// bf16 rows [..., K] -> (q [..., K] bf16 integral, s [..., 1] f32).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let shape = x.shape
        let k = shape[shape.count - 1]
        let nsg = k / whittleBlock
        if whittleStock || k % whittleBlock != 0 || nsg > 32 {
            return codeOps(x)
        }
        let m = x.size / k
        let out = WhittleKernels.shared.code(
            [x.asType(.bfloat16).reshaped(m, k), signs, prm],
            template: [("K", k), ("NSG", nsg)],
            grid: (32 * nsg, m, 1), threadGroup: (32 * nsg, 1, 1),
            outputShapes: [[m, k], [m, 1]], outputDTypes: [.bfloat16, .float32])
        return (out[0].reshaped(shape), out[1].reshaped(Array(shape.dropLast()) + [1]))
    }

    /// The code with MLX ops: the kernel's reference.
    func codeOps(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let shape = x.shape
        let k = shape[shape.count - 1]
        let lead = Array(shape.dropLast())
        let xb = x.asType(.float32).reshaped(lead + [k / whittleBlock, whittleBlock]) * signs
        let xr = (hadamardTransform(xb, scale: 1.0) * c).asType(.bfloat16).asType(.float32)
            .reshaped(shape)
        let ss = (xr * xr).sum(axis: -1, keepDims: true)
        let s = MLX.where(ss .> 0, (clip * sqrt(ss / Float(k))) / qmax, MLXArray.ones(like: ss))
        let q = MLX.clip(MLX.round(xr / s), min: -qmax, max: qmax)
        return (q.asType(.bfloat16), s)
    }
}

/// WHITTLE_MLX_STOCK=1: stock MLX ops only (no custom kernels), as in the Python model.
let whittleStock = ProcessInfo.processInfo.environment["WHITTLE_MLX_STOCK"] == "1"

final class WhittleKernels: Sendable {
    static let shared = WhittleKernels()

    let code: MLXFast.MLXFastKernel
    let qmv: MLXFast.MLXFastKernel
    let unrotate: MLXFast.MLXFastKernel

    private init() {
        // One threadgroup a row, one simdgroup a 512-block, 16 consecutive values a lane: H_16 in
        // registers then H_32 across lanes by simd_shuffle_xor. Then bf16(c * .), the row's sum
        // of squares, s and q, with IEEE divide and sqrt.
        code = MLXFast.metalKernel(
            name: "whittle_code", inputNames: ["x", "signs", "prm"], outputNames: ["q", "s"],
            source: """
                    uint lane = thread_index_in_simdgroup;
                    uint sg = simdgroup_index_in_threadgroup;
                    uint row = threadgroup_position_in_grid.y;
                    threadgroup float part[32];
                    const device bfloat16_t* xr = x + (size_t)row * K + sg * 512 + lane * 16;
                    float v[16];
                    for (uint e = 0; e < 16; e++) v[e] = static_cast<float>(xr[e]) * signs[lane * 16 + e];
                    for (uint h = 1; h < 16; h <<= 1)
                        for (uint e = 0; e < 16; e++)
                            if ((e & h) == 0) { float a = v[e], b = v[e + h]; v[e] = a + b; v[e + h] = a - b; }
                    for (uint m = 1; m < 32; m <<= 1)
                        for (uint e = 0; e < 16; e++) {
                            float p = simd_shuffle_xor(v[e], m);
                            v[e] = (lane & m) ? (p - v[e]) : (v[e] + p);
                        }
                    float ss = 0.0f;
                    for (uint e = 0; e < 16; e++) {
                        v[e] = static_cast<float>(static_cast<bfloat16_t>(v[e] * prm[0]));
                        ss += v[e] * v[e];
                    }
                    ss = simd_sum(ss);
                    if (lane == 0) part[sg] = ss;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = 0.0f;
                    for (uint i = 0; i < NSG; i++) tot += part[i];
                    float sc = tot > 0.0f ? precise::divide(prm[1] * precise::sqrt(precise::divide(tot, (float)K)), prm[2]) : 1.0f;
                    device bfloat16_t* qr = q + (size_t)row * K + sg * 512 + lane * 16;
                    for (uint e = 0; e < 16; e++)
                        qr[e] = static_cast<bfloat16_t>(clamp(rint(precise::divide(v[e], sc)), -prm[2], prm[2]));
                    if (sg == 0 && lane == 0) s[row] = sc;
                """)

        // Decode GEMV of a code row against a packed linear, fused with its output scale: per
        // 128-group acc += (sum_k q_k c_k - sum_k q_k) * L (c = T + 1), out = bf16(acc * s * g).
        // Reads the 2-bit codes and the bf16 levels only (2.125 bits a weight). Every term is an
        // integer (the levels are whole numbers up to 127, the codes int8), so the sums are exact
        // ints, as the engine's: at most 127 * 128 * 127 a group, under 2^31 over a row.
        qmv = MLXFast.metalKernel(
            name: "whittle_qmv", inputNames: ["x", "w", "L", "s", "gs"], outputNames: ["out"],
            source: """
                    uint lane = thread_position_in_threadgroup.x;
                    uint row0 = (threadgroup_position_in_grid.y * TGY + thread_position_in_threadgroup.y) * ROWS;
                    if (row0 >= N) return;
                    constexpr uint W = K / 16;
                    constexpr uint V = W / VW;
                    int acc[ROWS];
                    for (uint r = 0; r < ROWS; r++) acc[r] = 0;
                    for (uint vi = lane; vi < V; vi += 32) {
                        uint wi0 = vi * VW;
                        // codes, levels and activation codes are all integers: an exact integer dot,
                        // each byte's four 2-bit codes masked in place and their place values (1, 4,
                        // 16, 64) shifted out once per sum
                        int xv[16 * VW];
                        int xs = 0;
                        const device bfloat16_t* xp = x + wi0 * 16;
                        for (uint j = 0; j < 16 * VW; j++) { xv[j] = int(static_cast<float>(xp[j])); xs += xv[j]; }
                        uint g = wi0 / 8;
                        for (uint r = 0; r < ROWS; r++) {
                            uint row = row0 + r;
                            const device uchar* wb = (const device uchar*)(w + (size_t)row * W + wi0);
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            for (uint k = 0; k < 4 * VW; k++) {
                                int bt = int(wb[k]);
                                d0 += xv[4 * k] * (bt & 0x03); d1 += xv[4 * k + 1] * (bt & 0x0c);
                                d2 += xv[4 * k + 2] * (bt & 0x30); d3 += xv[4 * k + 3] * (bt & 0xc0);
                            }
                            int d = d0 + (d1 >> 2) + (d2 >> 4) + (d3 >> 6);
                            acc[r] += (d - xs) * int(static_cast<float>(L[(size_t)row * (K / 128) + g]));
                        }
                    }
                    for (uint r = 0; r < ROWS; r++) {
                        int a = simd_sum(acc[r]);
                        if (lane == 0) out[row0 + r] = static_cast<bfloat16_t>((float(a) * s[0]) * gs[row0 + r]);
                    }
                """)

        // Rows in the rotated basis -> bf16 rows, x_j = sum_k y_k R[j, k] per 512-block as a
        // sequential f32 fma over k, as the published embedding table was rendered.
        unrotate = MLXFast.metalKernel(
            name: "whittle_unrotate", inputNames: ["y", "signs", "c"], outputNames: ["out"],
            source: """
                    uint j = thread_position_in_grid.x;
                    uint t = thread_position_in_grid.y;
                    if (j >= D) return;
                    uint b0 = (j / 512) * 512;
                    uint jj = j % 512;
                    float cp = c[0] * signs[jj];
                    const device auto* yr = y + (size_t)t * D + b0;
                    float acc = 0.0f;
                    for (uint k = 0; k < 512; k++) {
                        float r = (popcount(jj & k) & 1) ? -cp : cp;
                        acc = fma(static_cast<float>(yr[k]), r, acc);
                    }
                    out[(size_t)t * D + j] = static_cast<bfloat16_t>(acc);
                """)
    }
}

private let scaleOut: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { acc, s, g in
    ((acc * s) * g).asType(.bfloat16)
}

/// Attention runs at most this many queries less one at a time (see `chunkedCausalAttention`).
let attentionQueryChunk = 1024

/// The decode GEMV's tiling: rows a simdgroup, simdgroups a threadgroup, words a lane's load.
/// WHITTLE_MLX_QMV="rows,tgy,vw" overrides it (for tuning on a new GPU). A lane's load of vw words
/// (16 inputs each) takes one 128-input group's level, so vw must divide 8; any other override is
/// refused (with a message) rather than letting a load span two groups.
let qmvTiling: (Int, Int, Int) = {
    let env = ProcessInfo.processInfo.environment["WHITTLE_MLX_QMV"] ?? ""
    let v = env.split(separator: ",").compactMap { Int($0) }
    if v.count == 3, v[0] > 0, v[1] > 0, v[2] > 0, 8 % v[2] == 0 { return (v[0], v[1], v[2]) }
    if !env.isEmpty {
        FileHandle.standardError.write(
            "WHITTLE_MLX_QMV=\(env) ignored: rows,tgy,vw, all positive, vw dividing 8\n".data(using: .utf8)!)
    }
    return (2, 4, 2)
}()
let qmvRows = qmvTiling.0
let qmvTGY = qmvTiling.1
let qmvVW = qmvTiling.2

// MARK: - Layers

/// A packed ternary linear: `weight` (MLX 2-bit codes T + 1), `scales`/`biases` (L/-L, bf16),
/// `wscale` (g, f32). Called on a code (q, s).
final class WhittleLinear: Module {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let wscale: MLXArray

    init(_ inFeatures: Int, _ outFeatures: Int) {
        weight = MLXArray.zeros([outFeatures, inFeatures / 16], dtype: .uint32)
        scales = MLXArray.zeros([outFeatures, inFeatures / whittleGroup], dtype: .bfloat16)
        biases = MLXArray.zeros([outFeatures, inFeatures / whittleGroup], dtype: .bfloat16)
        wscale = MLXArray.zeros([outFeatures], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ code: (MLXArray, MLXArray)) -> MLXArray {
        let (q, s) = code
        let n = weight.dim(0)
        let k = weight.dim(1) * 16
        if !whittleStock && q.size == k && n % qmvRows == 0 && 8 % qmvVW == 0 && (k / 16) % qmvVW == 0 {
            let y = WhittleKernels.shared.qmv(
                [q.reshaped(k), weight, scales, s.reshaped(1), wscale],
                template: [("N", n), ("K", k), ("ROWS", qmvRows), ("TGY", qmvTGY), ("VW", qmvVW)],
                grid: (32, n / qmvRows, 1), threadGroup: (32, qmvTGY, 1),
                outputShapes: [[n]], outputDTypes: [.bfloat16])[0]
            return y.reshaped(Array(q.shape.dropLast()) + [n])
        }
        let acc = quantizedMatmul(
            q, weight, scales: scales, biases: biases, transpose: true, groupSize: whittleGroup,
            bits: 2)
        return scaleOut(acc, s, wscale)
    }
}

/// The head: a packed linear plus its plane, y[:, rows] += plane(x) in bf16.
final class WhittleHead: Module {
    @ModuleInfo(key: "main") var main: WhittleLinear
    @ModuleInfo(key: "plane") var plane: WhittleLinear
    @ParameterInfo(key: "plane_rows") var planeRows: MLXArray

    init(hidden: Int, vocab: Int, planeRows rows: Int) {
        _main.wrappedValue = WhittleLinear(hidden, vocab)
        _plane.wrappedValue = WhittleLinear(hidden, rows)
        _planeRows.wrappedValue = MLXArray.zeros([rows], dtype: .int32)
        super.init()
    }

    func callAsFunction(_ code: (MLXArray, MLXArray)) -> MLXArray {
        let y = main(code)
        let extra = plane(code)
        return y.at[.ellipsis, planeRows].add(extra)
    }
}

/// The ternary embedding: g * T per 128-group in the rotated basis, rotated back per 512-block.
final class WhittleEmbedding: Module {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let coder: WhittleCoder

    init(vocab: Int, dims: Int, coder: WhittleCoder) {
        weight = MLXArray.zeros([vocab, dims / 16], dtype: .uint32)
        scales = MLXArray.zeros([vocab, dims / whittleGroup], dtype: .bfloat16)
        biases = MLXArray.zeros([vocab, dims / whittleGroup], dtype: .bfloat16)
        self.coder = coder
        super.init()
    }

    func callAsFunction(_ ids: MLXArray) -> MLXArray {
        let shape = ids.shape
        let flat = ids.flattened()
        let y = dequantized(
            weight[flat], scales: scales[flat], biases: biases[flat], groupSize: whittleGroup,
            bits: 2)
        let t = y.dim(0)
        let d = y.dim(1)
        let x = WhittleKernels.shared.unrotate(
            [y, coder.signs, MLXArray([coder.scaleF32])],
            template: [("D", d)], grid: (d, t, 1), threadGroup: (256, 1, 1),
            outputShapes: [[t, d]], outputDTypes: [.bfloat16])[0]
        return x.reshaped(shape + [d])
    }
}

/// bf16(rms_norm(x f32) * (1 + w)); the pack stores 1 + w in f32.
final class WhittleNorm: Module {
    let weight: MLXArray
    let eps: Float

    init(_ dims: Int, eps: Float) {
        weight = MLXArray.ones([dims], dtype: .float32)
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: weight, eps: eps).asType(x.dtype)
    }
}

private let gateMul: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { w, hn, gate in
    let g = gate.asType(.float32)
    return ((w * hn).asType(.float32) * (g * sigmoid(g))).asType(.bfloat16)
}

/// bf16((w * bf16(rms_norm(h))) * silu(f32 gate)); w raw bf16.
final class WhittleGatedNorm: Module {
    let weight: MLXArray
    let eps: Float

    init(_ dims: Int, eps: Float) {
        weight = MLXArray.ones([dims], dtype: .bfloat16)
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ h: MLXArray, gate: MLXArray) -> MLXArray {
        let hn = MLXFast.rmsNorm(h.asType(.float32), weight: MLXArray.mlxNone, eps: eps)
            .asType(.bfloat16)
        return gateMul(weight, hn, gate)
    }
}

private let swiglu: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    g, u in
    let gf = g.asType(.float32)
    return (gf * sigmoid(gf)).asType(.bfloat16) * u
}

private let sigmoidGate: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    o, gate in
    o * sigmoid(gate.asType(.float32)).asType(.bfloat16)
}

final class WhittleAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let qDim: Int
    let kvDim: Int
    let coder: WhittleCoder

    @ModuleInfo(key: "qkv_proj") var qkvProj: WhittleLinear
    @ModuleInfo(key: "o_proj") var oProj: WhittleLinear
    @ModuleInfo(key: "q_norm") var qNorm: WhittleNorm
    @ModuleInfo(key: "k_norm") var kNorm: WhittleNorm
    let rope: RoPELayer

    init(_ a: WhittleTextConfiguration, coder: WhittleCoder) {
        heads = a.attentionHeads
        kvHeads = a.kvHeads
        headDim = a.headDim
        scale = pow(Float(a.headDim), -0.5)
        qDim = heads * headDim * 2
        kvDim = kvHeads * headDim
        self.coder = coder
        _qkvProj.wrappedValue = WhittleLinear(a.hiddenSize, qDim + 2 * kvDim)
        _oProj.wrappedValue = WhittleLinear(heads * headDim, a.hiddenSize)
        _qNorm.wrappedValue = WhittleNorm(headDim, eps: a.rmsNormEps)
        _kNorm.wrappedValue = WhittleNorm(headDim, eps: a.rmsNormEps)
        rope = initializeRope(
            dims: Int(Float(headDim) * a.partialRotaryFactor), base: a.ropeTheta,
            traditional: false, scalingConfig: nil, maxPositionEmbeddings: nil)
        super.init()
    }

    /// The projections up to RoPE: x -> (queries, gate, keys, values), heads leading.
    func project(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)
        let qkv = qkvProj(coder(x))
        let parts = split(qkv, indices: [qDim, qDim + kvDim], axis: -1)
        let qg = split(parts[0].reshaped(B, L, heads, -1), parts: 2, axis: -1)
        let gate = qg[1].reshaped(B, L, -1)
        let queries = qNorm(qg[0]).transposed(0, 2, 1, 3)
        let keys = kNorm(parts[1].reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = parts[2].reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        return (queries, gate, keys, values)
    }

    /// The tail after attention: heads merged, gated, the output projection.
    func output(_ attn: MLXArray, gate: MLXArray) -> MLXArray {
        let out = attn.transposed(0, 2, 1, 3).reshaped(attn.dim(0), attn.dim(2), -1)
        return oProj(coder(sigmoidGate(out, gate)))
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let L = x.dim(1)
        let (q0, gate, k0, values) = project(x)
        var queries = q0
        var keys = k0
        queries = applyRotaryPosition(rope, to: queries, cache: cache)
        keys = applyRotaryPosition(rope, to: keys, cache: cache)
        let attn: MLXArray
        // only a plain cache (or none): the quantized caches' update is their own (and attends through
        // matmuls, not the kernel that fails), so they take attentionWithCacheUpdate
        if L >= attentionQueryChunk, case .causal = mask, cache == nil || cache is KVCacheSimple {
            attn = chunkedCausalAttention(queries, keys, values, cache: cache)
        } else {
            attn = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale,
                mask: mask)
        }
        return output(attn, gate: gate)
    }

    /// Causal attention over 1,024 or more queries, in query chunks of fewer than 1,024 (each
    /// against the keys up to its last row: exact). mlx-swift 0.33.0 builds the kernel MLX picks
    /// for 1,024 or more queries at head dim 256 on GPUs with neural accelerators (M5, A19 Pro) at
    /// run time, and that build fails (fixed in MLX by ml-explore/mlx#4903).
    private func chunkedCausalAttention(
        _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, cache: KVCache?
    ) -> MLXArray {
        var k = keys
        var v = values
        if let cache {
            (k, v) = cache.update(keys: keys, values: values)
        }
        let L = queries.dim(2)
        let past = k.dim(2) - L
        var parts: [MLXArray] = []
        var start = 0
        while start < L {
            let end = min(start + attentionQueryChunk - 1, L)
            parts.append(
                MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., start ..< end, 0...],
                    keys: k[0..., 0..., ..<(past + end), 0...],
                    values: v[0..., 0..., ..<(past + end), 0...],
                    scale: scale, mask: .causal))
            start = end
        }
        return concatenated(parts, axis: 2)
    }
}

/// HF: beta = bf16 sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias) in f32; decay exp(g).
private let deltaGates: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
    args in
    let (a, b, aLog, dtBias) = (args[0], args[1], args[2], args[3])
    let beta = sigmoid(b.asType(.float32)).asType(.bfloat16).asType(.float32)
    let x = a.asType(.float32) + dtBias.asType(.float32)
    let sp = MLX.where(x .> 20, x, log1p(exp(x)))
    let g = -exp(aLog.asType(.float32)) * sp
    return [exp(g), beta]
}

/// HF's l2norm in f32 (eps 1e-6 on sum(x^2)), q also scaled by 1/sqrt(dk).
private let l2Norms: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { args in
    let qf = args[0].asType(.float32)
    let kf = args[1].asType(.float32)
    let qn = qf * rsqrt((qf * qf).sum(axis: -1, keepDims: true) + 1e-6)
    let kn = kf * rsqrt((kf * kf).sum(axis: -1, keepDims: true) + 1e-6)
    return [qn * args[2], kn]
}

final class WhittleGatedDeltaNet: Module {
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int
    let coder: WhittleCoder

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkvz") var inProjQKVZ: WhittleLinear
    @ModuleInfo(key: "in_proj_ba") var inProjBA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: WhittleGatedNorm
    @ModuleInfo(key: "out_proj") var outProj: WhittleLinear

    init(_ a: WhittleTextConfiguration, coder: WhittleCoder) {
        numVHeads = a.linearNumValueHeads
        numKHeads = a.linearNumKeyHeads
        headKDim = a.linearKeyHeadDim
        headVDim = a.linearValueHeadDim
        keyDim = headKDim * numKHeads
        valueDim = headVDim * numVHeads
        convKernelSize = a.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        self.coder = coder
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            stride: 1, padding: 0, dilation: 1, groups: convDim, bias: false)
        _inProjQKVZ.wrappedValue = WhittleLinear(a.hiddenSize, convDim + valueDim)
        _inProjBA.wrappedValue = Linear(a.hiddenSize, 2 * numVHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numVHeads], dtype: .bfloat16)
        _aLog.wrappedValue = MLXArray.zeros([numVHeads], dtype: .bfloat16)
        _norm.wrappedValue = WhittleGatedNorm(headVDim, eps: a.rmsNormEps)
        _outProj.wrappedValue = WhittleLinear(valueDim, a.hiddenSize)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: MambaCache?) -> MLXArray {
        let (out, conv, rec) = forward(x, convState: cache?[0], recState: cache?[1], mask: mask)
        if let cache {
            cache[0] = conv
            cache[1] = rec
            cache.advance(x.dim(1))
        }
        return out
    }

    /// The layer with its state passed in and out: (output, conv state, recurrent state).
    func forward(_ x: MLXArray, convState: MLXArray?, recState: MLXArray?, mask: MLXArray?) -> (
        MLXArray, MLXArray, MLXArray
    ) {
        let B = x.dim(0)
        let S = x.dim(1)
        let qkvz = inProjQKVZ(coder(x))
        let qz = split(qkvz, indices: [convDim], axis: -1)
        var qkv = qz[0]
        let z = qz[1].reshaped(B, S, numVHeads, headVDim)
        let ba = split(inProjBA(x), parts: 2, axis: -1)
        let (b, a) = (ba[0], ba[1])

        let convState =
            convState ?? MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: x.dtype)
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }
        let convInput = concatenated([convState, qkv], axis: 1)
        let newConv = contiguous(convInput[0..., (-(convKernelSize - 1))..., 0...])
        let convOut = silu(conv1d(convInput))

        let qkvSplit = split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q0 = qkvSplit[0].reshaped(B, S, numKHeads, headKDim)
        let k0 = qkvSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = qkvSplit[2].reshaped(B, S, numVHeads, headVDim)
        let qk = l2Norms([q0, k0, MLXArray(pow(Float(headKDim), -0.5))])
        let gates = deltaGates([a, b, aLog, dtBias])
        let state =
            recState ?? MLXArray.zeros([B, numVHeads, headVDim, headKDim], dtype: .float32)
        let (out, newState) = MLXFast.gatedDeltaUpdate(
            queries: qk[0], keys: qk[1], values: v.asType(.float32), gamma: gates[0],
            beta: gates[1], initialState: state, mask: mask)
        let gated = norm(out.asType(.bfloat16), gate: z)
        return (outProj(coder(gated.reshaped(B, S, -1))), newConv, newState)
    }
}

final class WhittleMLP: Module {
    let hidden: Int
    let coder: WhittleCoder
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: WhittleLinear
    @ModuleInfo(key: "down_proj") var downProj: WhittleLinear

    init(dims: Int, hidden: Int, coder: WhittleCoder) {
        self.hidden = hidden
        self.coder = coder
        _gateUpProj.wrappedValue = WhittleLinear(dims, 2 * hidden)
        _downProj.wrappedValue = WhittleLinear(hidden, dims)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gu = split(gateUpProj(coder(x)), indices: [hidden], axis: -1)
        return downProj(coder(swiglu(gu[0], gu[1])))
    }
}

final class WhittleDecoderLayer: Module {
    let isLinear: Bool
    @ModuleInfo(key: "linear_attn") var linearAttn: WhittleGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: WhittleAttention?
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: WhittleNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: WhittleNorm
    @ModuleInfo(key: "mlp") var mlp: WhittleMLP

    init(_ a: WhittleTextConfiguration, isLinear: Bool, coder: WhittleCoder) {
        self.isLinear = isLinear
        if isLinear {
            _linearAttn.wrappedValue = WhittleGatedDeltaNet(a, coder: coder)
        } else {
            _selfAttn.wrappedValue = WhittleAttention(a, coder: coder)
        }
        _inputLayerNorm.wrappedValue = WhittleNorm(a.hiddenSize, eps: a.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = WhittleNorm(a.hiddenSize, eps: a.rmsNormEps)
        _mlp.wrappedValue = WhittleMLP(dims: a.hiddenSize, hidden: a.intermediateSize, coder: coder)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?, cache: KVCache?
    ) -> MLXArray {
        let n = inputLayerNorm(x)
        let r: MLXArray
        if let linearAttn {
            r = linearAttn(n, mask: ssmMask, cache: cache as? MambaCache)
        } else {
            r = selfAttn!(n, mask: attentionMask, cache: cache)
        }
        let h = x + r
        return h + mlp(postAttentionLayerNorm(h))
    }
}

public final class WhittleTextBody: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: WhittleEmbedding
    @ModuleInfo(key: "layers") var layers: [WhittleDecoderLayer]
    @ModuleInfo(key: "norm") var norm: WhittleNorm
    let ssmIdx: Int
    let faIdx: Int

    init(_ a: WhittleTextConfiguration, coder: WhittleCoder) {
        _embedTokens.wrappedValue = WhittleEmbedding(
            vocab: a.vocabularySize, dims: a.hiddenSize, coder: coder)
        _layers.wrappedValue = (0 ..< a.hiddenLayers).map { i in
            WhittleDecoderLayer(
                a, isLinear: (i + 1) % a.fullAttentionInterval != 0, coder: coder)
        }
        _norm.wrappedValue = WhittleNorm(a.hiddenSize, eps: a.rmsNormEps)
        ssmIdx = 0
        faIdx = a.fullAttentionInterval - 1
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let faMask = createAttentionMask(h: h, cache: cache?[faIdx])
        let ssmMask = createSSMMask(h: h, cache: cache?[ssmIdx] as? MambaCache)
        for (i, layer) in layers.enumerated() {
            h = layer(h, attentionMask: faMask, ssmMask: ssmMask, cache: cache?[i])
        }
        return norm(h)
    }
}

public final class WhittleTextModel: Module {
    @ModuleInfo(key: "model") var model: WhittleTextBody
    @ModuleInfo(key: "lm_head") var lmHead: WhittleHead
    let coder: WhittleCoder

    init(_ a: WhittleTextConfiguration, coder: WhittleCoder, planeRows: Int) {
        _model.wrappedValue = WhittleTextBody(a, coder: coder)
        _lmHead.wrappedValue = WhittleHead(
            hidden: a.hiddenSize, vocab: a.vocabularySize, planeRows: planeRows)
        self.coder = coder
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        return lmHead(coder(model(inputs, cache: cache)))
    }
}

// MARK: - Model

/// Whittle's ternary-grouped Qwen3.5, the text model of a whittle-9b-mlx pack.
public final class WhittleQwen35Model: Module, LLMModel {
    public let configuration: WhittleQwen35Configuration
    @ModuleInfo(key: "language_model") var languageModel: WhittleTextModel
    let coder: WhittleCoder

    public init(_ configuration: WhittleQwen35Configuration) {
        self.configuration = configuration
        let coder = WhittleCoder(configuration.whittle.rotation)
        self.coder = coder
        _languageModel.wrappedValue = WhittleTextModel(
            configuration.textConfig, coder: coder, planeRows: configuration.whittle.planeRows)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.model.layers.map { layer in
            layer.isLinear ? MambaCache() : try makeAttentionKVCache(parameters: parameters)
        }
    }

    public var loraLayers: [Module] { languageModel.model.layers }
    public var loraDefaultKeys: [String] { [] }

    /// Fuses the linears that share an input (one code, one matmul): q/k/v, the DeltaNet's
    /// qkv/z (and its dense b/a), the MLP's gate/up; renames the head's own tensors to
    /// `lm_head.main`; drops the multi-token-prediction head, which this model does not run.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights.filter { !$0.key.hasPrefix("mtp.") }
        let parts = ["weight", "scales", "biases", "wscale"]

        func fuse(_ dst: String, _ srcs: [String]) {
            guard srcs.allSatisfy({ out["\($0).weight"] != nil }) else { return }
            for part in parts {
                out["\(dst).\(part)"] = concatenated(
                    srcs.map { out.removeValue(forKey: "\($0).\(part)")! }, axis: 0)
            }
        }

        let prefix = "language_model.model.layers"
        for i in 0 ..< configuration.textConfig.hiddenLayers {
            let p = "\(prefix).\(i)"
            fuse("\(p).self_attn.qkv_proj", ["q", "k", "v"].map { "\(p).self_attn.\($0)_proj" })
            fuse(
                "\(p).linear_attn.in_proj_qkvz",
                ["\(p).linear_attn.in_proj_qkv", "\(p).linear_attn.in_proj_z"])
            fuse("\(p).mlp.gate_up_proj", ["\(p).mlp.gate_proj", "\(p).mlp.up_proj"])
            let bk = "\(p).linear_attn.in_proj_b.weight"
            let ak = "\(p).linear_attn.in_proj_a.weight"
            if let b = out.removeValue(forKey: bk), let a = out.removeValue(forKey: ak) {
                out["\(p).linear_attn.in_proj_ba.weight"] = concatenated([b, a], axis: 0)
            }
        }
        let head = "language_model.lm_head"
        if out["\(head).weight"] != nil {
            for part in parts {
                out["\(head).main.\(part)"] = out.removeValue(forKey: "\(head).\(part)")
            }
        }
        return out
    }
}

// MARK: - Registration

/// Whether a `config.json` is a Whittle pack's.
public func isWhittlePack(_ data: Data) -> Bool {
    guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
        let w = obj["whittle"] as? [String: Any]
    else { return false }
    return (w["format"] as? String) == "whittle-ternary-grouped"
}

public enum WhittleMLX {
    /// Registers the Whittle model with `LLMTypeRegistry.shared`. Whittle packs keep the
    /// `qwen3_5` model type (so Python mlx-lm loads them through the pack's own model file), so
    /// this takes over `qwen3_5` and hands every config without the pack's `whittle` key back to
    /// the stock Qwen3.5 model.
    public static func register() async {
        await LLMTypeRegistry.shared.registerModelType("qwen3_5") { data in
            let decoder = JSONDecoder()
            if isWhittlePack(data) {
                return WhittleQwen35Model(
                    try decoder.decode(WhittleQwen35Configuration.self, from: data))
            }
            return Qwen35Model(try decoder.decode(Qwen35Configuration.self, from: data))
        }
    }

    /// Qwen3.5-9B's model-card sampling, the default in every Whittle runtime: thinking mode
    /// temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.5; `thinking: false`
    /// gives the card's non-thinking settings (0.7, 0.8, 20, 0, 1.5). The folder's
    /// generation_config.json gives mlx-swift-lm the first three (`ModelContainer`'s
    /// `defaultGenerateParameters`) but cannot carry the presence penalty.
    public static func cardParameters(thinking: Bool = true, maxTokens: Int? = nil) -> GenerateParameters {
        GenerateParameters(
            maxTokens: maxTokens, temperature: thinking ? 1.0 : 0.7, topP: thinking ? 0.95 : 0.8,
            topK: 20, minP: 0, presencePenalty: 1.5)
    }
}
