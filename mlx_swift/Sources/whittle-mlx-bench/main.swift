// Copyright (c) Literal Labs. Literal Labs Non-Production Licence (version 1.0); see LICENSE.md.
//
// One measurement of an MLX pack on MLX Swift, the counterpart of mlx_bench.py's child: load the
// pack, a warm-up (64-token prompt, 16 tokens), then each prompt in turn, timed as mlx-lm's
// stream_generate times it (greedy, end of sequence suppressed, the prompt prefilled in 2,048-token
// steps and the decode pipelined one token ahead). Prints one JSON line.
//
//   whittle-mlx-bench <pack dir> <job.json>
//     job: {"N": tokens to decode, "prompts": [[ids...], ...], "prefill_step": 2048} (the first prompt
//     is the warm-up; prefill_step is optional)
//   whittle-mlx-bench <pack dir> --argmax <ids.json>
//     prints the argmax at every position of one forward over ids (the parity check)
//   whittle-mlx-bench <pack dir> --greedy <ids.json> <N>
//     prints a greedy reply of up to N tokens to the prompt ids, through its end of sequence
//   whittle-mlx-bench <pack dir> --prompts <prompts.jsonl | -> [prefill step]
//     the model loaded once, then each line in turn, {"ids": [...], "n": tokens}, read as it arrives (- is
//     stdin, so a caller can send one prompt at a time): its prompt ids already through the chat template,
//     generated as a job's prompts are (greedy, end of sequence suppressed, prefill in 512-token steps,
//     mlx-swift-lm's default), one JSON line out per prompt, flushed: prompt and generated tokens, prefill
//     (to the first token) and decode (first to last token) seconds, and wall-clock start, first-token and
//     end times in Unix seconds, to line up with a power log

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import WhittleMLX

struct NoTokenizer: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

struct NoTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer { NoTokenizer() }
}

struct Job: Decodable {
    var N: Int
    var prompts: [[Int32]]
    var prefill_step: Int?
}

/// mlx-lm's stream_generate default; mlx-swift-lm's own generate uses 512.
let defaultPrefillStep = 2048

func eosIds(_ dir: URL) -> [Int32] {
    guard let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
        let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return [] }
    var ids = Set<Int>()
    for v in [obj["eos_token_id"], (obj["text_config"] as? [String: Any])?["eos_token_id"]] {
        if let i = v as? Int { ids.insert(i) }
        if let a = v as? [Int] { ids.formUnion(a) }
    }
    if let g = try? Data(contentsOf: dir.appendingPathComponent("generation_config.json")),
        let o = try? JSONSerialization.jsonObject(with: g) as? [String: Any]
    {
        if let i = o["eos_token_id"] as? Int { ids.insert(i) }
        if let a = o["eos_token_id"] as? [Int] { ids.formUnion(a) }
    }
    return ids.sorted().map { Int32($0) }
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

/// One generation, as mlx-lm's generate_step and stream_generate run and time it.
func run(
    _ model: any LanguageModel, prompt: [Int32], N: Int, eos: MLXArray,
    prefillStep: Int = defaultPrefillStep
) throws -> [String:
    Double]
{
    Memory.clearCache()
    Memory.peakMemory = 0
    let t0 = now()
    let wall0 = Date().timeIntervalSince1970  // t0 in Unix seconds: the uptime clock's times as wall-clock ones
    let cache = try model.newCache(parameters: nil)
    var p = MLXArray(prompt)

    func step(_ tokens: MLXArray) -> (MLXArray, MLXArray) {
        var logits = model(tokens[.newAxis], cache: cache)[0..., -1, 0...]
        logits = logits.at[.ellipsis, eos].add(-Float.infinity)
        let logprobs = logits - logSumExp(logits, keepDims: true)
        return (argMax(logprobs, axis: -1), logprobs.squeezed(axis: 0))
    }

    var remaining = prompt.count
    while remaining > 1 {
        let n = min(prefillStep, remaining - 1)
        _ = model(p[..<n][.newAxis], cache: cache)
        eval(cache.flatMap { $0.innerState() })
        p = p[n...]
        remaining -= n
        Memory.clearCache()
    }
    var (y, logprobs) = step(p)
    asyncEval(y, logprobs)

    var tFirst = 0.0
    var ttft = 0.0
    var n = 0
    while true {
        var next: (MLXArray, MLXArray)? = nil
        if n != N {
            next = step(y)
            asyncEval(next!.0, next!.1)
        }
        if n == 0 { eval(y) }
        if n == N { break }
        _ = y.item(Int32.self)
        if n == 0 {
            ttft = now() - t0
            tFirst = now()
        }
        if n + 1 == N { break }
        if n % 256 == 0 { Memory.clearCache() }
        (y, logprobs) = next!
        n += 1
    }
    // stream_generate's final response: generation_tps = tokens / (time since the first token)
    let tEnd = now()
    return [
        "ttft_s": ttft, "pp_tps": Double(prompt.count) / ttft,
        "tg_tps": Double(n + 1) / (tEnd - tFirst), "tokens": Double(n + 1),
        "prompt_tokens": Double(prompt.count), "decode_s": tEnd - tFirst,
        "t_start": wall0, "t_first": wall0 + (tFirst - t0), "t_end": wall0 + (tEnd - t0),
        "mlx_peak_gb": Double(Memory.peakMemory) / 1e9,
    ]
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    FileHandle.standardError.write("usage: whittle-mlx-bench <pack dir> <job.json> | --argmax <ids.json> | --greedy <ids.json> <N> | --prompts <prompts.jsonl | -> [prefill step]\n".data(using: .utf8)!)
    exit(2)
}
let dir = URL(fileURLWithPath: args[1])
await WhittleMLX.register()
let context = try await LLMModelFactory.shared.load(from: dir, using: NoTokenizerLoader())
let model = context.model
let limit = Int(GPU.deviceInfo().maxRecommendedWorkingSetSize)

try await Memory.withWiredLimit(limit) {
    if args[2] == "--greedy" {
        let ids = try JSONDecoder().decode([Int32].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let N = Int(args[4]) ?? 64
        let stop = Set(eosIds(dir))
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(ids)[.newAxis], cache: cache)
        var out: [Int] = []
        while out.count < N {
            let t = argMax(logits[0, -1], axis: -1).item(Int32.self)
            out.append(Int(t))  // the end of sequence too, as mlx-lm's reply and the engine's carry it
            if stop.contains(t) { break }
            logits = model(MLXArray([t])[.newAxis], cache: cache)
        }
        print(String(data: try JSONSerialization.data(withJSONObject: ["tokens": out]), encoding: .utf8)!)
        return
    }
    if args[2] == "--prompts" {
        struct Prompt: Decodable {
            var ids: [Int32]
            var n: Int
        }
        let step = args.count > 4 ? Int(args[4]) ?? 512 : 512
        let eos = MLXArray(eosIds(dir))
        let input = args.count > 3 && args[3] != "-" ? FileHandle(forReadingAtPath: args[3]) : FileHandle.standardInput
        guard let input else { fatalError("cannot read \(args[3])") }
        for try await line in input.bytes.lines where !line.isEmpty {
            let p = try JSONDecoder().decode(Prompt.self, from: Data(line.utf8))
            let r = try run(model, prompt: p.ids, N: p.n, eos: eos, prefillStep: step)
            print(String(data: try JSONSerialization.data(withJSONObject: r), encoding: .utf8)!)
            fflush(stdout)
        }
        return
    }
    if args[2] == "--argmax" {
        let ids = try JSONDecoder().decode([Int32].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let logits = model(MLXArray(ids)[.newAxis], cache: nil)
        let am = argMax(logits[0], axis: -1).asArray(Int32.self)
        let last = logits[0, -1].asType(.float32).asArray(Float.self)
        let out: [String: Any] = ["argmax": am.map { Int($0) }, "last_logits_head": Array(last.prefix(64)).map { Double($0) }]
        print(String(data: try JSONSerialization.data(withJSONObject: out), encoding: .utf8)!)
        return
    }
    let job = try JSONDecoder().decode(Job.self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    let step = job.prefill_step ?? defaultPrefillStep
    let eos = MLXArray(eosIds(dir))
    _ = try run(model, prompt: job.prompts[0], N: 16, eos: eos, prefillStep: step)  // warm-up: the kernels' first compile
    var results: [[String: Double]] = []
    for prompt in job.prompts.dropFirst() {
        results.append(try run(model, prompt: prompt, N: job.N, eos: eos, prefillStep: step))
    }
    print(String(data: try JSONSerialization.data(withJSONObject: results), encoding: .utf8)!)
}
