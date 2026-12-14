import CoreML
import Foundation

enum V2dSelfTest {
  static func run(directories: [URL]) async throws {
    var checks = 0
    func check(_ ok: Bool, _ message: String) throws {
      guard ok else { throw BenchError("Self-test failed: " + message) }
      checks += 1
    }

    var work = V2dTaskWork()
    try check(work.totals.cpuAverageMw == nil, "empty power window")
    work.record(start: 20, end: 5_000_020, elapsedMs: 25, arrivals: 4)
    work.record(start: 123, end: 7_000_123, elapsedMs: 75, arrivals: 2)
    try check(work.totals.trials == 2 && work.totals.arrivals == 6 && work.totals.cpuEnergyMj == 12
              && work.totals.cpuAverageMw == 120 && work.totals.cpuMjPerArrival == 2, "task energy units")
    work.record(start: 99, end: 99, elapsedMs: 8, arrivals: 1)
    try check(work.totals.cpuEnergyMj == nil && work.totals.cpuAverageMw == nil, "absent CPU counters")
    var revision = V2dTaskWork()
    revision.record(start: 5, end: 1_000_005, elapsedMs: 5, arrivals: 0)
    try check(revision.totals.cpuAverageMw == 200 && revision.totals.cpuMjPerArrival == nil,
              "standalone revision has no live arrivals")

    #if SIRLOIN_METAL
      var gate = MetalGate(threshold: 0.5)
      gate.reset()
      try check(gate.skip(committed: [], final: false, revision: false), "idle gate")
      try check(!gate.skip(committed: [1], final: false, revision: false)
                && !gate.skip(committed: [], final: true, revision: false)
                && !gate.skip(committed: [], final: false, revision: true), "never skip committed or final")
      let quiet = Array(repeating: Float16(1), count: 31)
      try ([Float16(0.5)] + quiet).withUnsafeBufferPointer { try gate.observe($0) }
      try [Float16(0.5)].withUnsafeBufferPointer { try gate.observe($0) }
      try check(!gate.active, "expired evidence is outside the last 32 frames")
      try [Float16(0.5)].withUnsafeBufferPointer { try gate.observe($0) }
      try check(gate.active, "two threshold hits wake")
      try (quiet + quiet).withUnsafeBufferPointer { try gate.observe($0) }
      try check(gate.active, "wake latch survives a pause")
      gate.reset()
      try check(!gate.active, "reset closes the gate")
      try check((try? [Float16.nan].withUnsafeBufferPointer { try gate.observe($0) }) == nil, "invalid CTC")
      var early = MetalGate(threshold: 0.5, minFrames: 1)
      early.reset()
      try [Float16(0.5)].withUnsafeBufferPointer { try early.observe($0) }
      try check(early.active, "a single threshold hit can wake")
      var strict = MetalGate(threshold: 0.5, minFrames: 32)
      strict.reset()
      try [Float16](repeating: 0.5, count: 31).withUnsafeBufferPointer { try strict.observe($0) }
      try check(!strict.active, "the longest CTC window waits for the last bin")
      try [Float16(0.5)].withUnsafeBufferPointer { try strict.observe($0) }
      try check(strict.active, "all 32 bins count")
      var disabled = MetalGate(threshold: nil)
      disabled.reset()
      try check(!disabled.skip(committed: [], final: false, revision: false), "opt-in gate")
    #endif

    func manifest(days: Range<Int>, attention: String = "matmul4d") -> V2dManifest {
      V2dManifest(
        schemaVersion: 2, dModel: 128, nLayers: 1, nHeads: 2, inChannels: 512, chunkBins: 16,
        prefixSinkBins: 4, maxSourcePositions: 64, neuralCapacity: 60, pass2MaxBins: 32, prefillLen: 4,
        cacheSize: 64, vocabSize: 256, split: "val", archVariant: "ane_bc1s", quant: "fp16",
        attnImpl: attention, checkpointSha256: "fixture", valIndexSha256: "fixture", isArchitectureStub: true,
        functions: [:], dayAffines: .init(dayIds: Array(days), dtype: "<f2"))
    }
    do {
      try manifest(days: 0..<34, attention: "sdpa").validate()
      throw BenchError("Accepted blocked attention export")
    } catch let error as BenchError {
      try check(error.message.contains("ane_bc1s with sdpa"), "hardware SDPA rejection before model load")
    }

    let allDays = manifest(days: 0..<45)
    func corpus(day: Int) -> V2dCorpus {
      V2dCorpus(split: "val", valIndexSha256: "fixture", chunkBins: 16, binMs: 20, flushBins: 24,
                config: .init(cleanUpTokenizationSpaces: true), dtype: .fp32,
                trials: [.init(trialId: 712, day: day, bins: 16, ref: "go", spikesFile: "Spikes/trial_712.bin")])
    }
    try corpus(day: 44).validate(for: allDays)
    try check((try? corpus(day: 44).validate(for: manifest(days: 0..<34))) == nil,
              "historical bundle rejects a day-44 validation recording")
    try check((try? corpus(day: 45).validate(for: allDays)) == nil, "All-45 recording-day boundary")

    let origin = ContinuousClock.now
    try check(V2dChunkTiming.arrival(0, from: origin) == origin.advanced(by: .milliseconds(320))
              && V2dChunkTiming.arrival(10, from: origin) == origin.advanced(by: .milliseconds(3520)),
              "absolute chunk arrival grid")
    var timing = V2dChunkTiming()
    for ms in [20.0, 320, 321.5, 437.25] { timing.record(computeMs: ms) }
    try check(timing.chunks == 4 && timing.overBudget == 2 && timing.maxOverrunMs == 117.25
              && timing.maxWakeupJitterMs == nil, "compute overruns exclude idle time")
    let lateOrigin = ContinuousClock.now.advanced(by: .seconds(-1))
    try await timing.waitForArrival(0, from: lateOrigin)
    try check(timing.maxWakeupJitterMs == nil, "backlog creates no scheduler wakeup")
    let clockStart = ContinuousClock.now
    try await timing.waitForArrival(0, from: clockStart)
    try await timing.waitForArrival(1, from: clockStart)
    try check(ContinuousClock.now >= clockStart.advanced(by: .milliseconds(640))
              && timing.maxWakeupJitterMs != nil && timing.overBudget == 2, "two actual paced arrivals")

    let documents = URL(fileURLWithPath: "/Documents", isDirectory: true)
    let launch = ["--autorun-v2d", "Models/Base", "--val-only", "--compute", "CPU_AND_NE", "--paced", "1",
                  "--modes", "greedy,pass2", "--out", "base.json"]
    let options = try V2dAutorunOptions(arguments: launch, documents: documents)
    let draft = launch.map { $0 == "greedy,pass2" ? "beam3,pass2" : $0 } + ["--gpu-search", "--revision-draft"]
    try check((try? V2dAutorunOptions(arguments: draft, documents: documents)) != nil, "same-session draft")
    try check((try? V2dAutorunOptions(arguments: launch + ["--revision-draft"], documents: documents)) == nil,
              "no draft without beam three")
    try check((try? V2dAutorunOptions(arguments: draft + ["--revision-beam", "3"], documents: documents)) == nil,
              "draft verification is greedy")
    let joint = draft + ["--beam-draft"]
    try check((try? V2dAutorunOptions(arguments: joint, documents: documents)) != nil,
              "native beam and revision drafts may be combined")
    let cached = joint + ["--revision-reuse"]
    try check((try? V2dAutorunOptions(arguments: cached, documents: documents)) != nil,
              "the live frontend can supply a same-turn revision")
    for invalid in [launch + ["--revision-reuse"], cached + ["--revision-reuse"],
                    cached.map { $0 == "beam3,pass2" ? "beam3" : $0 }] {
      try check((try? V2dAutorunOptions(arguments: invalid, documents: documents)) == nil,
                "reject missing or ambiguous live inputs for Pass 2")
    }
    let gated = cached + ["--ctc-gated", "--ctc-threshold", "0.35", "--ctc-min-frames", "1"]
    let shadow = launch + ["--ctc-shadow", "--ctc-min-frames", "32"]
    for args in [gated, shadow] {
      try check((try? V2dAutorunOptions(arguments: args, documents: documents)) != nil,
                "only live arrivals in a combined run use the CTC gate")
    }
    for invalid in [launch + ["--ctc-min-frames", "1"], shadow + ["--ctc-gated"],
                    shadow.map { $0 == "32" ? "33" : $0 }, gated.map { $0 == "0.35" ? "nan" : $0 },
                    shadow.map { $0 == "greedy,pass2" ? "pass2" : $0 }] {
      try check((try? V2dAutorunOptions(arguments: invalid, documents: documents)) == nil,
                "invalid CTC settings")
    }
    for count in [2, 8, 16] {
      let args = joint + ["--steps-per-submission", String(count)]
      try check((try? V2dAutorunOptions(arguments: args, documents: documents))?.stepsPerSubmission == count,
                "bounded GPU search with live drafts")
    }
    for invalid in [launch + ["--gpu-search", "--beam-draft"], draft.filter { $0 != "--gpu-search" },
                    joint + ["--steps-per-submission", "17"], joint + ["--beam-draft"]] {
      try check((try? V2dAutorunOptions(arguments: invalid, documents: documents)) == nil,
                "invalid GPU search options")
    }
    try check(options.directory.path == "/Documents/Models/Base" && options.output.path == "/Documents/base.json"
              && options.compute == .ane && options.paced && options.modes == [.greedy, .pass2], "headless options")
    try check(options.plans && options.stepsPerSubmission == 1, "default plans and dispatch count")
    let grouped = try V2dAutorunOptions(arguments: launch + ["--steps-per-submission", "4"], documents: documents)
    try check(grouped.stepsPerSubmission == 4, "batched headless decode")
    for invalid in ["0","-1","9","1.2"] {
      try check((try? V2dAutorunOptions(arguments: launch + ["--steps-per-submission",invalid],
                                        documents: documents)) == nil, "invalid dispatch count")
    }
    let skipPlans = try V2dAutorunOptions(arguments: launch + ["--skip-plans"], documents: documents)
    try check(!skipPlans.plans, "optional plan-free autorun")
    try check((try? V2dAutorunOptions(arguments: launch.filter { $0 != "--val-only" },
                                      documents: documents)) == nil, "autorun requires validation flag")
    try check(V2dMode.pass2.executionMode(bins: 1500, pass2MaxBins: 1536) == .pass2
              && V2dMode.pass2.executionMode(bins: 1501, pass2MaxBins: 1536) == .greedy
              && V2dMode.pass2.executionMode(bins: 1025, pass2MaxBins: 1024) == .greedy,
              "Pass-2 eligibility includes the cap and honors the exported width")
    let requested: [V2dMode] = [.pass2, .beam3, .greedy]
    try check(requested.filter { $0.executionMode(bins: 1501, pass2MaxBins: 1536) == .greedy }
              == [.pass2, .greedy], "one long-turn decode satisfies both requested rows")
    for (i, invalid) in [(1, "../Models"), (10, "../base.json"), (6, "true"), (8, "beam3,beam3")] {
      var bad = launch
      bad[i] = invalid
      try check((try? V2dAutorunOptions(arguments: bad, documents: documents)) == nil, "invalid launch option " + invalid)
    }

    typealias Mode = PythonV2dReport.WER.Mode
    let first = Mode.Row(trial: 3, day: 2, reference: "we go", coreml: "go")
    let second = Mode.Row(trial: 4, day: 2, reference: "home", coreml: "home")
    let python = Mode(rows: [first, second], coreml: .init(wordEdits: 1, referenceWords: 3))
    func row(_ item: Mode.Row, _ text: String) -> V2dTrialRow {
      let words = normalizedWords(item.reference)
      return .init(trial: item.trial, day: item.day, bins: 16, mode: .greedy, reference: item.reference,
                   text: text, ids: [], wordEdits: align(words, normalizedWords(text)).edits,
                   referenceWords: words.count, revisionFallback: false)
    }
    let swift = [row(first, "go")]
    let summary = V2dSummary(wordEdits: 1, referenceWords: 2)
    try check((try? python.compare(swift, summary: summary, mode: "greedy", matchPrefix: false)) == nil,
              "strict cohort size")
    try python.compare(swift, summary: summary, mode: "greedy", matchPrefix: true)
    try check(true, "paired Swift prefix")
    let short = Mode(rows: [first], coreml: .init(wordEdits: 1, referenceWords: 2))
    try short.compare(swift + [row(second, "home")], summary: .init(wordEdits: 1, referenceWords: 3),
                      mode: "greedy", matchPrefix: true)
    try check(true, "paired Python prefix")
    for wrong in [row(second, "home"), row(first, "we")] {
      try check((try? python.compare([wrong], summary: summary, mode: "greedy", matchPrefix: true)) == nil,
                "reject unpaired rows or different text at equal WER")
    }

    // Produced by numpy.savez with <f2 and <f4 multidimensional arrays and local Zip64 sizes.
    let fixture = Data(
      base64Encoded:
        "UEsDBBQAAAAAAAAAIQAoYPMLiAAAAIgAAAAIABQAc2luay5ucHkBABAAiAAAAAAAAACIAAAAAAAAAJNOVU1QWQEAdgB7J2Rlc2NyJzogJzxmMicsICdmb3J0cmFuX29yZGVyJzogRmFsc2UsICdzaGFwZSc6ICgxLCAyLCAyKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKADxA1gA44vBQSwMEFAAAAAAAAAAhABduxxqQAAAAkAAAAAcAFABwb3MubnB5AQAQAJAAAAAAAAAAkAAAAAAAAACTTlVNUFkBAHYAeydkZXNjcic6ICc8ZjQnLCAnZm9ydHJhbl9vcmRlcic6IEZhbHNlLCAnc2hhcGUnOiAoMiwgMiksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCgAAAAAAAKA/AABAwAAAAD9QSwECFAMUAAAAAAAAACEAKGDzC4gAAACIAAAACAAAAAAAAAAAAAAAgAEAAAAAc2luay5ucHlQSwECFAMUAAAAAAAAACEAF27HGpAAAACQAAAABwAAAAAAAAAAAAAAgAHCAAAAcG9zLm5weVBLBQYAAAAAAgACAGsAAACLAQAAAAA="
    )!
    let packed = try readNPZ(fixture)
    try check(
      packed["sink"]?.shape == [1, 2, 2] && packed["sink"]?.dtype == "<f2", "FP16 NPY geometry")
    try check(
      packed["sink"]?.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) } == [
        1, -100, 0.5, -10000,
      ], "FP16 bytes")
    try check(packed["pos"]?.shape == [2, 2] && packed["pos"]?.dtype == "<f4", "FP32 NPY geometry")
    try check(
      packed["pos"]?.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } == [
        0, 1.25, -3, 0.5,
      ], "FP32 bytes")
    try check((try? readNPZ(fixture.dropLast())) == nil, "truncated ZIP")
    var corrupt = fixture
    corrupt[180] ^= 1
    try check((try? readNPZ(corrupt)) == nil, "NPY member CRC")

    var blocks = Array(repeating: Float16(0), count: 128 * 128)
    var bias = Array(repeating: Float16(0), count: 128)
    var rows = [Float16](repeating: 1, count: 2 * (blocks.count + bias.count))
    rows[blocks.count] = -2
    rows[blocks.count + 128] = 5
    rows[2 * blocks.count + 128] = 7
    let affine = try DayAffines(
      days: [7, 2], channels: 128, data: rows.withUnsafeBytes { Data($0) })
    affine.fill(day: 2, blocks: &blocks, bias: &bias)
    try check(blocks[0] == 5 && bias[0] == 7, "recording-day stride")
    affine.fill(day: 7, blocks: &blocks, bias: &bias)
    try check(blocks[0] == 1 && bias[0] == -2, "first day affine")
    affine.fill(day: 6, blocks: &blocks, bias: &bias)
    try check(
      blocks.indices.allSatisfy { blocks[$0] == ($0 / 128 == $0 % 128 ? 1 : 0) }
        && bias.allSatisfy { $0 == 0 }, "identity fallback")

    let channels = allDays.inChannels
    let stride = channels * 129
    var allRows = [Float16](repeating: 0, count: 45 * stride)
    allRows[44 * stride] = 3
    allRows[45 * stride - 1] = -7
    let data = allRows.withUnsafeBytes { Data($0) }
    let allAffines = try DayAffines(days: allDays.dayAffines.dayIds, channels: channels, data: data)
    var allBlocks = Array(repeating: Float16(0), count: channels * 128)
    var allBias = Array(repeating: Float16(0), count: channels)
    allAffines.fill(day: 44, blocks: &allBlocks, bias: &allBias)
    try check(allBlocks.first == 3 && allBias.last == -7, "day 44 loads the final four-array affine row")
    try check((try? DayAffines(days: allDays.dayAffines.dayIds, channels: channels, data: data.dropLast(2))) == nil,
              "All-45 affine sidecar requires all 45 complete rows")

    let n = 36
    let off: Float16 = -10000
    var mask = [Float16](repeating: 42, count: 16 * n)
    func visible(_ row: Int) -> [Int] { (0..<n).filter { mask[row * n + $0].bitPattern == 0 } }
    var slots = V2dMasks.chunk(&mask, offset: 4, valid: 16, length: n, sink: 4, fifo: true)
    try check(
      slots == 20..<36 && visible(0) == [0, 1, 2, 3, 20]
        && visible(15) == [0, 1, 2, 3] + Array(20..<36), "first FIFO quantum")
    slots = V2dMasks.chunk(&mask, offset: 20, valid: 3, length: n, sink: 4, fifo: true)
    try check(
      slots == 4..<23 && visible(0) == Array(0...20) && visible(1) == Array(0...21)
        && visible(15) == Array(0...22), "partial FIFO after one full quantum")
    slots = V2dMasks.chunk(&mask, offset: 100, valid: 1, length: n, sink: 4, fifo: true)
    try check(
      slots == 4..<21 && (0..<16).allSatisfy { visible($0) == Array(0...20) }, "saturated FIFO")
    slots = V2dMasks.chunk(&mask, offset: 4, valid: 2, length: n, sink: 4, fifo: false)
    try check(
      slots == 4..<6 && visible(0) == Array(0...4) && visible(15) == Array(0...5), "v1 causal mask")

    var cross = [Float16](repeating: 1, count: n)
    V2dMasks.cross(&cross, length: n, sink: 4, neural: 20..<23)
    try check(
      cross.indices.allSatisfy {
        cross[$0].bitPattern == (($0 < 4 || (20..<23).contains($0)) ? 0 : off.bitPattern)
      }, "cross mask bits")
    var selfMask = [Float16](repeating: 9, count: 32 * 128)
    V2dMasks.prefill(&selfMask, width: 32, capacity: 128, n: 3)
    try check(
      selfMask.indices.allSatisfy { i in
        let row = i / 128
        let k = i % 128
        return selfMask[i].bitPattern == (k >= 125 && k <= 96 + row ? 0 : off.bitPattern)
      }, "all 4,096 right-aligned prefill-mask entries")
    V2dMasks.step(&selfMask, capacity: 128, position: 3)
    try check(
      selfMask.prefix(128) == Array(repeating: off, count: 124) + [0, 0, 0, 0], "FIFO decoder step")
    var prompt = [Int32](repeating: -1, count: 32)
    V2dMasks.promptTokens(&prompt, width: 32, ids: [5, 6, 7], fifo: true)
    try check(prompt == Array(repeating: 0, count: 29) + [5, 6, 7], "right-aligned tokens")
    V2dMasks.promptTokens(&prompt, width: 32, ids: [5, 6, 7], fifo: false)
    try check(prompt == [5, 6, 7] + Array(repeating: 0, count: 29), "v1 prompt")
    var parent = [Float16](repeating: 9, count: 9)
    V2dMasks.parents(&parent, SIMD3(2, 0, 2))
    try check(parent == [0, 0, 1, 1, 0, 0, 0, 0, 1], "duplicated beam ancestry")

    let src: [Float] = [-100, -100, -100.001, -100, 3, -2]
    let recording = try V2dRecording(
      src.withUnsafeBytes { Data($0) }, frames: 3, channels: 2, dtype: .fp32)
    let retained = try autoreleasepool { () throws -> MLMultiArray in
      let buffer = try V2dBuffer(.init(shape: [4097], dtype: "int32"))
      try check(Int(bitPattern: buffer.raw).isMultiple(of: Int(getpagesize())) &&
                UnsafeBufferPointer(start: buffer.ints, count: 4097).allSatisfy { $0 == 0 },
                "dedicated input pages are aligned and zero-filled")
      buffer.ints[4096] = 42
      return buffer.array
    }
    try check(retained[4096].intValue == 42, "Core ML owns the mapping after the Swift wrapper leaves scope")
    let spikes = try V2dBuffer(.init(shape: [1, 2, 1, 16], dtype: "float16"))
    let valid = try V2dBuffer(.init(shape: [1, 1, 1, 16], dtype: "float16"))
    recording.fill(from: 0, count: 4, width: 16, bc: true, spikes: spikes, valid: valid)
    try check(
      Array(UnsafeBufferPointer(start: valid.halves, count: 16)) == [0, 1, 1, 1]
        + Array(repeating: 0, count: 12), "sentinel before FP16, flush and padding")
    try check(
      spikes.halves[0] == -100 && spikes.halves[2] == 3 && spikes.halves[18] == -2
        && spikes.halves[19] == 0, "channel-major packing")
    recording.fill(from: 1, count: 2, width: 16, bc: false, spikes: spikes, valid: valid)
    try check(
      spikes.halves[0] == -100 && spikes.halves[2] == 3 && spikes.halves[3] == -2,
      "rank-three packing")

    let tok = BPETokenizer(
      bytes: ["go", " ", " home", " there"].map { Data($0.utf8) }, cleanup: false)
    let high = V2dHypothesis(ids: [0, 1, 2], logProbs: [log(0.99), log(0.01), 0])
    var display = V2dDisplay(.confidence)
    for _ in 0..<3 {
      try display.update(high, final: false, tokenizer: tok) { _ in
        throw BenchError("Rescored append")
      }
    }
    try check(display.committed == [0, 1], "three agreements and lexical-only 0.75 gate")
    let changed = V2dHypothesis(ids: [0, 1, 3], logProbs: [0, 0, 0])
    try display.update(changed, final: false, tokenizer: tok) { $0.last == 3 ? -0.86 : -1.0 }
    try check(display.display == high.ids, "rewrite rejected at 0.14")
    try display.update(changed, final: false, tokenizer: tok) { $0.last == 3 ? -0.84 : -1.0 }
    try check(display.display == changed.ids, "rewrite accepted at 0.16")
    try display.update(high, final: true, tokenizer: tok) { _ in throw BenchError("Rescored final")
    }
    try check(display.committed == high.ids, "terminal update")
    var low = V2dDisplay(.confidence)
    var la = V2dDisplay(.la3)
    var free = V2dDisplay(.unconstrained)
    let weak = V2dHypothesis(ids: high.ids, logProbs: [log(0.749), 0, 0])
    for _ in 0..<3 {
      try low.update(weak, final: false, tokenizer: tok) { _ in 0 }
      try la.update(weak, final: false, tokenizer: tok) { _ in 0 }
      try free.update(weak, final: false, tokenizer: tok) { _ in 0 }
    }
    try check(
      low.committed.isEmpty && la.committed == [0, 1] && free.committed.isEmpty,
      "confidence, LA-3 and unconstrained")

    let source = FixtureLogits()
    let greedy = try source.search(committed: [], beam: 1, final: false, maxTokens: 6)
    try check(greedy.ids == Array(repeating: 3, count: 6), "greedy token limit")
    try check(
      abs(greedy.logProbs[0] + 1.00168848) < 1e-5 && abs(greedy.logProbs[1] + 2.85054398) < 1e-5,
      "raw vocabulary log-softmax")
    let beam = try source.search(committed: [], beam: 3, final: true, maxTokens: 6)
    try check(
      beam.ids == [7, 8] && abs(beam.logProbs[0] + 1.20090723) < 1e-5,
      "length-normalized terminal beam")
    try check(
      source.ancestry.first == .zero && source.ancestry.dropFirst().contains { $0[0] != 0 },
      "batched path reordering")
    let forced = try source.search(committed: [5], beam: 3, final: false, maxTokens: 6)
    try check(forced.ids == [5, 9] && forced.logProbs.first == 0, "committed prefix")
    try check(greedy.stop == nil && beam.stop == .eos && forced.stop == .wait, "CPU search returns the winning stop")
    let live = try source.search(committed: [9], beam: 1, final: false, maxTokens: 6)
    let flush = try source.search(committed: [9], beam: 1, final: true, maxTokens: 6)
    try check(live.stop == .wait && flush.stop == .eos, "greedy WAIT before a forced EOS")
    let waitScore = try source.scoreTail(committed: [], tail: [5, 9][...])
    try check(waitScore.isFinite && waitScore < 0, "forced tail and WAIT probability")
    source.ancestry.removeAll()
    let beamWaitScore = try source.scoreTail(committed: [], tail: [5, 9][...], beam: 3)
    try check(beamWaitScore == waitScore && source.ancestry == [.zero, .zero],
              "forced tail uses beam-3 slot zero and matches the greedy fixture score")
    source.output.update(repeating: 0, count: 256)
    for id in [7, 9, 11, 13] { source.output[id] = 4 }
    try source.searchSpace.prepare(UnsafePointer(source.output))
    try check(source.searchSpace.topThree(first: false) == SIMD3(9, 11, 7), "PyTorch CPU top-k tie")
    source.output.update(repeating: -10, count: 256)
    source.output[23] = 10
    source.output[3] = 5
    try source.searchSpace.prepare(UnsafePointer(source.output))
    try check(
      source.searchSpace.greedy(first: true, eos: 20, wait: 23) == 23
        && source.searchSpace.greedy(first: true, eos: 20, wait: nil) == 3,
      "WAIT suppression at flush")
    source.output[20] = source.output[23]
    try source.searchSpace.prepare(UnsafePointer(source.output))
    try check(source.searchSpace.greedy(first: true, eos: 20, wait: 23) == 20, "CPU resolves a stop tie to EOS")

    let t12 = MetalSpec.channelOrder(256), t15 = MetalSpec.channelOrder(512)
    try check(Array(t12.prefix(64)) == Array(32..<96)
              && Array(t12[128..<192]) == Array(0..<32) + Array(96..<128)
              && Array(t12[64..<128]) == Array(160..<224), "T12 physical groups")
    try check(Array(t15[64..<128]) == Array(256..<320) && t15.sorted() == Array(0..<512),
              "T15 physical groups")
    var checkedSchema = false
    for dir in directories {
      let m = try v2dJSON(V2dManifest.self, dir.appendingPathComponent("bundle_manifest.json"))
      try m.validate()
      try m.metal?.verifySidecars(dir)
      if m.metal != nil && !checkedSchema {
        checkedSchema = true
        let data = try Data(contentsOf: dir.appendingPathComponent("bundle_manifest.json"))
        let original = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        func accepts(_ obj: [String:Any]) throws -> Bool {
          let data = try JSONSerialization.data(withJSONObject: obj)
          let changed = try decoder.decode(V2dManifest.self, from: data)
          do { try changed.validate(); return true } catch is BenchError { return false }
        }
        var changed = original
        changed["split"] = "invalid"
        try check(try !accepts(changed), "reject non-validation pack")
        let originalMetal = original["metal"] as! [String:Any]
        #if SIRLOIN_METAL
          if m.pureMetal, let spec = m.metal {
            for (key, value) in [("kv_cache", "int4" as Any), ("quant_overrides", ["ctc": 4]),
                                 ("quant_overrides", ["vocab": 5]), ("quant_overrides", ["fake": 8])] {
              var details = originalMetal
              details[key] = value
              changed = original
              changed["metal"] = details
              try check(try !accepts(changed), "reject invalid Metal " + key)
            }
            let settings = SirloinMetalConfiguration(
              cache: .q8, beamDraft: true, stepsPerSubmission: 16, wake: .gated(threshold: 0.8, minFrames: 32))
            let options = try MetalOptions(m, configuration: settings)
            let cli = try MetalOptions(m, arguments: [
              "--kv-cache", "q8_0", "--gpu-search", "--beam-draft", "--ctc-gated",
              "--ctc-threshold", "0.8", "--ctc-min-frames", "32",
            ])
            try check(options.ctcGated && options.gpuSearch && options.beamDraft && options.kv == cli.kv
                      && options.gate == cli.gate && options.minFrames == cli.minFrames, "per-session controls")
            for invalid in [SirloinMetalConfiguration(gpuSearch: false, beamDraft: true),
                            .init(gpuSearch: false, stepsPerSubmission: 9), .init(stepsPerSubmission: 17),
                            .init(wake: .gated(threshold: .nan)), .init(wake: .shadow(minFrames: 33))] {
              try check((try? MetalOptions(m, configuration: invalid)) == nil, "invalid session controls")
            }
            let plan = MetalWorkPlan(m, kv: .q8)
            let d = m.dModel, layers = spec.nDecLayers
            let row = (2 * d + 4 * m.nHeads) * layers
            let expansion = plan.expansion(3, path: 5, visible: 20)
            let perLayer = 6 * d * d + 2 * spec.decoderFfnDim * d
            try check(expansion.linearMacs == 3 * (layers * perLayer + m.vocabSize * d)
                      && expansion.attentionMacs == 3 * 2 * d * layers * 25, "decoder MAC accounting")
            try check(expansion.kvReadBytes == row * 35 && expansion.kvWriteBytes == row * 3, "Q8 payload")
            let before = MetalWorkPlan(m, kv: .fp16).prompt(4, visible: 20)
            try check(before.kvReadBytes == 4 * d * layers * 24, "FP16 prompt reuse")
            try check(plan.chunk(visible: 16 + m.prefixSinkBins).attentionMacs
                      == 2 * d * spec.nEncLayers * (16 * m.prefixSinkBins + 136), "causal mask work")
          }
        #endif
        for (key,value) in [("lookahead_bins",1),("n_dec_layers",0),("ffn_dim",0),
                            ("weight_bytes",16383),("blank_id",-1)] {
          var details = originalMetal
          details[key] = value
          changed = original
          changed["metal"] = details
          try check(try !accepts(changed), "reject invalid Metal " + key)
        }
        for key in ["offset","bytes","bits","cols","group"] {
          var details = originalMetal
          var tensors = details["tensors"] as! [String:[String:Any]]
          tensors["vocab"]![key] = -1
          details["tensors"] = tensors
          changed = original
          changed["metal"] = details
          try check(try !accepts(changed), "reject invalid vocabulary " + key)
        }
        var maps = original["day_affines"] as! [String:Any]
        maps["dtype"] = m.dayAffines.dtype == "<f4" ? "<f2" : "<f4"
        changed = original
        changed["day_affines"] = maps
        try check(try !accepts(changed), "reject mismatched calibration and temporal filter")
        maps["dtype"] = m.dayAffines.dtype
        maps["channel_order"] = Array((0..<m.inChannels).reversed())
        changed = original
        changed["day_affines"] = maps
        try check(try !accepts(changed), "reject a shuffled physical layout")
      }
      let sidecars = try readNPZ(Data(contentsOf: dir.appendingPathComponent("sink_states.npz")))
      try check(
        sidecars["enc_k_cache"]?.shape == [m.nLayers, m.nHeads, m.prefixSinkBins, m.dModel / m.nHeads],
        "exported sink geometry")
      try check(
        !m.fifo || sidecars["enc_embed_positions"]?.shape == [m.maxSourcePositions, m.dModel],
        "exported positions")
      let meta = try v2dJSON(V2dTokens.self, dir.appendingPathComponent("tokenizer_meta.json"))
      let decoder = try meta.byteDecoder(vocabSize: m.vocabSize, cleanup: true)
      #if SIRLOIN_METAL
        if let table = sidecars["byte_decoder"] {
          let (fast, header) = try MetalLexicon.load(table, m, cleanup: true)
          try check(fast.bytes == decoder.bytes && header.prefixTokens == meta.prefixTokens
            && header.eosId == meta.eosId && header.waitId == meta.waitId
            && header.suppressTokens == meta.suppressTokens && header.beginSuppressTokens == meta.beginSuppressTokens,
            "entire byte vocabulary and search controls")
        }
      #endif
      if !m.isArchitectureStub && meta.eosId == 50256 {
        try check(decoder.bytes[220] == Data([32]), "exported English whitespace token")
      } else {
        try check(decoder.bytes.count == m.vocabSize, "exported vocabulary size")
      }
      try check(sidecars["cross_k_cache"]?.shape == [m.decoderLayers, m.nHeads, m.prefixSinkBins, m.dModel / m.nHeads],
                "exported decoder sink geometry")
      _ = try DayAffines(
        days: m.dayAffines.dayIds, channels: m.inChannels,
        data: Data(contentsOf: dir.appendingPathComponent("day_affines.bin")), dtype: m.dayAffines.dtype)
      print(
        "Validated sidecars · schema \(m.schemaVersion) · d_model \(m.dModel) · \(m.nLayers) layers · \(m.nHeads) heads"
      )
    }
    print("Passed \(checks) CPU checks; no model predictions.")
  }
}

// CPU reference vectors come from RuntimeDecoder.streaming_greedy / streaming_beam with
// these same FP16 logits. The best stopped beam differs from the greedy live path.
private final class FixtureLogits: V2dLogits {
  let meta = V2dTokens(
    prefixTokens: [21, 22], eosId: 20, waitId: 23,
    suppressTokens: [0], beginSuppressTokens: [],
    tokenizer: .init(model: .init(vocab: [:]), decoder: .init(type: "ByteLevel")))
  lazy var searchSpace = V2dSearchSpace(meta: meta, vocabulary: 256, cache: 32)
  let output = UnsafeMutablePointer<Float16>.allocate(capacity: 3 * 256)
  var ancestry = [SIMD3<Int32>]()
  deinit { output.deallocate() }

  func row(_ token: Int, at slot: Int) {
    let x = output.advanced(by: slot * 256)
    x.update(repeating: -10, count: 256)
    switch token {
    case 22:
      x[3] = 5
      x[5] = 4.9
      x[7] = 4.8
    case 3:
      for i in 1..<20 { x[i] = 0 }
      x[3] = 0.1
    case 5: x[9] = 8
    case 7: x[8] = 8
    case 9:
      x[23] = 9
      x[20] = 8
    case 8: x[20] = 6
    default: break
    }
  }
  func prefill(_ ids: [Int], beam: Int) -> UnsafePointer<Float16> {
    row(ids.last!, at: 0)
    return UnsafePointer(output)
  }
  func step(_ tokens: SIMD3<Int32>, parents: SIMD3<Int32>, beam: Int) -> UnsafePointer<Float16> {
    if beam == 3 { ancestry.append(parents) }
    for i in 0..<beam { row(Int(tokens[i]), at: i) }
    return UnsafePointer(output)
  }
}
