import Foundation

enum MetalProbe {
  static func run(
    directory: URL, corpusURL: URL, destination out: URL, frames: Int,
    compute: Compute, samples: Int, trials: Int, maxTokens: Int
  ) throws {
    let manifest = try v2dJSON(V2dManifest.self, directory.appendingPathComponent("bundle_manifest.json"))
    try manifest.validate()
    let corpus = try v2dJSON(V2dCorpus.self, corpusURL)
    try corpus.validate(for: manifest)
    guard trials >= 1, trials <= corpus.trials.count, maxTokens >= 1, frames >= 0,
      !FileManager.default.fileExists(atPath: out.path)
    else { throw BenchError("Invalid probe cohort or destination") }
    let runtime = try CausalStreamingEngine.V2d(bundleDirectory: directory, computeUnits: compute.units)
    for (i, trial) in corpus.trials.prefix(trials).enumerated() {
      try autoreleasepool {
        let folder = trials == 1 ? out : out.appendingPathComponent("trial_\(trial.trialId)")
        try observeTrial(
          runtime, manifest: manifest, corpus: corpus, root: corpusURL.deletingLastPathComponent(),
          trial: trial, destination: folder, frames: frames, maxTokens: maxTokens,
          diagnostics: i == 0, samples: samples)
      }
    }
  }

  private static func observeTrial(
    _ runtime: CausalStreamingEngine.V2d, manifest: V2dManifest,
    corpus: V2dCorpus, root: URL, trial: V2dCorpus.Item, destination out: URL, frames: Int,
    maxTokens: Int, diagnostics: Bool, samples: Int
  ) throws {
    let n = frames == 0 ? trial.bins + corpus.flushBins : frames
    guard n >= 1, n <= trial.bins + corpus.flushBins, manifest.fifo || n <= manifest.neuralCapacity,
      !FileManager.default.fileExists(atPath: out.path)
    else { throw BenchError("Invalid validation probe length or destination already exists") }
    let url = root.appendingPathComponent(trial.spikesFile)
    let recording = try V2dRecording(
      Data(contentsOf: url, options: .mappedIfSafe), frames: trial.bins,
      channels: manifest.inChannels, dtype: corpus.dtype ?? .fp16)
    let ids = runtime.meta.prefixTokens
    guard ids.count + 2 <= manifest.cacheSize else { throw BenchError("Probe needs two token slots") }
    let tokens = [[5532, 287, 262], [278, 318, 1622]].map { row in row.map { $0 % runtime.meta.eosId } }
    let parents = [[0, 0, 0], [2, 0, 2]]
    let kernels = runtime.kernels as? MetalSession
    var maxFuture = Float(0)
    var boundaries = 0
    if let kernels, diagnostics, trial.bins >= 32 {
      // Exercise startup, a warm halo and, on short-cache fixtures, eviction.
      // Hybrid exports expose cross KV in place of the final hidden tensor.
      func observe(_ r: V2dRecording, at start: Int) throws -> [Float] {
        try runtime.reset(day: trial.day)
        for offset in stride(from: 0, through: start, by: 16) {
          try runtime.append(r, start: offset, count: 16)
        }
        let features =
          manifest.pureMetal
          ? kernels.hiddenForVerification(16)
          : kernels.crossForVerification(start: start, count: 16)
        return features + runtime.ctcBlankProb.map(Float.init)
      }
      let bytes = manifest.inChannels * (recording.dtype == .fp16 ? 2 : 4)
      var starts = [0, 16]
      let wrap = manifest.neuralCapacity / 16 * 16
      if wrap > 16, wrap <= 256, trial.bins >= wrap + 16 { starts.append(wrap) }
      for start in starts {
        let base = try observe(recording, at: start)
        let width = (base.count - 16) / 16
        for cut in 1..<16 {
          var changed = recording.data
          let range = ((start + cut) * bytes)..<((start + 16) * bytes)
          changed.resetBytes(in: range)
          if changed == recording.data {
            // An all-zero suffix still needs a non-vacuous perturbation.
            changed.replaceSubrange(range, with: repeatElement(UInt8(0x3c), count: range.count))
          }
          let r = try V2dRecording(
            changed, frames: trial.bins, channels: manifest.inChannels, dtype: recording.dtype)
          let actual = try observe(r, at: start)
          guard actual.allSatisfy(\.isFinite), base.allSatisfy(\.isFinite) else {
            throw BenchError("Nonfinite future-input check")
          }
          for i in 0..<(cut * width) { maxFuture = max(maxFuture, abs(actual[i] - base[i])) }
          for i in 0..<cut {
            let j = 16 * width + i
            maxFuture = max(maxFuture, abs(actual[j] - base[j]))
          }
          boundaries += 1
        }
      }
      guard maxFuture == 0 else { throw BenchError("Future input affected an earlier frame") }
    }
    try runtime.reset(day: trial.day)
    var hidden = [Float]()
    var blank = [Float]()
    for start in stride(from: 0, to: n, by: 16) {
      let count = min(16, n - start)
      try runtime.append(recording, start: start, count: count)
      if let kernels, manifest.pureMetal { hidden += kernels.hiddenForVerification(count) }
      blank += runtime.ctcBlankProb.map(Float.init)
    }
    var logits = [Float]()
    if let kernels {
      logits = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
    } else {
      let initial = try runtime.prefill(ids, beam: 3)
      logits = UnsafeBufferPointer(start: initial, count: manifest.vocabSize).map(Float.init)
      for (row, slots) in zip(tokens, parents) {
        let ptr = try runtime.step(SIMD3(row.map(Int32.init)), parents: SIMD3(slots.map(Int32.init)), beam: 3)
        logits += UnsafeBufferPointer(start: ptr, count: 3 * manifest.vocabSize).map(Float.init)
      }
    }
    guard logits.allSatisfy(\.isFinite), hidden.allSatisfy(\.isFinite), blank.allSatisfy(\.isFinite)
    else { throw BenchError("Nonfinite numerical probe") }
    var beams = [String: [Int]]()
    var maxScoreError = 0.0
    func checkTail(_ session: MetalSession, committed: [Int], tail: [Int], beam: Int) throws {
      let score = try runtime.scoreTail(committed: committed, tail: tail[...], beam: beam)
      // Re-evaluate each prefix independently of the teacher-forced
      // path, including the WAIT denominator and committed positions.
      var ref = 0.0
      for i in 0...tail.count {
        let prefix = ids + committed + tail.prefix(i)
        let raw = try session.logitsForVerification(prefix, tokens: [], parents: [])
        try raw.map(Float16.init).withUnsafeBufferPointer { try runtime.searchSpace.prepare($0.baseAddress!) }
        ref += runtime.searchSpace.lp(i == tail.count ? runtime.meta.waitId : tail[i])
      }
      maxScoreError = max(maxScoreError, abs(score - ref / Double(tail.count + 1)))
    }
    let budget = min(maxTokens, manifest.cacheSize - ids.count)
    for beam in kernels == nil || !diagnostics ? [1, 3] : [1, 2, 3, 4, 5, 6, 7, 8] {
      let hyp = try runtime.decode(beam: beam, final: true, maxTokens: budget)
      beams[String(beam)] = hyp.ids
      if let kernels, diagnostics {
        kernels.stepsPerSubmission = 4
        let grouped = try runtime.decode(beam: beam, final: true, maxTokens: budget)
        guard grouped.ids == hyp.ids, grouped.logProbs == hyp.logProbs else {
          throw BenchError("Multi-step beam search changed the result")
        }
        kernels.stepsPerSubmission = 1
        try checkTail(kernels, committed: [], tail: Array(hyp.ids.prefix(3)), beam: beam)
      }
    }
    let capacity = min(127, manifest.cacheSize) - ids.count
    if let kernels, diagnostics, capacity >= 18 {
      // Three projection batches (8 + 8 + 2), with a nonempty committed
      // prefix. A 127-position prompt also exercises a partial matrix tile.
      let lexical = (0..<capacity).map { ($0 * 19 + 7) % runtime.meta.eosId }
      try checkTail(kernels, committed: Array(lexical.dropLast(17)), tail: Array(lexical.suffix(17)), beam: 3)
    }
    guard maxScoreError <= 0.02 else { throw BenchError("Forced tail disagrees with the reference") }
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    for (name, values) in [("hidden", hidden), ("logits", logits), ("blank", blank)] where !values.isEmpty {
      try values.withUnsafeBytes { try Data($0).write(to: out.appendingPathComponent(name + ".f32")) }
    }
    var result: [String: Any] = [
      "split": "val", "trial": trial.trialId, "day": trial.day, "bins": n, "prefix": ids,
      "tokens": tokens, "parents": parents, "beam_ids": beams, "max_future_delta": maxFuture,
      "future_boundaries": boundaries, "max_tail_score_delta": maxScoreError,
      "checkpoint_sha256": manifest.checkpointSha256, "val_index_sha256": manifest.valIndexSha256,
      "quant": manifest.quant, "arch_variant": manifest.archVariant, "max_tokens": budget,
      "is_architecture_stub": manifest.isArchitectureStub,
    ]
    if let kernels, diagnostics {
      result["long_tail_positions"] = capacity >= 18 ? capacity + ids.count : 0
      result["fixed_search_checks"] = try KernelChecks.search(kernels)
      if !manifest.pureMetal, recording.frames <= min(1500, manifest.pass2MaxBins) {
        // The app may request a revision mid-session. Its separate cache must
        // match a standalone revision and leave every live logit unchanged.
        try runtime.beginRevision(recording)
        let revision = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
        runtime.endRevision()
        let resumed = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
        try runtime.reset(day: trial.day, revisionOnly: true)
        try runtime.beginRevision(recording)
        let standalone = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
        runtime.endRevision()
        guard resumed == logits, revision == standalone, revision != logits else {
          throw BenchError("Hybrid revision cache isolation failed")
        }
        result["revision_cache_checks"] = 3
      }
      if samples > 0 { result["kernel_timings"] = try KernelChecks.profile(kernels, samples: samples) }
    }
    try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
      .write(to: out.appendingPathComponent("probe.json"), options: .atomic)
    print(out.path)
  }
}
