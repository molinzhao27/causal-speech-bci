import Foundation
import Metal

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
    if manifest.isArchitectureStub, manifest.pureMetal, manifest.dModel <= 256,
       let day = manifest.dayAffines.dayIds.first, ProcessInfo.processInfo.arguments.contains("--gpu-search"),
       try MetalOptions(manifest).kv == .q8 {
      try autoreleasepool { try verifySession(directory, manifest, day: day) }
    }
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

  // Keep actual device execution out of the CPU-only --self-test.
  private static func verifySession(_ dir: URL, _ m: V2dManifest, day: Int) throws {
    func check(_ ok: Bool, _ message: String) throws {
      if !ok { throw BenchError("Session probe failed. " + message) }
    }
    let settings = SirloinMetalConfiguration(
      cache: .q8, beamDraft: true, stepsPerSubmission: 16, wake: .gated(threshold: 0.8, minFrames: 32))
    let runtime = try CausalStreamingEngine.V2d(bundleDirectory: dir, metalConfiguration: settings)
    guard let session = runtime.kernels as? MetalSession else { throw BenchError("Missing Metal session") }
    let silence = try V2dRecording(Data(count: 16 * m.inChannels * 2), frames: 16,
                                   channels: m.inChannels, dtype: .fp16)
    var baseline: V2dHypothesis?
    for _ in 0..<2 {
      try runtime.reset(day: day)
      let empty = try runtime.appendAndDecode(silence, start: 0, count: 16, beam: 3,
                                              final: false, maxTokens: 1)
      try check(empty.ids.isEmpty && runtime.ctcBlankProb.count == 16 && session.selfKVBytes == 0
                && session.stepsPerSubmission == 16, "closed gate before decoder allocation")
      let forced = try runtime.decode(beam: 3, final: true, maxTokens: 1)
      try check(session.selfKVBytes > 0, "the final flush bypasses a closed gate")
      if let baseline {
        try check(forced.ids == baseline.ids && forced.logProbs == baseline.logProbs, "discard and reset")
      }
      baseline = forced
      try runtime.discardMetalTurn()
      let cleared = session.measurements(complete: false)
      try check(cleared.encoderKvBytes == 0 && cleared.crossKvBytes == 0 && session.selfKVBytes == 0
                && runtime.ctcBlankProb.isEmpty, "discard releases all cache banks")
      try check((try? runtime.decode(final: true, maxTokens: 1)) == nil, "must reset after discard")
    }
    print("Verified gated Swift session, discarded turn and cache reallocation")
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
    var initialSource = 0, initialSelf = 0, revisionGuards = 0
    if let kernels, diagnostics, manifest.pureMetal {
      try runtime.reset(day: trial.day)
      let start = kernels.measurements(complete: false)
      initialSource = start.sourceCapacity
      initialSelf = start.selfCapacity
      guard initialSource == min(128, manifest.maxSourcePositions), initialSelf == 0 else {
        throw BenchError("The initial KV cache reserved unarrived pages")
      }
      if recording.frames <= manifest.revisionLimit {
        // The benchmark's offline reset is deliberately separate. A live
        // session must reject a full turn until the last bin has arrived.
        for arrived in [0, 16] where arrived < recording.frames {
          if arrived > 0 { try runtime.append(recording, start: 0, count: arrived) }
          guard (try? runtime.beginRevision(recording)) == nil,
            (try? runtime.reviseFinalTurn(recording, maxTokens: 1)) == nil,
            (try? runtime.reviseArrivedTurn(frames: recording.frames, maxTokens: 1)) == nil
          else {
            throw BenchError("Accepted a revision containing unarrived frames")
          }
          revisionGuards += 1
        }
      }
    }
    var combinedChecks = 0
    if let kernels, diagnostics, manifest.pureMetal, kernels.options.gpuSearch, trial.bins >= 32 {
      let budget = min(maxTokens, 8, manifest.cacheSize - ids.count)
      // Exercise a new page at 128 frames and a new grid at 256.
      // Start the indirect path with only its pinned sinks. A warm
      // high-water allocation could hide stale bindings after growth.
      let arrivals = min(18, trial.bins / 16)
      var path = [(V2dHypothesis, [Float16])]()
      try runtime.reset(day: trial.day)
      kernels.verifyDirectOnly = true
      for index in 0..<arrivals {
        try runtime.append(recording, start: 16 * index, count: 16)
        let decoded = try runtime.decode(beam: 3, final: false, maxTokens: budget)
        path.append((decoded, Array(runtime.ctcBlankProb)))
      }
      kernels.verifyDirectOnly = false
      try runtime.reset(day: trial.day, revisionOnly: true)
      try runtime.reset(day: trial.day)
      let before = kernels.measurements(complete: false)
      for (index, expected) in path.enumerated() {
        let decoded = try runtime.appendAndDecode(recording, start: 16 * index, count: 16,
                                                 beam: 3, final: false, maxTokens: budget)
        guard decoded.ids == expected.0.ids, decoded.logProbs == expected.0.logProbs,
          Array(runtime.ctcBlankProb) == expected.1 else {
          throw BenchError("Combined arrival changed the hypothesis, confidence or CTC blanks")
        }
        combinedChecks += 1
      }
      let length = manifest.prefixSinkBins + arrivals * 16
      if before.sourcePageBins > 0, budget > 1, ids.count + budget <= 65,
         length > before.sourceCapacity, length <= manifest.maxSourcePositions,
         manifest.maxSourcePositions <= 4096, manifest.maxSourcePositions % 32 == 0,
         manifest.dModel == manifest.nHeads * 64, kernels.options.gate == nil {
        let after = kernels.measurements(complete: false)
        guard after.indirectProgramBuilds == before.indirectProgramBuilds + 1,
              after.indirectProgramResizes > before.indirectProgramResizes else {
          throw BenchError("Did not resize the paged attention program after growth")
        }
      }
    }
    var maxFuture = Float(0)
    var boundaries = 0, futureResponses = 0, futureKVBytes = 0, futureLogits = 0
    if let kernels, trial.bins >= 16 {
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
      var starts = trial.bins >= 32 ? [0, 16] : [0]
      if manifest.maxSourcePositions > 128, trial.bins >= 144 { starts.append(112) }
      let wrap = manifest.neuralCapacity / 16 * 16
      if wrap > 16, wrap <= 256, trial.bins >= wrap + 16 { starts.append(wrap) }
      // Sweep all cuts on the first recording, then one deterministic
      // (quantum, cut) on every other eligible trial in a large cohort.
      // Neither labels nor beam outcomes enter this selection.
      if !diagnostics { starts = [starts[trial.trialId % starts.count]] }
      let selectedCut = 1 + (trial.trialId / 3) % 15
      for start in starts {
        let base = try observe(recording, at: start)
        let stored = kernels.sourceBytesForVerification(start: start, count: 16)
        let width = (base.count - 16) / 16
        let cuts = diagnostics ? 1..<16 : selectedCut..<(selectedCut + 1)
        // Capture every baseline before appending any perturbed quantum.
        // Score the same prefix with the suffix resident but hidden from attention.
        let original = try cuts.map { cut in
          manifest.pureMetal ? try kernels.prefixLogitsForVerification(arrived: start + cut) : []
        }
        for (index, cut) in cuts.enumerated() {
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
          if manifest.pureMetal {
            let current = kernels.sourceBytesForVerification(start: start, count: cut)
            guard !current.isEmpty, current == stored.prefix(current.count) else {
              throw BenchError("Future input changed an earlier encoder or cross KV row")
            }
            futureKVBytes += current.count
            let logits = try kernels.prefixLogitsForVerification(arrived: start + cut)
            guard logits.count == manifest.vocabSize, logits.allSatisfy(\.isFinite),
                  logits.elementsEqual(original[index], by: { $0.bitPattern == $1.bitPattern }) else {
              throw BenchError("Hidden future input changed live prompt logits")
            }
            futureLogits += logits.count
          }
          guard actual.allSatisfy(\.isFinite), base.allSatisfy(\.isFinite) else {
            throw BenchError("Nonfinite future-input check")
          }
          for i in 0..<(cut * width) { maxFuture = max(maxFuture, abs(actual[i] - base[i])) }
          for i in 0..<cut {
            let j = 16 * width + i
            maxFuture = max(maxFuture, abs(actual[j] - base[j]))
          }
          if actual != base { futureResponses += 1 }
          boundaries += 1
        }
      }
      guard maxFuture == 0 else { throw BenchError("Future input affected an earlier frame") }
    }
    try runtime.reset(day: trial.day)
    var hidden = [Float]()
    var blank = [Float]()
    var blankWinners = [UInt8]()
    for start in stride(from: 0, to: n, by: 16) {
      let count = min(16, n - start)
      try runtime.append(recording, start: start, count: count)
      if let kernels, manifest.pureMetal {
        hidden += kernels.hiddenForVerification(count)
        blankWinners += try kernels.blankWinnersForVerification(count)
      }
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
    var indirectComparisons = 0
    for beam in kernels == nil || !diagnostics ? [1, 3] : [1, 2, 3, 4, 5, 6, 7, 8] {
      let hyp = try runtime.decode(beam: beam, final: true, maxTokens: budget)
      beams[String(beam)] = hyp.ids
      if let kernels, diagnostics {
        if kernels.options.gpuSearch {
          guard kernels.gpu.control.u32[25] == 0 else {
            throw BenchError("Stopped beam left the indirect execution range armed")
          }
          let evaluated = kernels.gpu.control.u32[2]
          let eligible = kernels.gpu.control.u32[26] != 0
          kernels.verifyDirectOnly = true
          let direct = try runtime.decode(beam: beam, final: true, maxTokens: budget)
          kernels.verifyDirectOnly = false
          guard direct.ids == hyp.ids, direct.logProbs == hyp.logProbs,
            kernels.gpu.control.u32[2] == evaluated
          else { throw BenchError("Indirect beam path, confidence or step count changed") }
          if eligible { indirectComparisons += 1 }
        }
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
      "future_boundaries": boundaries, "future_responses": futureResponses,
      "future_kv_bytes_compared": futureKVBytes,
      "future_logits_compared": futureLogits,
      "max_tail_score_delta": maxScoreError,
      "checkpoint_sha256": manifest.checkpointSha256, "val_index_sha256": manifest.valIndexSha256,
      "neural_capacity": manifest.neuralCapacity,
      "fp32_preprocess": manifest.dayAffines.dtype == "<f4",
      "quant": manifest.quant, "arch_variant": manifest.archVariant, "max_tokens": budget,
      "is_architecture_stub": manifest.isArchitectureStub, "in_channels": manifest.inChannels,
    ]
    if let kernels {
      result["kv_cache"] = kernels.options.kv.rawValue
      if manifest.pureMetal {
        result["blank_id"] = kernels.spec.blankId
        try Data(blankWinners).write(to: out.appendingPathComponent("blank_top.u8"))
      }
      if diagnostics {
        if manifest.pureMetal {
          result["initial_source_capacity"] = initialSource
          result["initial_self_capacity"] = initialSelf
          result["live_revision_guards"] = revisionGuards
        }
        result["public_counter_sets"] = (kernels.gpu.device.counterSets ?? []).map { set in
          ["name": set.name, "counters": set.counters.map { $0.name }] as [String: Any]
        }
      }
      result["neural_entry_mode"] = kernels.spec.neuralEntryMode ?? "double_gelu"
      result["quant_overrides"] = kernels.spec.quantOverrides ?? [:]
      result["weight_sha256"] = kernels.spec.weightSha256
      if diagnostics && kernels.options.beamDraft {
        let checks = try kernels.verifyLiveDraft()
        result["beam_draft_checks"] = checks.first
        result["second_draft_checks"] = checks.second
        result["commit_draft_checks"] = checks.commits
        result["deep_draft_checks"] = checks.deep
      }
      result["projected_vocab_rows"] = manifest.vocabSize - kernels.omittedVocabRows
      if manifest.calibration?.packedBytes != nil { result["fitted_weights"] = true }
      if manifest.pureMetal, recording.frames <= min(n, manifest.revisionLimit) {
        try runtime.beginRevision(recording)
        var h = try kernels.revisionHiddenForVerification()
        let reference = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
        var revised = reference
        let beam = kernels.options.revisionBeam
        var prediction = try runtime.decode(beam: beam, final: true, maxTokens: budget)
        if diagnostics && kernels.options.revisionDraft {
          // Force a disagreement at every possible verified position. A
          // deliberately stale suffix must never change a subsequent score.
          let expected = prediction.ids
          var probes = [[Int]]()
          if !expected.isEmpty && expected.count < budget { probes.append(expected) }
          let limit = min(16 - ids.count, budget - 1)
          if limit > 0 {
            for n in [1, 7, 8, 9, limit, limit + 1] where n < budget {
              var proposal = Array(expected.prefix(n))
              if n > proposal.count { proposal += Array(repeating: 4, count: n - proposal.count) }
              probes.append(proposal)
            }
            for i in 0..<min(limit, expected.count) {
              var proposal = Array(expected.prefix(limit))
              proposal[i] = (proposal[i] + 1) % runtime.meta.eosId
              probes.append(proposal)
            }
          }
          var checked = 0
          for proposal in probes {
            guard let answer = try kernels.verifyDraft(proposal, maxTokens: budget) else { continue }
            let offered = proposal.prefix(limit)
            let common = zip(offered, expected).prefix { $0.0 == $0.1 }.count
            guard Int(kernels.gpu.control.u32[7]) == common, answer.ids == expected,
              answer.logProbs == prediction.logProbs else {
              throw BenchError("Revision continuation changed a decision at position \(common)")
            }
            checked += 1
          }
          result["revision_draft_boundaries"] = checked
        }
        runtime.endRevision()
        if kernels.options.reuseFrontend {
          // Compare the two native paths before sending the saved-entry
          // tensors to the independent PyTorch bidirectional check.
          try kernels.beginArrivedForVerification(recording.frames)
          let saved = try kernels.revisionHiddenForVerification()
          let scores = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
          let answer = try kernels.search(committed: [], beam: beam, final: true, maxTokens: budget)
          kernels.endRevision()
          guard saved.count == h.count, scores.count == reference.count,
            h.allSatisfy(\.isFinite), reference.allSatisfy(\.isFinite) else {
            throw BenchError("Mismatched revision entry probes")
          }
          func difference(_ x: [Float], _ y: [Float]) -> Float {
            var error: Float = 0
            for i in x.indices { error = max(error, abs(x[i] - y[i])) }
            return error
          }
          result["entry_hidden_delta"] = difference(saved, h)
          result["entry_logit_delta"] = difference(scores, reference)
          result["entry_ids_equal"] = answer.ids == prediction.ids
          h = saved
          revised = scores
          prediction = answer
        }
        guard h.allSatisfy(\.isFinite), revised.allSatisfy(\.isFinite) else {
          throw BenchError("Nonfinite native revision")
        }
        try h.withUnsafeBytes { try Data($0).write(to: out.appendingPathComponent("revision_hidden.f32")) }
        try revised.withUnsafeBytes { try Data($0).write(to: out.appendingPathComponent("revision_logits.f32")) }
        result["revision_bins"] = recording.frames
        result["revision_beam"] = beam
        result["revision_ids"] = prediction.ids
        let resumed = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
        guard resumed == logits else { throw BenchError("Native revision changed live logits") }
        if diagnostics {
          let final = kernels.options.reuseFrontend
            ? try runtime.reviseArrivedTurn(frames: recording.frames, beam: beam, maxTokens: budget)
            : try runtime.reviseFinalTurn(recording, beam: beam, maxTokens: budget)
          let released = kernels.measurements(complete: false)
          guard final.ids == prediction.ids, final.logProbs == prediction.logProbs,
            released.encoderKvBytes == 0, released.crossKvBytes == 0, released.selfCapacity == 0,
            runtime.ctcBlankProb.isEmpty, !runtime.kernelReady,
            (try? runtime.decode(beam: 1, final: true, maxTokens: 1)) == nil,
            (try? runtime.append(recording, start: 0, count: 1)) == nil
          else { throw BenchError("Final revision changed a result or retained the live stream") }
          result["final_revision_checks"] = 1
          try runtime.reset(day: trial.day, revisionOnly: true)
          try runtime.beginRevision(recording)
          let standalone = try kernels.logitsForVerification(ids, tokens: tokens, parents: parents)
          runtime.endRevision()
          guard standalone == reference else { throw BenchError("Native revision retained live state") }
          result["revision_cache_checks"] = 2
          if samples > 0 {
            // Reuse the arrived recording and the warm standalone workspace.
            // These repeats are separate from the one-turn-per-trial timings.
            var encode = [Double](), gpu = [Double](), turn = [Double]()
            for _ in 0..<samples {
              try autoreleasepool {
                let started = clockMs()
                try runtime.beginRevision(recording)
                encode.append(clockMs() - started)
                gpu.append(kernels.revisionGpuMsForVerification)
                let repeatDecode = try runtime.decode(beam: beam, final: true, maxTokens: budget)
                runtime.endRevision()
                turn.append(clockMs() - started)
                guard repeatDecode.ids == prediction.ids, repeatDecode.logProbs == prediction.logProbs
                else { throw BenchError("Unstable native revision") }
              }
            }
            let stats = ["encoder_wall": Percentiles(encode), "encoder_gpu": Percentiles(gpu),
                         "turn_wall": Percentiles(turn)]
            result["warm_revision_ms"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(stats))
          }
        }
      }
    }
    if let kernels, diagnostics {
      result["long_tail_positions"] = capacity >= 18 ? capacity + ids.count : 0
      result["indirect_comparisons"] = indirectComparisons
      result["combined_arrival_checks"] = combinedChecks
      if kernels.gpu.projectsIntoCache {
        result["fused_kv_values_checked"] = try KernelChecks.projectedCache(kernels)
      }
      if kernels.options.kv.packsCross {
        result[kernels.gpu.q11 ? "q11_codes_checked" : "q8_codes_checked"] = try KernelChecks.cacheCodec(kernels)
      }
      result["fixed_search_checks"] = try KernelChecks.search(kernels)
      result["duplicate_mass_checks"] = try kernels.verifyDuplicateProjection()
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
