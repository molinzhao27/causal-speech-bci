import CoreML
import Foundation

enum V2dMode: String, CaseIterable, Codable {
  case greedy, beam3, pass2, beam8

  var displayName: String {
    switch self {
    case .greedy: "Greedy"
    case .beam3: "Beam-3"
    case .beam8: "Beam-8"
    case .pass2: "Pass-2 revision (non-causal)"
    }
  }

  var beamWidth: Int { self == .beam8 ? 8 : (self == .beam3 ? 3 : 1) }

  func executionMode(bins: Int, pass2MaxBins: Int) -> Self {
    self == .pass2 && bins > min(1500, pass2MaxBins) ? .greedy : self
  }
}

struct V2dAutorunOptions {
  let directory, output: URL
  let compute: Compute
  let paced, plans: Bool
  let modes: [V2dMode]
  let stepsPerSubmission: Int

  // The app and CLI share the same runner. Keep the existing view signature
  // and read the optional launch setting only in headless iOS runs.
  static func launchSteps(_ arguments: [String]) throws -> Int {
    guard arguments.contains("--autorun-v2d"), let index = arguments.firstIndex(of:"--steps-per-submission")
    else { return 1 }
    guard index + 1 < arguments.count, let steps = Int(arguments[index+1]), (1...8).contains(steps)
    else { throw BenchError("Expected 1 to 8 decoder steps per submission") }
    return steps
  }

  init(arguments: [String], documents: URL) throws {
    guard let start = arguments.firstIndex(of: "--autorun-v2d") else {
      throw BenchError("Missing --autorun-v2d")
    }
    stepsPerSubmission = try Self.launchSteps(arguments)
    var args = arguments.dropFirst(start + 1).makeIterator()
    let usage = BenchError("Expected --autorun-v2d FOLDER --val-only [--skip-plans] [--steps-per-submission 1..8] --compute CPU_AND_NE|ALL --paced 0|1 --modes greedy,beam3,beam8,pass2 --out FILENAME")
    guard let folder = args.next(), !folder.hasPrefix("--") else { throw usage }
    var options = [String: String]()
    var flags = Set<String>()
    while let key = args.next() {
      if ["--val-only", "--skip-plans"].contains(key) {
        guard flags.insert(key).inserted else { throw usage }
        continue
      }
      guard ["--compute", "--paced", "--modes", "--out", "--steps-per-submission"].contains(key),
        options[key] == nil, let value = args.next(), !value.hasPrefix("--")
      else { throw usage }
      options[key] = value
    }
    plans = !flags.contains("--skip-plans")
    guard flags.contains("--val-only"), let filename = options["--out"], !filename.contains("/"),
      let units = [Compute.ane, .all].first(where: { $0.v2dName == options["--compute"] }),
      let pace = options["--paced"], ["0", "1"].contains(pace),
      let selection = options["--modes"]
    else { throw usage }
    let components = folder.components(separatedBy: "/") + [filename]
    guard components.allSatisfy({ !["", ".", ".."].contains($0) }) else { throw usage }
    let root = documents.standardizedFileURL.resolvingSymlinksInPath()
    directory = root.appendingPathComponent(folder, isDirectory: true).resolvingSymlinksInPath()
    output = root.appendingPathComponent(filename).resolvingSymlinksInPath()
    guard directory.path.hasPrefix(root.path + "/"), output.deletingLastPathComponent().path == root.path,
      directory.path != output.path else { throw usage }
    compute = units
    paced = pace == "1"
    modes = try selection.components(separatedBy: ",").map {
      guard let mode = V2dMode(rawValue: $0) else { throw usage }
      return mode
    }
    guard Set(modes).count == modes.count else { throw usage }
  }
}

struct V2dCorpus: Decodable {
  struct Item: Decodable {
    let trialId, day, bins: Int
    let ref, spikesFile: String
  }
  struct Config: Decodable { let cleanUpTokenizationSpaces: Bool }
  let split, valIndexSha256: String
  let chunkBins, binMs, flushBins: Int
  let config: Config
  let dtype: V2dSamples?
  let trials: [Item]

  func validate(for m: V2dManifest) throws {
    let eligibleDays = Set(m.dayAffines.dayIds)
    guard split == "val", valIndexSha256 == m.valIndexSha256,
      binMs == 20, chunkBins == 16, (0...m.neuralCapacity).contains(flushBins),
      !trials.isEmpty, Set(trials.map(\.trialId)).count == trials.count,
      trials.allSatisfy({
        $0.bins > 0 && $0.trialId >= 0 && $0.day >= 0 && eligibleDays.contains($0.day)
          && $0.spikesFile == "Spikes/trial_" + String($0.trialId) + ".bin"
      })
    else {
      throw BenchError(
        "Corpus must match the bundle's validation index, recording days and recording format")
    }
  }
}

struct V2dTrialRow: Codable {
  let trial, day, bins: Int
  let mode: V2dMode
  let reference, text: String
  let ids: [Int]
  let wordEdits, referenceWords: Int
  let revisionFallback: Bool
}

struct V2dSummary: Encodable {
  let wordEdits, referenceWords: Int
  var wer: Double { Double(wordEdits) / Double(max(1, referenceWords)) }
  enum CodingKeys: String, CodingKey { case wordEdits, referenceWords, wer }
  func encode(to encoder: Encoder) throws {
    var c = encoder.container(keyedBy: CodingKeys.self)
    try c.encode(wordEdits, forKey: .wordEdits)
    try c.encode(referenceWords, forKey: .referenceWords)
    try c.encode(wer, forKey: .wer)
  }
}

struct V2dChunkTiming {
  static let periodMs = 320
  private(set) var chunks = 0, overBudget = 0
  private(set) var maxOverrunMs = 0.0
  private(set) var maxWakeupJitterMs: Double?

  static func arrival(_ chunkIndex: Int, from origin: ContinuousClock.Instant) -> ContinuousClock.Instant {
    origin.advanced(by: .milliseconds((chunkIndex + 1) * periodMs))
  }

  mutating func waitForArrival(_ chunkIndex: Int, from origin: ContinuousClock.Instant) async throws {
    let clock = ContinuousClock()
    let deadline = Self.arrival(chunkIndex, from: origin)
    guard clock.now < deadline else { return }  // Already busy at arrival. There is no wakeup to time.
    try await clock.sleep(until: deadline, tolerance: .zero)
    let lag = deadline.duration(to: clock.now).components
    let ms = Double(lag.seconds) * 1000 + Double(lag.attoseconds) / 1e15
    maxWakeupJitterMs = max(maxWakeupJitterMs ?? 0, ms)
  }

  mutating func record(computeMs: Double) {
    chunks += 1
    let excess = computeMs - Double(Self.periodMs)
    if excess > 0 {
      overBudget += 1
      maxOverrunMs = max(maxOverrunMs, excess)
    }
  }
}

struct KernelMeasurements: Encodable {
  let backend, encoderQuant, weightSha256: String
  let weightBytes, decoderLayers, stepsPerSubmission, searchSubmissions, autoregressiveSteps: Int
  let metalAllocatedBytes, selfKvBytes: Int
  let gpuMs: [String: Percentiles]
}

struct V2dReport: Encodable {
  let schemaVersion = 1, split = "val"
  let bundleSchemaVersion, dModel, nLayers, nHeads, maxTokens, finalFlushBins: Int
  let checkpointSha256, valIndexSha256, archVariant, attnImpl, quant: String
  let isArchitectureStub: Bool
  let computeUnits: String, policy: V2dPolicy
  let deviceModel, os: String
  let pacingMode: Pacing
  let liveChunksMeasured, chunksOver320ms: Int
  let maxChunkOverrunMs: Double
  @Nullable var maxWakeupJitterMs: Double?
  let initialThermalState, maxThermalState: String
  let lowPowerMode: Bool
  @Nullable var batteryLevel: Float?
  let plan: [String: PlanEstimate], planErrors: [String: String]
  let latencyMs: [String: Percentiles]
  let runPeakPhysFootprintMb, processPeakPhysFootprintMb: Double
  let modes: [String: V2dSummary]
  let completed: Bool
  let trials: [V2dTrialRow]
  let kernels: KernelMeasurements?
  let taskWork: [String: V2dTaskWork.Totals]

  enum CodingKeys: String, CodingKey {
    case schemaVersion, split, bundleSchemaVersion, dModel, nLayers, nHeads, maxTokens, finalFlushBins
    case checkpointSha256, valIndexSha256, archVariant, attnImpl, quant, isArchitectureStub
    case computeUnits, policy, deviceModel, os, pacingMode, liveChunksMeasured
    case chunksOver320ms = "chunks_over_320ms"
    case maxChunkOverrunMs, maxWakeupJitterMs, initialThermalState, maxThermalState, lowPowerMode, batteryLevel
    case plan, planErrors, latencyMs, runPeakPhysFootprintMb, processPeakPhysFootprintMb, modes, completed, trials, kernels, taskWork
  }

  func save(_ url: URL) throws {
    let json = JSONEncoder()
    json.keyEncodingStrategy = .convertToSnakeCase
    try json.encode(self).write(to: url, options: .atomic)
  }
}

extension Compute {
  var v2dName: String {
    switch self {
    case .ane: "CPU_AND_NE"
    case .all: "ALL"
    case .cpuOnly: "CPU_ONLY"
    case .gpu: "CPU_AND_GPU"
    }
  }
}

// Public entry points for CLI and app use the same serialized engine, policy and timing boundaries.
extension CausalStreamingEngine {
  static func runV2d(
    directory: URL, corpusURL: URL, compute: Compute = .ane, policy: V2dPolicy = .confidence,
    modes: [V2dMode] = V2dMode.allCases, maxTokens: Int = 48, plans: Bool = true,
    paced: Bool = false, stepsPerSubmission requestedSteps: Int? = nil, destination: URL, progress: @Sendable (String) async -> Void = { _ in }
  ) async throws -> V2dReport {
    let stepsPerSubmission = try requestedSteps ?? V2dAutorunOptions.launchSteps(ProcessInfo.processInfo.arguments)
    let monitor = await RunMonitor()
    let initial = await Conditions()
    var peak = footprint().current
    let corpus = try v2dJSON(V2dCorpus.self, corpusURL)
    let manifest = try v2dJSON(V2dManifest.self, directory.appendingPathComponent("bundle_manifest.json"))
    try manifest.validate()
    try corpus.validate(for: manifest)
    let modes = modes == V2dMode.allCases ? modes.filter {
      !($0 == .beam8 && manifest.metal == nil || $0 == .pass2 && manifest.pureMetal)
    } : modes
    guard !modes.isEmpty, Set(modes).count == modes.count, (1...8).contains(stepsPerSubmission),
      (manifest.metal != nil || (stepsPerSubmission == 1 && !modes.contains(.beam8))),
      !(manifest.pureMetal && modes.contains(.pass2)) else {
      throw BenchError("Invalid replay modes")
    }
    let bundle = try V2dCompiledBundle(directory: directory, validatedManifest: manifest)
    let m = bundle.manifest
    var plan = [String: PlanEstimate]()
    var planErrors = [String: String]()
    if plans {
      var pending = m.functions.keys.sorted()
      // A freshly transferred multi-function package can fail its first metadata read.
      // Retry only those names, after all other plans have released their handles.
      for _ in 0..<2 {
        for name in pending {
          let schema = m.functions[name]!
          try Task.checkCancellation()
          await progress("Reading compute plan · " + name)
          let config = MLModelConfiguration()
          config.functionName = name
          config.computeUnits = compute.units
          do {
            guard
              let item = try await PlanEstimate.read(
                bundle.paths[schema.package]!, configuration: config)
            else { throw BenchError("No ML Program plan for " + name) }
            plan[name] = item
            planErrors.removeValue(forKey: name)
          } catch { planErrors[name] = error.localizedDescription }
          peak = max(peak, footprint().current)
        }
        pending = planErrors.keys.sorted()
        if pending.isEmpty { break }
      }
    }
    await progress("Loading validation models…")
    let runtime = try autoreleasepool {
      try V2d(bundle: bundle, compute: compute, cleanup: corpus.config.cleanUpTokenizationSpaces)
    }
    runtime.kernels?.stepsPerSubmission = stepsPerSubmission
    guard maxTokens >= 1, maxTokens <= m.cacheSize - runtime.meta.prefixTokens.count else {
      throw BenchError("Invalid replay token budget")
    }
    // Slots preserve corpus order and caller-specified mode order in partial and complete reports.
    var slots = [V2dTrialRow?](repeating: nil, count: corpus.trials.count * modes.count)
    var chunks = [Double]()
    var beamChunks = [Double](), wideChunks = [Double]()
    var revisions = [Double]()
    var timing = V2dChunkTiming()
    var taskWork = [String: V2dTaskWork]()
    func snapshot(_ complete: Bool) async throws -> V2dReport {
      let rows = slots.compactMap { $0 }
      var scores = [String: V2dSummary]()
      for mode in modes {
        let results = rows.filter { $0.mode == mode }
        scores[mode.rawValue] = V2dSummary(
          wordEdits: results.reduce(0) { $0 + $1.wordEdits },
          referenceWords: results.reduce(0) { $0 + $1.referenceWords })
      }
      let maxThermal = await MainActor.run {
        monitor.sampleThermal()
        return thermalName(monitor.maxThermal)
      }
      let memory = footprint()
      peak = max(peak, memory.current)
      let stats = runtime.kernels?.metrics
      let kernels = m.metal.map { spec in
        KernelMeasurements(backend: m.pureMetal ? "metal" : "coreml_encoder_metal_decoder",
          encoderQuant: spec.encoderQuant, weightSha256: spec.weightSha256, weightBytes: spec.weightBytes,
          decoderLayers: spec.nDecLayers, stepsPerSubmission: stepsPerSubmission,
          searchSubmissions: stats?.submissions ?? 0, autoregressiveSteps: stats?.steps ?? 0,
          metalAllocatedBytes: runtime.kernels?.allocatedBytes ?? 0,
          selfKvBytes: runtime.kernels?.selfKVBytes ?? 0,
          gpuMs: stats?.gpuMs.mapValues { Percentiles($0) } ?? [:])
      }
      let report = V2dReport(
        bundleSchemaVersion: m.schemaVersion, dModel: m.dModel, nLayers: m.nLayers,
        nHeads: m.nHeads, maxTokens: maxTokens, finalFlushBins: corpus.flushBins,
        checkpointSha256: m.checkpointSha256, valIndexSha256: m.valIndexSha256,
        archVariant: m.archVariant,
        attnImpl: m.attnImpl, quant: m.quant, isArchitectureStub: m.isArchitectureStub,
        computeUnits: m.pureMetal ? "METAL" : compute.v2dName + (m.metal == nil ? "" : "+METAL"),
        policy: policy, deviceModel: deviceModel(),
        os: ProcessInfo.processInfo.operatingSystemVersionString, pacingMode: paced ? .live : .sweep,
        liveChunksMeasured: timing.chunks, chunksOver320ms: timing.overBudget,
        maxChunkOverrunMs: timing.maxOverrunMs, maxWakeupJitterMs: timing.maxWakeupJitterMs,
        initialThermalState: thermalName(initial.thermal), maxThermalState: maxThermal,
        lowPowerMode: initial.lowPower, batteryLevel: initial.batteryLevel, plan: plan,
        planErrors: planErrors,
        latencyMs: [
          "causal_step": Percentiles(runtime.encoderMs),
          "ingest_cross_chunk": Percentiles(runtime.ingestMs),
          "prefill": Percentiles(stats?.prefill ?? runtime.prefillMs),
          "decode_step_b1": Percentiles(stats?.step1 ?? runtime.step1Ms),
          "decode_step_b3": Percentiles(stats?.step3 ?? runtime.step3Ms),
          "decode_step_b8": Percentiles(stats?.step8 ?? []),
          "decode_batch": Percentiles(stats?.batched ?? []),
          "full_chunk": Percentiles(chunks + beamChunks + wideChunks), "full_chunk_b1": Percentiles(chunks),
          "full_chunk_b3": Percentiles(beamChunks), "full_chunk_b8": Percentiles(wideChunks),
          "pass2_turn": Percentiles(revisions),
        ],
        runPeakPhysFootprintMb: peak, processPeakPhysFootprintMb: memory.peak,
        modes: scores, completed: complete, trials: rows, kernels: kernels,
        taskWork: taskWork.mapValues { $0.totals })
      try report.save(destination)
      return report
    }
    _ = try await snapshot(false)
    for mode in V2dMode.allCases {
      var prepared = false
      for (index, trial) in corpus.trials.enumerated() {
        try Task.checkCancellation()
        // A long Pass-2 turn uses the same greedy decode, even for a Pass-2-only request.
        let outputs = modes.indices.filter {
          modes[$0].executionMode(bins: trial.bins, pass2MaxBins: m.pass2MaxBins) == mode
        }
        guard !outputs.isEmpty else { continue }
        if !prepared {
          await progress("Loading " + mode.displayName)
          try autoreleasepool { try runtime.prepareBenchmarkMode(mode) }
          prepared = true
        }
        await progress("\(index + 1)/\(corpus.trials.count) · Trial \(trial.trialId) · \(mode.displayName)")
        let url = corpusURL.deletingLastPathComponent().appendingPathComponent(trial.spikesFile)
        let recording = try V2dRecording(
          Data(contentsOf: url, options: .mappedIfSafe), frames: trial.bins,
          channels: m.inChannels, dtype: corpus.dtype ?? .fp16)
        runtime.reserveSamples(frames: recording.frames, flush: corpus.flushBins, maxTokens: maxTokens)
        try autoreleasepool { try runtime.reset(day: trial.day, revisionOnly: mode == .pass2) }
        // Sample outside the timed operations. Each physical replay is
        // charged once, even when Pass 2 reuses a long trial's greedy result.
        let startEnergy = V2dTaskWork.cpuEnergyNj()
        let startWork = clockMs()
        let ids: [Int]
        if mode == .pass2 {
          let t = clockMs()
          try runtime.beginRevision(recording)
          ids = try runtime.search(committed: [], beam: 1, final: true, maxTokens: maxTokens).ids
          revisions.append(clockMs() - t)
          peak = max(peak, footprint().current)
          runtime.endRevision()
        } else {
          let beam = mode.beamWidth
          var display = V2dDisplay(policy)
          var cursor = 0
          let origin = ContinuousClock.now
          for start in stride(from: 0, to: trial.bins, by: 16) {
            try Task.checkCancellation()
            if paced { try await timing.waitForArrival(start / 16, from: origin) }
            let t = clockMs()
            let end = min(trial.bins, start + 16)
            let final = end == trial.bins
            let cap = final ? m.neuralCapacity : m.neuralCapacity / 16 * 16
            let observed = min(end, cap)
            let finish = observed + (final ? min(corpus.flushBins, cap - observed) : 0)
            let ingested = finish - cursor
            try autoreleasepool {
              while cursor < finish {
                let count = min(16, finish - cursor)
                try runtime.append(recording, start: cursor, count: count)
                cursor += count
              }
              let prefix = display.committed
              let hyp = try runtime.search(
                committed: prefix, beam: beam, final: final, maxTokens: maxTokens)
              try display.update(hyp, final: final, tokenizer: runtime.tokenizer) {
                try runtime.scoreTail(committed: prefix, tail: $0, beam: beam)
              }
            }
            let elapsed = clockMs() - t
            timing.record(computeMs: elapsed)
            if !final && ingested == 16 {
              if beam == 1 {
                chunks.append(elapsed)
              } else {
                if beam == 3 { beamChunks.append(elapsed) } else { wideChunks.append(elapsed) }
              }
            }
            peak = max(peak, footprint().current)
          }
          ids = display.display
        }
        let elapsed = clockMs() - startWork
        taskWork[mode.rawValue, default: V2dTaskWork()].record(
          start: startEnergy, end: V2dTaskWork.cpuEnergyNj(), elapsedMs: elapsed,
          arrivals: mode == .pass2 ? 0 : (trial.bins + 15) / 16)
        let text = runtime.tokenizer.text(ids)
        let words = normalizedWords(trial.ref)
        let edits = align(words, normalizedWords(text)).edits
        for output in outputs {
          slots[index * modes.count + output] = V2dTrialRow(
            trial: trial.trialId, day: trial.day, bins: trial.bins, mode: modes[output],
            reference: trial.ref, text: text, ids: ids, wordEdits: edits,
            referenceWords: words.count, revisionFallback: mode != modes[output])
        }
        _ = try await snapshot(false)
      }
    }
    return try await snapshot(true)
  }
}
