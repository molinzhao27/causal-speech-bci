import Foundation
import Metal

// Only the replay harness sleeps. A live source supplies its own timestamps.
// A one-shot dispatch timer avoids the large wake coalescing observed with
// ContinuousClock.sleep on an idle Mac. Keep the fixed arrival grid even
// after an overrun and never spin or warm the GPU during the idle interval.
enum MetalArrival {
  static func wait(until deadline: ContinuousClock.Instant) async throws {
    let clock = ContinuousClock()
    while clock.now < deadline {
      try Task.checkCancellation()
      let timer = DispatchSource.makeTimerSource(flags: .strict, queue: .global(qos: .userInitiated))
      await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
        timer.setEventHandler { continuation.resume() }
        let delay = clock.now.duration(to: deadline).components
        let ns = max(0, delay.seconds * 1_000_000_000 + delay.attoseconds / 1_000_000_000)
        timer.schedule(deadline: .now() + .nanoseconds(Int(ns)), leeway: .nanoseconds(0))
        timer.activate()
      }
      timer.cancel()
    }
    try Task.checkCancellation()
  }
}

// Record a single autoregressive step once. Each dispatch depends on the
// previous one, including uses of the untracked scratch buffer. The final
// dispatch clears the GPU execution range on WAIT, EOS, exhaustion or error.
// A zero-length range launches no subsequent compute kernels.
final class MetalBeamCommands {
  struct Key: Equatable {
    let selfBuffer, sourceBuffer: ObjectIdentifier
    let sourceCapacity, sourceSpan, beam: Int
  }

  private(set) var key: Key
  private var cross = [(index: Int, layer: Int, rows: Int)]()
  let commands: MTLIndirectCommandBuffer
  let constants, search, control: MTLBuffer
  private(set) var count = 0
  private var stepWidth = 0
  private var resources = [MTLResource]()
  private var known = Set<ObjectIdentifier>()
  private var current: MTLIndirectComputeCommand?

  // The decoder reads one page table. Bind that table once, but declare
  // its current backing pages at execution time. Keeping old pages in
  // resources would retain them after a short turn releases its surplus.
  private var pagedSource: MetalCache?

  func readSource(_ source: MetalCache) {
    precondition(pagedSource == nil || pagedSource === source)
    pagedSource = source
  }

  init(_ gpu: MetalContext, key: Key, layers: Int) throws {
    self.key = key
    control = gpu.control
    // Upper bound per block includes split/merge self and cross attention.
    // Beam three can use an otherwise identical block for its best one
    // or two parents when the remaining paths cannot beat a terminal.
    let limit = (layers * 20 + 8) * (key.beam == 3 ? 3 : 1)
    let desc = MTLIndirectCommandBufferDescriptor()
    desc.commandTypes = .concurrentDispatch
    desc.inheritPipelineState = false
    desc.inheritBuffers = false
    desc.maxKernelBufferBindCount = 10
    guard let icb = gpu.device.makeIndirectCommandBuffer(
      descriptor: desc, maxCommandCount: limit, options: .storageModeShared)
    else { throw BenchError("Cannot allocate GPU beam commands") }
    commands = icb
    commands.label = "Autoregressive beam step"
    constants = try gpu.buffer(512 * limit, "Beam dispatch parameters", shared: true)
    search = try gpu.buffer(256, "Beam search parameters", shared: true)
  }

  private func register(_ buffer: MTLBuffer) {
    if known.insert(ObjectIdentifier(buffer)).inserted { resources.append(buffer) }
  }

  func start(_ pipeline: MTLComputePipelineState) {
    let command = commands.indirectComputeCommandAt(count)
    current = command
    command.setComputePipelineState(pipeline)
    command.setBarrier()
    bind(control, 7, 0)
  }

  func bind(_ buffer: MTLBuffer, _ index: Int, _ offset: Int) {
    register(buffer)
    current!.setKernelBuffer(buffer, offset: offset, at: index)
  }

  func args(_ values: [Int], _ index: Int) {
    let word = count * 128 + (index == 5 ? 64 : 0)
    for i in values.indices { constants.u32[word + i] = UInt32(values[i]) }
    bind(constants, index, word * 4)
  }

  func dispatch(_ grid: MTLSize, _ threads: MTLSize) {
    current!.concurrentDispatchThreadgroups(grid, threadsPerThreadgroup: threads)
    current = nil
    count += 1
  }

  func finishVariant(_ index: Int) throws {
    if index == 0 { stepWidth = count }
    guard stepWidth > 0, count == (index + 1) * stepWidth else {
      throw BenchError("Mismatched indirect beam programs")
    }
  }

  func markCross(layer: Int, rows: Int) {
    cross.append((count, layer, rows))
  }

  // Page growth leaves the GPU table, decoder, and all bound offsets
  // intact. Only cross attention and its merge change shape. Rewrite those
  // two commands for each layer and parent count, between submissions.
  func resize(_ next: Key, update: (Int, Int) -> Void) throws -> Int {
    guard key.sourceBuffer == next.sourceBuffer, key.selfBuffer == next.selfBuffer,
      key.beam == next.beam, key.sourceSpan > 32, next.sourceSpan > 32, !cross.isEmpty
    else { return 0 }
    let end = count
    defer { count = end }
    key = next
    for item in cross {
      count = item.index
      commands.indirectComputeCommandAt(count).reset()
      commands.indirectComputeCommandAt(count + 1).reset()
      update(item.layer, item.rows)
      guard count == item.index + 2 else { throw BenchError("Unexpected paged attention program") }
    }
    return 2 * cross.count
  }

  func prepare(_ args: [Int], prefix: Int, visible: Int) {
    for i in args.indices { search.u32[i] = UInt32(args[i]) }
    // MTLIndirectCommandBufferExecutionRange at byte 96, then live lengths.
    control.u32[24] = 0
    control.u32[25] = UInt32(stepWidth)
    control.u32[26] = UInt32(prefix)
    control.u32[27] = UInt32(visible)
  }

  func execute(_ e: MetalDispatch, steps: Int, first: Int) {
    e.indirectRanges = steps
    e.firstStep = first
    e.indirectWidth = stepWidth
    let encoder = e.direct!
    encoder.useResources(resources, usage: [.read, .write])
    pagedSource?.use(e)
    for _ in 0..<steps {
      encoder.executeCommandsInBuffer(commands, indirectBuffer: control, offset: 96)
    }
  }
}

// Same bindings for ordinary, verification and indirect dispatch. The
// constants in an ICB must outlive the CPU encode call (no setBytes there).
final class MetalDispatch {
  var dispatches = 0, indirectRanges = 0, firstStep = 0, indirectWidth = 0
  let direct: MTLComputeCommandEncoder?
  let recording: MetalBeamCommands?
  init(_ encoder: MTLComputeCommandEncoder) { direct = encoder; recording = nil }
  init(recording: MetalBeamCommands) { direct = nil; self.recording = recording }

  @inline(__always) func setComputePipelineState(_ pipeline: MTLComputePipelineState) {
    if let direct { direct.setComputePipelineState(pipeline) } else { recording!.start(pipeline) }
  }

  @inline(__always) func bind(_ buffer: MTLBuffer, _ index: Int, offset: Int = 0) {
    if let direct { direct.setBuffer(buffer, offset: offset, index: index) }
    else { recording!.bind(buffer, index, offset) }
  }
  @inline(__always) func bind(_ w: MetalWeight, _ index: Int) { bind(w.buffer, index, offset: w.offset) }

  @inline(__always) func args(_ values: [Int], _ index: Int) {
    if let direct {
      withUnsafeTemporaryAllocation(of: UInt32.self, capacity: values.count) { words in
        for i in values.indices { words[i] = UInt32(values[i]) }
        direct.setBytes(words.baseAddress!, length: words.count * 4, index: index)
      }
    } else {
      recording!.args(values, index)
    }
  }

  @inline(__always) func searchArgs(_ values: [Int], _ index: Int) {
    if let recording { recording.bind(recording.search, index, 0) }
    else { args(values, index) }
  }

  @inline(__always) func groups(_ width: Int, _ height: Int = 1, _ depth: Int = 1, threads: Int = 32) {
    let grid = MTLSize(width: width, height: height, depth: depth)
    let group = MTLSize(width: threads, height: 1, depth: 1)
    if let direct {
      dispatches += 1
      direct.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
    }
    else { recording!.dispatch(grid, group) }
  }
}
