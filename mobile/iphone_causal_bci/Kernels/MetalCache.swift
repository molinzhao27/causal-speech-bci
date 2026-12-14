import Foundation
import Metal

// One 128-position page contains all layers. Page starts are multiples of
// the Flash key tile. Metal 3 tier-2 devices can read these addresses directly
// from an argument buffer. A contiguous path handles the simulator and short
// caches. Growth never reallocates any resident page on the fast path.
// Position t is the time within a layer, followed by the beam slot.
// FP16 stores two vectors. Each packed K/V head uses one half scale
// or a pair of scales for two 32-channel groups. Codes use one byte each
// for Q8 and 88 bytes per 64 Q11 codes.
final class MetalCache {
  let packed: Bool
  private var scaleBytes: Int { gpu.scaleBytes }
  private var wide: Bool { packed && gpu.q11 }
  private var maxCode: Float { wide ? 1023 : 127 }
  let layers, slabDepth, rowBytes, limit: Int
  private let gpu: MetalContext
  private let d, heads: Int
  private let label: String
  private var table: MTLBuffer?
  let page: Int
  private(set) var capacity = 0
  private(set) var slots = 1
  private(set) var buffers = [MTLBuffer]()
  var bytes: Int { buffers.reduce(0) { $0 + $1.length } + (table?.length ?? 0) }

  init(_ gpu: MetalContext, _ m: V2dManifest, layers: Int, packed: Bool, label: String,
       decoder: Bool = false, depth: Int = 2) {
    self.gpu = gpu
    self.packed = packed
    self.layers = layers
    self.label = label
    d = m.dModel
    heads = m.nHeads
    let payload = gpu.q11 ? 88 : d / heads
    rowBytes = packed ? 2 * heads * (payload + gpu.scaleBytes) : 4 * d
    limit = decoder ? m.cacheSize : m.maxSourcePositions
    #if targetEnvironment(simulator)
      page = 0
    #else
      page = !decoder && limit > 128 && gpu.device.argumentBuffersSupport == .tier2
        && gpu.device.supportsFamily(.metal3) && 128 * layers * rowBytes <= gpu.device.maxBufferLength ? 128 : 0
    #endif
    slabDepth = page > 0 ? layers :
      min(depth, layers, max(1, gpu.device.maxBufferLength / (limit * rowBytes * (decoder ? 8 : 1))))
  }

  @inline(__always) func buffer(_ layer: Int) -> MTLBuffer { table ?? buffers[layer / slabDepth] }
  @inline(__always) func use(_ e: MetalDispatch, write: Bool = false) {
    guard table != nil else { return }
    if let encoder = e.direct {
      encoder.useResources(buffers, usage: write ? [.read, .write] : .read)
    } else {
      precondition(!write)
      e.recording!.readSource(self)
    }
  }

  // In a paged 64-wide source, group 32 code rows and their half
  // scales per head. This is also the native Flash tile.
  private var headTiles: Bool { page > 0 && packed && d == 64 * heads }
  private func offsets(head: Int, time: Int) -> (code: Int, scale: Int) {
    if headTiles {
      let payload = wide ? 88 : 64
      let base = head * 32 * (payload + scaleBytes)
      return (base + time % 32 * payload, base + 32 * payload + time % 32 * scaleBytes)
    }
    let payload = wide ? 88 : d / heads
    return (head * payload, 2 * heads * payload + head * scaleBytes)
  }

  private func address(layer: Int, time: Int) -> UnsafeMutableRawPointer {
    if page > 0 {
      let start = headTiles ? time / 32 * 32 : time
      return buffers[time / page].contents().advanced(by: (layer * page + start % page) * rowBytes)
    }
    return buffer(layer).contents().advanced(by: (local(layer) * capacity + time) * rowBytes)
  }
  @inline(__always) func local(_ layer: Int) -> Int { layer % slabDepth }

  // Called only between completed submissions. Copy shared pages verbatim,
  // including scales and pinned sinks. Decoder prompts start a fresh tree.
  func release() {
    table = nil
    buffers.removeAll()
    capacity = 0
    slots = 1
  }

  // Called at a completed live-turn boundary. Keep the table and a
  // single spare page so small changes in length do not churn allocations.
  // A later growth cycle installs fresh addresses before the next dispatch.
  func trim(after length: Int) -> Int {
    guard let table, page > 0, length > 0, length < capacity else { return 0 }
    let keep = (length + page - 1) / page + 1
    let freed = buffers.count - keep
    guard freed > 0 else { return 0 }
    memset(table.contents().advanced(by: keep * 8), 0, freed * 8)
    buffers.removeLast(freed)
    capacity = keep * page
    return freed * page * rowBytes * layers
  }

  func reserve(_ count: Int, slots newSlots: Int = 1, preserve: Bool = true) throws {
    guard (1...limit).contains(count), (1...8).contains(newSlots) else {
      throw BenchError("Invalid KV growth request")
    }
    if capacity >= count && slots >= newSlots { return }
    if page > 0 {
      guard newSlots == 1 else { throw BenchError("Invalid paged KV growth") }
      if table == nil { table = try gpu.buffer(8 * ((limit + page - 1) / page), label + " pages", shared: true) }
      while capacity < count {
        let b = try gpu.buffer(page * layers * rowBytes, label, shared: true)
        guard b.gpuAddress != 0 else { throw BenchError("Metal could not address a KV page") }
        table!.contents().assumingMemoryBound(to: UInt64.self)[buffers.count] = b.gpuAddress
        buffers.append(b)
        capacity = min(limit, capacity + page)
      }
      return
    }
    let width = max(slots, newSlots)
    let stride = preserve ? (count <= 512 ? 128 : 256) : 4
    let next = min(limit, max(capacity, (count + stride - 1) / stride * stride))
    guard !preserve || slots == width else {
      throw BenchError("Invalid KV growth request")
    }
    do {
      for (index, layer) in Swift.stride(from: 0, to: layers, by: slabDepth).enumerated() {
        try autoreleasepool {
          let height = min(layers - layer, slabDepth)
          let b = try gpu.buffer(next * width * rowBytes * height, label, shared: preserve)
          if index < buffers.count {
            if preserve {
              for l in 0..<height {
                let size = capacity * width * rowBytes
                memcpy(b.contents().advanced(by: l * next * width * rowBytes),
                       buffers[index].contents().advanced(by: l * size), size)
              }
            }
            buffers[index] = b
          } else {
            buffers.append(b)
          }
        }
      }
    } catch {
      // Do not expose a partially resized set of slabs on the next reset.
      buffers.removeAll()
      capacity = 0
      throw error
    }
    capacity = next
    slots = width
  }

  // The background is a short, immutable snapshot captured between GPU
  // submissions. Copy only valid rows. The padding of a reused source page
  // may still contain data from a previous recording.
  func snapshot(_ m: V2dManifest, count: Int) throws -> MetalCache {
    guard slots == 1, count > 0, count <= capacity else { throw BenchError("Invalid background KV") }
    let copy = MetalCache(gpu, m, layers: layers, packed: packed, label: "Silence cross KV")
    try copy.reserve(count)
    for layer in 0..<layers {
      for time in stride(from: 0, to: count, by: 32) {
        let src = address(layer: layer, time: time)
        let dst = copy.address(layer: layer, time: time)
        let n = min(32, count - time)
        if headTiles && n < 32 {
          for head in 0..<(2 * heads) {
            let at = offsets(head: head, time: time)
            memcpy(dst + at.code, src + at.code, n * (wide ? 88 : 64))
            memcpy(dst + at.scale, src + at.scale, n * scaleBytes)
          }
        } else {
          memcpy(dst, src, n * rowBytes)
        }
      }
    }
    return copy
  }

  // Each group of eight low bytes in Q11 has a 24-bit high plane.
  static func code(_ p: UnsafePointer<UInt8>, _ i: Int, wide: Bool) -> Int {
    if !wide { return Int(Int8(bitPattern: p[i])) }
    let j = 64 + (i / 8) * 3
    let high = Int(p[j]) | Int(p[j + 1]) << 8 | Int(p[j + 2]) << 16
    return (Int(p[i]) | ((high >> (i % 8 * 3)) & 7) << 8) - 1024
  }

  func seed(_ sinks: [String: NumpyTensor], prefix: String, count: Int) throws {
    try reserve(count)
    let hd = d / heads
    for (axis, name) in ["k", "v"].enumerated() {
      guard let tensor = sinks[prefix + "_" + name + "_cache"],
        tensor.shape == [layers, heads, count, hd], tensor.dtype == "<f2"
      else { throw BenchError("Invalid Metal KV seed") }
      try tensor.bytes.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: Float16.self).baseAddress!
        for l in 0..<layers {
          for t in 0..<count {
            let row = address(layer: l, time: t)
            for h in 0..<heads {
              let values = src.advanced(by: ((l * heads + h) * count + t) * hd)
              let start = axis * d + h * hd
              if packed {
                let span = hd / gpu.blocksPerHead
                for first in stride(from: 0, to: hd, by: span) {
                  var peak = Float(0)
                  for i in first..<(first + span) {
                    guard values[i].isFinite else { throw BenchError("Nonfinite packed KV seed") }
                    peak = max(peak, abs(Float(values[i])))
                  }
                  let scale = Float16(peak / maxCode)
                  let indices = offsets(head: axis * heads + h, time: t)
                  row.advanced(by: indices.scale + (first / span) * 2).assumingMemoryBound(to: Float16.self).pointee = scale
                  let codes = row.advanced(by: indices.code).assumingMemoryBound(to: UInt8.self)
                  var high = 0
                  for i in first..<(first + span) {
                    let v = scale > 0 ? Float(values[i]) / Float(scale) : 0
                    let q = Int(max(-maxCode, min(maxCode, v.rounded(.toNearestOrEven))))
                    codes[i] = UInt8(truncatingIfNeeded: q)
                    if wide {
                      high |= ((q + 1024) >> 8) << (i % 8 * 3)
                      if i % 8 == 7 {
                        for j in 0..<3 { codes[64 + (i / 8) * 3 + j] = UInt8(truncatingIfNeeded: high >> (j * 8)) }
                        high = 0
                      }
                    }
                  }
                }
              } else {
                memcpy(row.advanced(by: start * 2), values, hd * 2)
              }
            }
          }
        }
      }
    }
  }

  #if os(macOS)
    // One frame in logical head order, independent of whether the physical
    // allocation groups the codes for 32 frames before the 32 half scales.
    // Read only shared source buffers and only between completed submissions.
    func copyFrame(time: Int, into dst: UnsafeMutableRawPointer) {
      for layer in 0..<layers {
        let row = address(layer: layer, time: time)
        let target = dst + layer * rowBytes
        if !headTiles {
          memcpy(target, row, rowBytes)
          continue
        }
        let stride = rowBytes / (heads * 2)
        for i in 0..<(heads * 2) {
          let index = offsets(head: i, time: time)
          memcpy(target + i * stride, row + index.code, stride - scaleBytes)
          memcpy(target + (i+1) * stride - scaleBytes, row + index.scale, scaleBytes)
        }
      }
    }

    // Validation only. Inspect the packed representation, including the
    // binary16 scale. Comparing dequantized values alone can hide a bad code.
    func checkHead(layer: Int, time: Int, head: Int, reference: UnsafePointer<Float>,
                   decoded: [Float]) throws {
      let width = d / heads
      let row = address(layer: layer, time: time)
      if !packed {
        let actual = row.assumingMemoryBound(to: Float16.self).advanced(by: head * width)
        for i in 0..<width {
          let expected = Float16(reference[i])
          guard actual[i].bitPattern == expected.bitPattern, decoded[head * width + i] == Float(expected) else {
            throw BenchError("Fused FP16 projection disagrees with the materialized projection")
          }
        }
        return
      }
      let indices = offsets(head: head, time: time)
      let span = width / gpu.blocksPerHead
      for first in stride(from: 0, to: width, by: span) {
        let scale = row.advanced(by: indices.scale + (first / span) * 2).assumingMemoryBound(to: Float16.self).pointee
        let codes = row.advanced(by: indices.code).assumingMemoryBound(to: UInt8.self)
        var peak = Float(0)
        for i in first..<(first + span) { peak = max(peak, abs(reference[i])) }
        let expected = Float16(peak / maxCode)
        guard expected.isFinite, expected.bitPattern == scale.bitPattern else {
          throw BenchError("Fused projection KV scale mismatch")
        }
        for i in first..<(first + span) {
          let q = expected > 0 ? (reference[i] / Float(expected)).rounded(.toNearestOrEven) : 0
          let clamped = max(-maxCode, min(maxCode, q))
          guard q.isFinite, Self.code(codes, i, wide: wide) == Int(clamped),
            decoded[head * width + i] == Float(Float16(clamped) * expected) else {
            throw BenchError("Fused projection KV code mismatch")
          }
        }
      }
    }

    func read(layer: Int, time: Int) -> [Float] {
      let row = address(layer: layer, time: time)
      if !packed {
        return UnsafeBufferPointer(start: row.assumingMemoryBound(to: Float16.self), count: 2 * d).map(Float.init)
      }
      let hd = d / heads
      return (0..<(2 * d)).map { i in
        let indices = offsets(head: i / hd, time: time)
        let address = indices.scale + i % hd / (hd / gpu.blocksPerHead) * 2
        let scale = row.advanced(by: address).assumingMemoryBound(to: Float16.self).pointee
        let codes = row.advanced(by: indices.code).assumingMemoryBound(to: UInt8.self)
        let value = Self.code(codes, i % hd, wide: wide)
        return Float(Float16(value) * scale)
      }
    }
  #endif
}

// A serial compute encoder and synchronous submissions order every reuse.
// The QKV, FFN, new cross projection and lexical logits never coexist. Give
// them one untracked private placement instead of four independent allocations.
final class MetalScratch {
  let storage: MTLBuffer
  private let heap: MTLHeap?
  init(_ device: MTLDevice, bytes: Int) throws {
    let desc = MTLHeapDescriptor()
    desc.storageMode = .private
    desc.hazardTrackingMode = .untracked
    let options: MTLResourceOptions = [.storageModePrivate, .hazardTrackingModeUntracked]
    let geometry = device.heapBufferSizeAndAlign(length: bytes, options: options)
    desc.size = (geometry.size + geometry.align - 1) / geometry.align * geometry.align
    if let pool = device.makeHeap(descriptor: desc), let b = pool.makeBuffer(length: bytes, options: options) {
      heap = pool
      storage = b
    } else {
      guard let b = device.makeBuffer(length: bytes, options: .storageModePrivate)
      else { throw BenchError("Cannot allocate Metal scratch") }
      heap = nil
      storage = b
    }
    storage.label = "QKV / FFN / cross / projection scratch"
  }
}
