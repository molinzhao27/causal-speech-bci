import Foundation
import Metal

// Each convolution consumes two causal taps plus its current input. The
// stationary U-Net keeps all 16 frames at each level. The older frame_ln
// variant decimates at even indices and repeats the projected coarse row.
final class MetalFrontend {
  private let gpu: MetalContext
  private let c, d: Int
  private let alphaBits: Int
  private let stationary: Bool
  private let singleGelu: Bool
  private let widths: [Int]
  private let spikes, valid: V2dBuffer
  private let raw, present, blocks, bias, pos, order, smooth, signal: MTLBuffer
  private let workspace, activation, intermediate, coarse: MTLBuffer
  private let skips: [MTLBuffer]
  private let halos: [String: MTLBuffer]
  let neural: MTLBuffer

  init(_ m: V2dManifest, gpu g: MetalContext, day: [String: V2dBuffer], positions: V2dBuffer) throws {
    let spec = m.metal!
    let c = m.inChannels
    let d = m.dModel
    let widths = spec.widths
    let stationary = spec.unetCausalMode == "frame_ln_stationary"
    self.stationary = stationary
    self.singleGelu = (spec.neuralEntryMode ?? "double_gelu") == "single_gelu"
    self.widths = widths
    self.c = c
    self.d = d
    self.gpu = g
    alphaBits = Int((spec.centerTau > 0 ? -expm1(-1 / spec.centerTau) : Float(0)).bitPattern)
    spikes = try V2dBuffer(.init(shape: [16, c], dtype: "float16"))
    valid = try V2dBuffer(.init(shape: [16], dtype: "float16"))
    raw = try g.alias(spikes)
    present = try g.alias(valid)
    blocks = try g.alias(day["day_blocks"]!)
    bias = try g.alias(day["day_bias"]!)
    pos = try g.alias(positions)
    order = try g.buffer(c * 4, "Physical array order", shared: true)
    for (i, j) in m.dayAffines.channelOrder!.enumerated() { order.u32[i] = UInt32(j) }
    smooth = try g.buffer(7 * c * 4, "Smoothing and centering history", shared: true)
    signal = try g.buffer(16 * c * 4, "Smoothed")
    let large = max(c, 2 * widths.max()!)
    workspace = try g.buffer(16 * 3 * large * 4, "Causal convolution windows")
    activation = try g.buffer(16 * large * 4, "Convolution output")
    intermediate = try g.buffer(16 * large * 4, "U-Net features")
    coarse = try g.buffer(16 * large * 4, "U-Net coarse features")
    neural = try g.buffer(16 * d * 4, "Neural embeddings")
    skips = try widths.map { try g.buffer(16 * $0 * 4, "U-Net skip") }
    var states = [String: MTLBuffer]()
    func pair(_ key: String, _ level: Int) throws {
      for i in 0..<2 {
        let name = key + "." + String(i)
        let channels = g.weights[name]!.spec.cols / 3
        states[name] = try g.buffer(
          2 * (stationary ? 1 << level : 1) * channels * 4, name + " history", shared: true)
      }
    }
    for i in widths.indices {
      try pair("down." + String(i), i)
      try pair("refine." + String(i), widths.count - 1 - i)
    }
    try pair("mid", widths.count)
    halos = states
  }

  func reset() {
    memset(smooth.contents(), 0, smooth.length)
    for b in halos.values { memset(b.contents(), 0, b.length) }
  }

  func fill(_ recording: V2dRecording, start: Int, count: Int) {
    recording.fill(from: start, count: count, width: 16, bc: false, spikes: spikes, valid: valid)
  }

  func encode(_ e: MTLComputeCommandEncoder, output x: MTLBuffer) {
    e.setComputePipelineState(gpu.programs["smoothCausal"]!)
    e.bind(raw, 0)
    e.bind(present, 1)
    e.bind(gpu.weights["smooth"]!, 2)
    e.bind(smooth, 3)
    e.bind(signal, 4)
    e.args([c, alphaBits], 5)
    e.groups((c + 127) / 128, threads: 128)
    e.setComputePipelineState(gpu.programs["dayAffine"]!)
    e.bind(signal, 0)
    e.bind(blocks, 1)
    e.bind(bias, 2)
    e.bind(order, 3)
    e.bind(present, 4)
    e.bind(workspace, 5)
    e.args([c], 6)
    e.bind(halos["down.0.0"]!, 8)
    e.groups(c, threads: 128)

    func pair(_ key: String, _ level: Int, _ input: MTLBuffer, _ result: MTLBuffer, skip: MTLBuffer? = nil) {
      let n = stationary ? 16 : 16 >> level
      let mode = skip != nil ? (stationary ? 2 : 3) : (level > 0 && !stationary ? 1 : 0)
      for i in 0..<2 {
        let name = key + "." + String(i)
        if name != "down.0.0" {
          let channels = gpu.weights[name]!.spec.cols / 3
          e.setComputePipelineState(gpu.programs["windows"]!)
          e.bind(i == 0 ? input : intermediate, 0)
          e.bind(skip ?? input, 1)
          e.bind(halos[name]!, 2)
          e.bind(workspace, 3)
          e.args([channels, n, stationary ? 1 << level : 1, i == 0 ? mode : 0], 4)
          e.groups((channels + 127) / 128, threads: 128)
        }
        gpu.linear(e, name, workspace, activation, n)
        gpu.norm(e, name + ".ln", activation, i == 0 ? intermediate : result, n, gelu: true)
      }
    }
    for i in widths.indices {
      pair("down." + String(i), i, i == 0 ? signal : skips[i - 1], skips[i])
    }
    pair("mid", widths.count, skips.last!, coarse)
    for i in widths.indices {
      let level = widths.count - 1 - i
      gpu.linear(e, "up." + String(i), coarse, intermediate, stationary ? 16 : 16 >> (level + 1))
      pair("refine." + String(i), level, intermediate, coarse, skip: skips[level])
    }
    gpu.linear(e, "project", coarse, neural, 16)
    e.setComputePipelineState(gpu.programs["positioned"]!)
    e.bind(neural, 0)
    e.bind(pos, 1)
    e.bind(x, 2)
    e.args([16 * d, singleGelu ? 1 : 0], 3)
    e.groups((16 * d + 127) / 128, threads: 128)
  }
}
