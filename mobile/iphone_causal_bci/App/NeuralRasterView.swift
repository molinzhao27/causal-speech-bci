import SwiftUI

/// Each source column spans three 20 ms bins. Each row averages four adjacent TX electrodes.
actor TrialRasters {
    private var cache = [Int: [CGImage]]()

    func bands(for trial: Trial) throws -> [CGImage] {
        if let bands = cache[trial.trialId] { return bands }
        guard let url = Bundle.main.url(forResource: trial.spikesFile, withExtension: nil) else {
            throw BenchError("Missing trial recording")
        }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard trial.bins > 0, data.count == trial.bins * 512 * 2 else {
            throw BenchError("Invalid trial recording")
        }
        let width = (trial.bins + 2) / 3
        let rows = 64  // 16 raster rows in each of the four physical 64-electrode arrays.
        var pixels = [UInt8](repeating: 255, count: width * rows * 4)
        data.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: UInt16.self)
            for x in 0..<width {
                let bins = (3 * x)..<min(3 * x + 3, trial.bins)
                for row in 0..<rows {
                    var total: Float = 0
                    for bin in bins {
                        let first = bin * 512 + row * 4
                        for index in first..<(first + 4) {
                            total += Float(Float16(bitPattern: UInt16(littleEndian: samples[index])))
                        }
                    }
                    let mean = total / Float(4 * bins.count)
                    let rgb = Self.color(mean)
                    let offset = (row * width + x) * 4
                    pixels[offset] = rgb.0
                    pixels[offset + 1] = rgb.1
                    pixels[offset + 2] = rgb.2
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
            let image = CGImage(
                width: width, height: rows, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw BenchError("Could not draw the neural recording") }
        let bands = (0..<4).compactMap { index in
            image.cropping(to: CGRect(x: 0, y: index * 16, width: width, height: 16))
        }
        guard bands.count == 4 else { throw BenchError("Incomplete neural raster") }
        cache[trial.trialId] = bands
        return bands
    }

    private static func color(_ z: Float) -> (UInt8, UInt8, UInt8) {
        // Restrained diverging ramp on true obsidian; lower knee preserves contrast
        // after averaging adjacent bins and electrodes.
        typealias RGB = SIMD3<Float>
        let zero = RGB(9, 10, 13)
        let middle = z < 0 ? RGB(36, 56, 86) : RGB(114, 152, 206)
        let end = z < 0 ? RGB(66, 98, 142) : RGB(226, 238, 252)
        let level = min(abs(z), 2.5)
        let rgb = level <= 0.85
            ? zero + (middle - zero) * (level / 0.85)
            : middle + (end - middle) * ((level - 0.85) / 1.65)
        return (UInt8(rgb.x), UInt8(rgb.y), UInt8(rgb.z))
    }
}

struct NeuralRasterView: View {
    let bands: [CGImage]
    let progress: Double
    let showCursor: Bool

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            let edge = width * progress
            ZStack(alignment: .leading) {
                Color(red: 0.035, green: 0.039, blue: 0.051)
                VStack(spacing: 2) {
                    ForEach(bands.indices, id: \.self) { i in
                        Image(decorative: bands[i], scale: 1, orientation: .up)
                            .interpolation(.none)
                            .resizable()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
                .mask(alignment: .leading) { Rectangle().frame(width: edge) }
                if showCursor {
                    Rectangle().fill(Color.white.opacity(0.9)).frame(width: 1.5)
                        .offset(x: min(max(0, edge - 0.75), max(0, width - 1.5)))
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5)
            }
        }
        .accessibilityLabel("Neural activity from four Utah arrays")
    }
}

/// Three seconds of observed TX activity at native 20 ms resolution. No clip
/// classification enters the color mapping, including for the partner's trials.
struct LiveRaster {
    static let visible = 150
    private static let width = visible + 16
    private var observed = Data()
    private var lastCount = 0
    private var interval = 0.0
    private var updated = Date.distantPast
    private(set) var bands = [CGImage]()

    mutating func append(_ arrived: Data, interval seconds: Double) {
        let stride = DemoClipLibrary.frameBytes
        lastCount = arrived.count / stride
        interval = seconds
        observed.append(arrived)
        if observed.count > Self.width * stride {
            observed.removeFirst(observed.count - Self.width * stride)
        }
        let width = Self.width
        let count = observed.count / stride
        var pixels = [UInt8](repeating: 0, count: 256 * width * 4)
        observed.withUnsafeBytes { bytes in
            let samples = bytes.bindMemory(to: Float16.self)
            for t in 0..<count {
                for ch in 0..<256 {
                    let z = Float(samples[t * 512 + ch])
                    let level = min(1, max(0, (z + 0.45) / 2.8))
                    let eased = level * level
                    let index = (ch * width + width - count + t) * 4
                    // Quiet clinical slate-to-ice-white ramp on obsidian.
                    pixels[index] = 9 + UInt8(204 * eased)
                    pixels[index + 1] = 11 + UInt8(120 * level + 104 * eased)
                    pixels[index + 2] = 15 + UInt8(168 * level + 68 * eased)
                }
            }
        }
        if let provider = CGDataProvider(data: Data(pixels) as CFData),
            let image = CGImage(width: width, height: 256, bitsPerComponent: 8,
                bitsPerPixel: 32, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) {
            bands = (0..<4).compactMap { array in
                image.cropping(to: CGRect(x: 0, y: array * 64, width: width, height: 64))
            }
        }
        updated = .now
    }

    // Smooth the most recent *observed* quantum. Never extrapolate into unobserved data.
    func withheld(at date: Date) -> Double {
        guard interval > 0 else { return 0 }
        return Double(lastCount) * (1 - min(1, max(0, date.timeIntervalSince(updated) / interval)))
    }
}

struct LiveNeuralRaster: View {
    let raster: LiveRaster
    let withheld: Double
    private let names = ["i6v", "M1", "55b", "s6v"]

    var body: some View {
        HStack(spacing: 7) {
            VStack(spacing: 2) {
                ForEach(names, id: \.self) { name in
                    Text(name).frame(maxHeight: .infinity)
                }
            }
            .font(.system(size: 10, weight: .regular, design: .monospaced))
            .foregroundStyle(Color.white.opacity(0.36))
            .frame(width: 22, alignment: .trailing)

            GeometryReader { geo in
                let scale = geo.size.width / CGFloat(LiveRaster.visible)
                ZStack(alignment: .trailing) {
                    VStack(spacing: 2) {
                        ForEach(0..<4, id: \.self) { i in
                            ZStack(alignment: .trailing) {
                                Color(red: 0.038, green: 0.043, blue: 0.055)
                                if raster.bands.indices.contains(i) {
                                    let band = raster.bands[i]
                                    Image(decorative: band, scale: 1)
                                        .resizable().interpolation(.none)
                                        .frame(width: CGFloat(band.width) * scale)
                                        .offset(x: CGFloat(withheld) * scale)
                                }
                            }
                            .frame(width: geo.size.width, alignment: .trailing)
                            .clipped()
                        }
                    }
                    ForEach(1...5, id: \.self) { j in
                        Rectangle().fill(Color.white.opacity(0.06)).frame(width: 0.5)
                            .offset(x: -geo.size.width * CGFloat(j) / 6)
                    }
                    Rectangle().fill(Color.white.opacity(0.88)).frame(width: 1)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.08), lineWidth: 0.5)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Last three seconds of recorded TX activity, 64 electrodes in each of four physical arrays")
    }
}
