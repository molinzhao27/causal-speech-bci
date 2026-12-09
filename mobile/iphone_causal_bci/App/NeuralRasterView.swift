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
        // The lower knee preserves contrast after averaging adjacent bins and electrodes.
        typealias RGB = SIMD3<Float>
        let zero = RGB(6, 7, 10)
        let middle = z < 0 ? RGB(46, 77, 123) : RGB(184, 109, 72)
        let end = z < 0 ? RGB(78, 116, 166) : RGB(243, 188, 156)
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
                Color.black
                VStack(spacing: 4) {
                    ForEach(bands.indices, id: \.self) { i in
                        Image(decorative: bands[i], scale: 1, orientation: .up)
                            .interpolation(.none)
                            .resizable()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
                .mask(alignment: .leading) { Rectangle().frame(width: edge) }
                if showCursor {
                    Rectangle().fill(.white).frame(width: 2)
                        .offset(x: min(max(0, edge - 1), max(0, width - 2)))
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .accessibilityLabel("Neural activity from four Utah arrays")
    }
}
