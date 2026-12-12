import CoreML
import Darwin
import Foundation

#if os(iOS)
    import UIKit
#endif

enum Pacing: String, Codable {
    case live = "real_time_paced"
    case sweep = "unpaced_compute"
}

// Public Mach task accounting. XNU assigns the task's CPU ru_energy_nj to
// task_energy. There is no device, GPU or Neural Engine energy estimate here.
// Keep a missing counter missing, including when the OS returns a zero stub.
struct V2dTaskWork {
    struct Totals: Encodable {
        let trials, arrivals: Int
        let elapsedMs: Double
        let cpuEnergyMj, cpuAverageMw, cpuMjPerArrival: Double?
    }

    private var trials = 0, arrivals = 0
    private var duration = 0.0
    private var energyMj: Double? = 0

    static func cpuEnergyNj() -> UInt64? {
        #if arch(arm64)
            var data = task_power_info_v2_data_t()
            let words = MemoryLayout.size(ofValue: data) / MemoryLayout<integer_t>.stride
            var count = mach_msg_type_number_t(words)
            let status = withUnsafeMutablePointer(to: &data) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: words) {
                    task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &count)
                }
            }
            guard status == KERN_SUCCESS, Int(count) == words, data.task_energy > 0 else { return nil }
            return data.task_energy
        #else
            return nil
        #endif
    }

    mutating func record(start: UInt64?, end: UInt64?, elapsedMs: Double, arrivals n: Int) {
        trials += 1
        arrivals += n
        duration += elapsedMs
        guard let start, let end, end > start, let previous = energyMj else {
            energyMj = nil
            return
        }
        energyMj = previous + Double(end - start) / 1_000_000
    }

    var totals: Totals {
        Totals(trials: trials, arrivals: arrivals, elapsedMs: duration,
               cpuEnergyMj: trials > 0 ? energyMj : nil,
               cpuAverageMw: duration > 0 ? energyMj.map { 1000 * $0 / duration } : nil,
               cpuMjPerArrival: arrivals > 0 ? energyMj.map { $0 / Double(arrivals) } : nil)
    }
}

struct Conditions {
    let thermal = ProcessInfo.processInfo.thermalState
    let lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    let batteryLevel: Float?, batteryState: String?

    @MainActor init() {
        #if os(iOS)
            let device = UIDevice.current
            device.isBatteryMonitoringEnabled = true
            batteryLevel = device.batteryLevel >= 0 ? device.batteryLevel : nil
            switch device.batteryState {
            case .charging: batteryState = "charging"
            case .full: batteryState = "full"
            case .unplugged: batteryState = "unplugged"
            default: batteryState = nil
            }
        #else
            batteryLevel = nil
            batteryState = nil
        #endif
    }
}

func thermalName(_ state: ProcessInfo.ThermalState) -> String {
    switch state {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "unknown"
    }
}

@MainActor final class RunMonitor {
    private var observers = [NSObjectProtocol]()
    private(set) var maxThermal = ProcessInfo.processInfo.thermalState
    private(set) var inactive = false

    init() {
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(
                forName: ProcessInfo.thermalStateDidChangeNotification,
                object: nil, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.sampleThermal() }
            })
        #if os(iOS)
            observers.append(
                center.addObserver(
                    forName: UIApplication.willResignActiveNotification,
                    object: nil, queue: .main
                ) { [weak self] _ in
                    MainActor.assumeIsolated { self?.inactive = true }
                })
        #endif
    }

    func sampleThermal() {
        let current = ProcessInfo.processInfo.thermalState
        if current.rawValue > maxThermal.rawValue { maxThermal = current }
    }

    func beginTrial() {
        #if os(iOS)
            inactive = UIApplication.shared.applicationState != .active
        #endif
    }

    deinit { for token in observers { NotificationCenter.default.removeObserver(token) } }
}

func debuggerAttached() -> Bool {
    var mib = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
    var info = kinfo_proc()
    var size = MemoryLayout.size(ofValue: info)
    return sysctl(&mib, 4, &info, &size, nil, 0) == 0 && info.kp_proc.p_flag & P_TRACED != 0
}

struct PlanEstimate: Encodable {
    let source = "Core ML static plan, preferred device per operation"
    let preferredOperationCounts: [String: Int]
    let preferredCostPct: [String: Double]?

    let aneOpPct, aneCostPct: Double?
    let opsWithoutCost: Int

    static func read(_ url: URL, configuration: MLModelConfiguration) async throws -> Self? {
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
        guard case .program(let program) = plan.modelStructure else { return nil }
        var counts = ["cpu": 0, "gpu": 0, "neural_engine": 0, "unassigned": 0]
        var costs = counts.mapValues { _ in 0.0 }
        var missing = 0
        func visit(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                if op.operatorName == "const" { continue }
                let device: String
                switch plan.deviceUsage(for: op)?.preferred {
                case .cpu: device = "cpu"
                case .gpu: device = "gpu"
                case .neuralEngine: device = "neural_engine"
                default: device = "unassigned"
                }
                counts[device, default: 0] += 1
                if let weight = plan.estimatedCost(of: op)?.weight {
                    costs[device, default: 0] += weight
                } else { missing += 1 }
                for child in op.blocks { visit(child) }
            }
        }
        let name = configuration.functionName ?? "main"
        guard let function = program.functions[name] else { throw BenchError("Compute plan lacks function " + name) }
        visit(function.block)
        let total = counts.values.reduce(0, +)
        let knownCost = costs.values.reduce(0, +)
        let shares = knownCost > 0 ? costs.mapValues { 100 * $0 / knownCost } : nil
        return Self(preferredOperationCounts: counts, preferredCostPct: shares,
                    aneOpPct: total > counts["unassigned", default: 0]
                        ? 100 * Double(counts["neural_engine", default: 0]) / Double(total) : nil,
                    aneCostPct: shares?["neural_engine"], opsWithoutCost: missing)
    }
}
