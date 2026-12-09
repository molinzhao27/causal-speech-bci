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
