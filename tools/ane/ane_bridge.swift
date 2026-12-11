// C-ABI Core ML bridge for the one-op ANE slice. Build:
//   swiftc -O -emit-library -o libane_bridge.dylib ane_bridge.swift -framework CoreML -framework Foundation
// Layout contract (NN 1x1 conv model): input "x" fp16 [K,1,S] (K-major, S contiguous),
// outputs y0..yB-1 fp16 [n_i,1,S]; ane_run packs them back to back into one [sum n_i, S] buffer.
import CoreML
import Darwin
import Foundation

private func nowMs() -> Double {
    var t = timespec()
    clock_gettime(CLOCK_MONOTONIC_RAW, &t)
    return Double(t.tv_sec) * 1e3 + Double(t.tv_nsec) * 1e-6
}

final class Bridge {
    let model: MLModel
    let inArr: MLMultiArray
    let opts = MLPredictionOptions()
    let K: Int, S: Int
    var outNames: [String] = []
    var outRows: [Int] = []
    var wrapInput: Bool
    var inStrides: [NSNumber] = []
    var backings: [String: MLMultiArray]? = nil
    var lastMs = 0.0
    var totalRows = 0
    var held: MLFeatureProvider? = nil
    var heldArrays: [MLMultiArray] = []

    init(model: MLModel, K: Int, S: Int, wrap: Bool, useBackings: Bool) throws {
        self.model = model
        self.K = K
        self.S = S
        self.wrapInput = wrap
        let c = model.modelDescription.inputDescriptionsByName["x"]!.multiArrayConstraint!
        inArr = try MLMultiArray(shape: c.shape, dataType: c.dataType)
        inStrides = c.shape.count == 4
            ? [NSNumber(value: K * S), NSNumber(value: S), NSNumber(value: S), NSNumber(value: 1)]
            : [NSNumber(value: S), NSNumber(value: S), NSNumber(value: 1)]
        for name in model.modelDescription.outputDescriptionsByName.keys.sorted() {
            let oc = model.modelDescription.outputDescriptionsByName[name]!.multiArrayConstraint!
            outNames.append(name)
            outRows.append(oc.shape[oc.shape.count == 4 ? 1 : 0].intValue)
        }
        totalRows = outRows.reduce(0, +)
        if useBackings {
            var b: [String: MLMultiArray] = [:]
            for name in outNames {
                let oc = model.modelDescription.outputDescriptionsByName[name]!.multiArrayConstraint!
                b[name] = try MLMultiArray(shape: oc.shape, dataType: oc.dataType)
            }
            backings = b
            opts.outputBackings = b
        }
    }

    func predict(x: UnsafeRawPointer, options: MLPredictionOptions? = nil) throws -> MLFeatureProvider {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        let arr: MLMultiArray
        if wrapInput {
            arr = try MLMultiArray(dataPointer: UnsafeMutableRawPointer(mutating: x),
                                   shape: inArr.shape, dataType: .float16,
                                   strides: inStrides,
                                   deallocator: nil)
        } else {
            memcpy(inArr.dataPointer, x, K * S * 2)
            arr = inArr
        }
        let prov = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: arr)])
        let t0 = nowMs()
        let out = try model.prediction(from: prov, options: options ?? opts)
        lastMs = nowMs() - t0
        return out
    }

    func run(x: UnsafeRawPointer, y: UnsafeMutableRawPointer) throws {
        let out = try predict(x: x)
        var rowOff = 0
        for (i, name) in outNames.enumerated() {
            let a = out.featureValue(for: name)!.multiArrayValue!
            let n = outRows[i]
            let st = a.strides.map { $0.intValue }
            let rd = st.count == 4 ? 1 : 0
            let dst = y + rowOff * S * 2
            if st[rd] == S && st[st.count - 1] == 1 {
                memcpy(dst, a.dataPointer, n * S * 2)
            } else {
                for r in 0..<n { memcpy(dst + r * S * 2, a.dataPointer + r * st[rd] * 2, S * 2) }
            }
            rowOff += n
        }
    }
}

private func report(_ s: String, _ buf: UnsafeMutablePointer<CChar>?, _ len: Int) {
    guard let buf = buf, len > 0 else { return }
    let b = Array(s.utf8CString.prefix(len - 1)) + [0]
    for (i, c) in b.enumerated() { buf[i] = c }
}

/// units: 0 = cpu+ane, 1 = cpu+gpu, 2 = cpu only, 3 = all. flags: bit0 wrap input zero-copy, bit1 output backings.
/// timings[0]=compile ms (0 if .mlmodelc given), timings[1]=load ms (first MLModel init incl. ANE compile), timings[2]=first predict ms.
@_cdecl("ane_open")
public func ane_open(_ path: UnsafePointer<CChar>, _ k: Int32, _ s: Int32, _ units: Int32, _ flags: Int32,
                     _ timings: UnsafeMutablePointer<Double>, _ err: UnsafeMutablePointer<CChar>?, _ errLen: Int32) -> UnsafeMutableRawPointer? {
    do {
        var url = URL(fileURLWithPath: String(cString: path))
        var t = nowMs()
        if url.pathExtension != "mlmodelc" { url = try MLModel.compileModel(at: url) }
        timings[0] = nowMs() - t
        let cfg = MLModelConfiguration()
        switch units {
        case 0: cfg.computeUnits = .cpuAndNeuralEngine
        case 1: cfg.computeUnits = .cpuAndGPU
        case 2: cfg.computeUnits = .cpuOnly
        default: cfg.computeUnits = .all
        }
        t = nowMs()
        let m = try MLModel(contentsOf: url, configuration: cfg)
        timings[1] = nowMs() - t
        let b = try Bridge(model: m, K: Int(k), S: Int(s), wrap: flags & 1 != 0, useBackings: flags & 2 != 0)
        let x = UnsafeMutableRawPointer.allocate(byteCount: Int(k) * Int(s) * 2, alignment: 16384)
        memset(x, 0, Int(k) * Int(s) * 2)
        let y = UnsafeMutableRawPointer.allocate(byteCount: b.totalRows * Int(s) * 2, alignment: 16384)
        t = nowMs()
        try b.run(x: x, y: y)
        timings[2] = nowMs() - t
        x.deallocate(); y.deallocate()
        return Unmanaged.passRetained(b).toOpaque()
    } catch {
        report("\(error)", err, Int(errLen))
        return nil
    }
}

@_cdecl("ane_total_rows")
public func ane_total_rows(_ h: UnsafeMutableRawPointer) -> Int32 {
    Int32(Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue().totalRows)
}

/// x: fp16 [K,S] (K-major), y: fp16 [total_rows,S]. Returns 0 on success; *ms = Core ML predict wall ms.
@_cdecl("ane_run")
public func ane_run(_ h: UnsafeMutableRawPointer, _ x: UnsafeRawPointer, _ y: UnsafeMutableRawPointer, _ ms: UnsafeMutablePointer<Double>?) -> Int32 {
    let b = Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue()
    do {
        try b.run(x: x, y: y)
        ms?.pointee = b.lastMs
        return 0
    } catch {
        return 1
    }
}

/// Zero-pack variant: runs the prediction and returns the block pointers (fp16, dense [rows_i,S]) of the result, valid
/// until the next call on this handle. ptrs must hold ane_num_blocks entries.
@_cdecl("ane_run_ptrs")
public func ane_run_ptrs(_ h: UnsafeMutableRawPointer, _ x: UnsafeRawPointer, _ ptrs: UnsafeMutablePointer<UnsafeMutableRawPointer?>, _ ms: UnsafeMutablePointer<Double>?) -> Int32 {
    let b = Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue()
    do {
        let out = try b.predict(x: x)
        b.held = out
        b.heldArrays = []
        for (i, name) in b.outNames.enumerated() {
            let a = out.featureValue(for: name)!.multiArrayValue!
            let st = a.strides.map { $0.intValue }
            if st[st.count == 4 ? 1 : 0] != b.S { return 2 }
            b.heldArrays.append(a)
            ptrs[i] = a.dataPointer
        }
        ms?.pointee = b.lastMs
        return 0
    } catch {
        return 1
    }
}

/// Zero-copy output: Core ML writes straight into caller buffers (one per block, fp16 dense [rows_i,S]).
@_cdecl("ane_run_into")
public func ane_run_into(_ h: UnsafeMutableRawPointer, _ x: UnsafeRawPointer, _ dst: UnsafePointer<UnsafeMutableRawPointer?>, _ ms: UnsafeMutablePointer<Double>?) -> Int32 {
    let b = Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue()
    do {
        var bk: [String: MLMultiArray] = [:]
        for (i, name) in b.outNames.enumerated() {
            let c = b.model.modelDescription.outputDescriptionsByName[name]!.multiArrayConstraint!
            let n = b.outRows[i]
            let shape = c.shape
            let st: [NSNumber] = shape.count == 4
                ? [NSNumber(value: n * b.S), NSNumber(value: b.S), NSNumber(value: b.S), NSNumber(value: 1)]
                : [NSNumber(value: b.S), NSNumber(value: b.S), NSNumber(value: 1)]
            bk[name] = try MLMultiArray(dataPointer: dst[i]!, shape: shape, dataType: .float16, strides: st, deallocator: nil)
        }
        let o = MLPredictionOptions()
        o.outputBackings = bk
        _ = try b.predict(x: x, options: o)
        ms?.pointee = b.lastMs
        return 0
    } catch {
        return 1
    }
}

@_cdecl("ane_num_blocks")
public func ane_num_blocks(_ h: UnsafeMutableRawPointer) -> Int32 {
    Int32(Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue().outNames.count)
}

@_cdecl("ane_block_rows")
public func ane_block_rows(_ h: UnsafeMutableRawPointer, _ i: Int32) -> Int32 {
    Int32(Unmanaged<Bridge>.fromOpaque(h).takeUnretainedValue().outRows[Int(i)])
}

@_cdecl("ane_close")
public func ane_close(_ h: UnsafeMutableRawPointer) {
    Unmanaged<Bridge>.fromOpaque(h).release()
}

/// Compute plan of a compiled/uncompiled model: "op_type=device:count ..." for ML Program ops
/// (conv/linear/etc. only; const and io ops excluded) or NN layers. Returns 0 on success.
@_cdecl("ane_plan")
public func ane_plan(_ path: UnsafePointer<CChar>, _ out: UnsafeMutablePointer<CChar>, _ len: Int32) -> Int32 {
    var result = ""
    var ok: Int32 = 1
    let sem = DispatchSemaphore(value: 0)
    let p = String(cString: path)
    Task.detached {
        do {
            var url = URL(fileURLWithPath: p)
            if url.pathExtension != "mlmodelc" { url = try await MLModel.compileModel(at: url) }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
            var counts: [String: Int] = [:]
            func dev(_ u: MLComputePlan.DeviceUsage?) -> String {
                guard let d = u?.preferred else { return "none" }
                switch d {
                case .cpu: return "cpu"
                case .gpu: return "gpu"
                case .neuralEngine: return "ane"
                @unknown default: return "other"
                }
            }
            switch plan.modelStructure {
            case .program(let prog):
                for (_, fn) in prog.functions {
                    for op in fn.block.operations {
                        if op.operatorName == "const" { continue }
                        counts["\(op.operatorName)=\(dev(plan.deviceUsage(for: op)))", default: 0] += 1
                    }
                }
            case .neuralNetwork(let nn):
                for l in nn.layers { counts["\(l.type)=\(dev(plan.deviceUsage(for: l)))", default: 0] += 1 }
            default:
                break
            }
            result = counts.sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" }.joined(separator: " ")
            ok = 0
        } catch {
            result = "ERR \(error)"
        }
        sem.signal()
    }
    sem.wait()
    report(result, out, Int(len))
    return ok
}

/// Compile an .mlpackage into dst (.mlmodelc directory). Returns 0 on success; message in err.
@_cdecl("ane_compile")
public func ane_compile(_ src: UnsafePointer<CChar>, _ dst: UnsafePointer<CChar>, _ err: UnsafeMutablePointer<CChar>?, _ errLen: Int32) -> Int32 {
    do {
        let tmp = try MLModel.compileModel(at: URL(fileURLWithPath: String(cString: src)))
        let d = URL(fileURLWithPath: String(cString: dst))
        try? FileManager.default.removeItem(at: d)
        try FileManager.default.moveItem(at: tmp, to: d)
        return 0
    } catch {
        report("\(error)", err, Int(errLen))
        return 1
    }
}
