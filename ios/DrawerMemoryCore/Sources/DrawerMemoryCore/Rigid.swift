import simd

public typealias Vec3 = SIMD3<Double>
public typealias Mat4 = simd_double4x4

/// Rigid transforms (rotation and translation) as 4x4 homogeneous matrices, column-major as in simd and ARKit.
///
/// A pose `T_XY` maps coordinates in frame Y to frame X. ARKit gives `T_world,anchor` for each image anchor;
/// the demo works in the frame of marker B (on the cabinet body), so it uses `relative(base: T_wB, target: T_wA)`.
public enum Rigid {
    public static func make(rotation r: simd_double3x3 = matrix_identity_double3x3, translation t: Vec3 = .zero) -> Mat4 {
        Mat4(columns: (SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(t, 1)))
    }

    public static func translation(_ m: Mat4) -> Vec3 { xyz(m.columns.3) }

    public static func rotation(_ m: Mat4) -> simd_double3x3 {
        simd_double3x3(columns: (xyz(m.columns.0), xyz(m.columns.1), xyz(m.columns.2)))
    }

    /// Inverse of a rigid transform (transpose of the rotation, no general matrix inverse).
    public static func inverse(_ m: Mat4) -> Mat4 {
        let rt = rotation(m).transpose
        return make(rotation: rt, translation: -(rt * translation(m)))
    }

    /// Pose of `target` in the frame of `base`: inverse(base) * target.
    public static func relative(base: Mat4, target: Mat4) -> Mat4 { inverse(base) * target }

    public static func apply(_ m: Mat4, toPoint p: Vec3) -> Vec3 { xyz(m * SIMD4(p, 1)) }

    public static func apply(_ m: Mat4, toDirection v: Vec3) -> Vec3 { rotation(m) * v }

    /// Angle in degrees of the rotation that takes the orientation of `a` to the orientation of `b`.
    /// atan2 of (2 sin, 2 cos) instead of acos, which loses precision near 0 degrees.
    public static func rotationAngleDegrees(from a: Mat4, to b: Mat4) -> Double {
        let r = rotation(a).transpose * rotation(b)
        let twiceCosine = r.columns.0.x + r.columns.1.y + r.columns.2.z - 1
        let skew = Vec3(r.columns.1.z - r.columns.2.y, r.columns.2.x - r.columns.0.z, r.columns.0.y - r.columns.1.x)
        return atan2(simd_length(skew), twiceCosine) * 180 / .pi
    }

    public static func rotation(axis: Vec3, degrees: Double) -> simd_double3x3 {
        simd_double3x3(simd_quatd(angle: degrees * .pi / 180, axis: simd_normalize(axis)))
    }

    /// The 16 numbers of a matrix, column by column, for the memory JSON.
    public static func array(_ m: Mat4) -> [Double] {
        [m.columns.0, m.columns.1, m.columns.2, m.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }

    /// Inverse of `array(_:)`; nil unless there are exactly 16 finite numbers.
    public static func matrix(_ a: [Double]) -> Mat4? {
        guard a.count == 16, a.allSatisfy(\.isFinite) else { return nil }
        let c = (0..<4).map { SIMD4(a[4 * $0], a[4 * $0 + 1], a[4 * $0 + 2], a[4 * $0 + 3]) }
        return Mat4(columns: (c[0], c[1], c[2], c[3]))
    }

    /// ARKit and RealityKit use Float; the geometry is done in Double.
    public static func double(_ m: simd_float4x4) -> Mat4 {
        Mat4(columns: (SIMD4<Double>(m.columns.0), SIMD4<Double>(m.columns.1),
                       SIMD4<Double>(m.columns.2), SIMD4<Double>(m.columns.3)))
    }

    public static func float(_ m: Mat4) -> simd_float4x4 {
        simd_float4x4(columns: (SIMD4<Float>(m.columns.0), SIMD4<Float>(m.columns.1),
                                SIMD4<Float>(m.columns.2), SIMD4<Float>(m.columns.3)))
    }

    static func xyz(_ v: SIMD4<Double>) -> Vec3 { Vec3(v.x, v.y, v.z) }
}

/// Average of a short burst of poses (about a third of a second of frames) while the phone is held still,
/// to take the jitter out of one recorded state. Value type: `adding` returns a new averager.
public struct PoseAverager: Equatable {
    public let sampleCount: Int
    public let samples: [Mat4]

    public init(sampleCount: Int, samples: [Mat4] = []) {
        self.sampleCount = max(1, sampleCount)
        self.samples = samples
    }

    public var isComplete: Bool { samples.count >= sampleCount }

    public func adding(_ pose: Mat4) -> PoseAverager {
        isComplete ? self : PoseAverager(sampleCount: sampleCount, samples: samples + [pose])
    }

    /// Mean translation and mean orientation (quaternions flipped to one hemisphere, summed, normalised).
    public func average() -> Mat4? {
        guard let first = samples.first else { return nil }
        let reference = simd_quatd(Rigid.rotation(first)).vector
        var quaternionSum = SIMD4<Double>.zero
        var translationSum = Vec3.zero
        for pose in samples {
            let q = simd_quatd(Rigid.rotation(pose)).vector
            quaternionSum += simd_dot(q, reference) < 0 ? -q : q
            translationSum += Rigid.translation(pose)
        }
        let mean = simd_normalize(simd_quatd(vector: quaternionSum))
        return Rigid.make(rotation: simd_double3x3(mean), translation: translationSum / Double(samples.count))
    }

    /// Largest distance of a sample's position from the mean position, in metres. A large spread means the
    /// phone or the drawer moved during the burst.
    public func spread() -> Double {
        guard let mean = average() else { return 0 }
        let centre = Rigid.translation(mean)
        return samples.map { simd_distance(Rigid.translation($0), centre) }.max() ?? 0
    }
}
