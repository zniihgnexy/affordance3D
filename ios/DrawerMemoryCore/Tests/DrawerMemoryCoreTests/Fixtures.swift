import Foundation
import simd
@testable import DrawerMemoryCore

/// Synthetic scene: B on the cabinet body (its +y is up), the drawer slides roughly along B's +x with A on its
/// front. A is stuck on turned by 90 degrees (its -x is up), so that gravity, not the marker, decides "upright".
enum Fixture {
    static let yUp = Vec3(0, 1, 0)

    static func pose(axis: Vec3 = Vec3(0, 1, 0), degrees: Double = 0, at t: Vec3) -> Mat4 {
        Rigid.make(rotation: Rigid.rotation(axis: axis, degrees: degrees), translation: t)
    }

    /// A's pose in B when closed: the marker stands vertical, its normal (+y of A) facing the viewer (B's +x),
    /// slightly yawed so that no axis is trivially aligned.
    static let closedA: Mat4 = {
        let standUp = Rigid.rotation(axis: Vec3(0, 0, 1), degrees: -90)   // A's +y becomes B's +x
        let yaw = Rigid.rotation(axis: Vec3(0, 1, 0), degrees: 7)
        return Rigid.make(rotation: yaw * standUp, translation: Vec3(0.40, 0.10, -0.20))
    }()

    /// The true slide direction in B (towards the viewer).
    static let slideDirection: Vec3 = simd_normalize(Rigid.apply(closedA, toDirection: Vec3(0, 1, 0)))

    static func opened(_ metres: Double, extraDegrees: Double = 0, lateral: Vec3 = .zero) -> Mat4 {
        let moved = Rigid.translation(closedA) + metres * slideDirection + lateral
        let turn = Rigid.rotation(axis: Vec3(0, 1, 0), degrees: extraDegrees)
        return Rigid.make(rotation: turn * Rigid.rotation(closedA), translation: moved)
    }

    /// Gravity's up in A's frame (B's +y is up in this scene).
    static var upInA: Vec3 { Rigid.rotation(closedA).transpose * yUp }

    static func memory(remembered: Double = 0, snapshot: Bool = true) -> DrawerMemoryRecord {
        let axis = try! SlideFit.fit(closed: closedA, open: opened(0.30)).get()
        let front = DrawerFront.fromDiagonal(Vec3(-0.08, 0, -0.20), Vec3(0.12, 0, 0.20), up: upInA)!
        let quad = front.interiorQuadInA(depth: 0.25)
        let shot = SnapshotRecord(
            imageFile: "snapshot.jpg", interiorFile: "interior.png",
            intrinsics: PinholeIntrinsics(fx: 1400, fy: 1400, cx: 960, cy: 720, width: 1920, height: 1440),
            cameraPoseInB: pose(at: Vec3(1.2, 0.6, 0)), poseAInB: opened(0.25), opening: 0.25,
            interiorQuadInA: quad, takenAt: Date(timeIntervalSince1970: 1_796_000_000))
        return DrawerMemoryRecord(axis: axis, closedPoseAInB: closedA, openPoseAInB: opened(0.30), front: front,
                                  upInB: yUp, remembered: RememberedState(opening: remembered, savedAt: Date(timeIntervalSince1970: 1_796_000_100)),
                                  snapshot: snapshot ? shot : nil, events: firstVisitEvents(remembered: remembered))
    }

    /// 09:01 closed, 09:01 opened 31 cm (axis set), 09:02 the state when saved; UTC times.
    static func firstVisitEvents(remembered: Double = 0) -> [DrawerEvent] {
        [DrawerEvent(at: clock(9, 1, 10), opening: 0.002, source: .recorded, note: "recorded"),
         DrawerEvent(at: clock(9, 1, 40), opening: 0.31, source: .recorded, note: "axis set"),
         DrawerEvent(at: clock(9, 2, 30), opening: remembered, source: .recorded, note: "recorded")]
    }

    static let utc = TimeZone(identifier: "UTC")!

    static func clock(_ hour: Int, _ minute: Int, _ second: Int = 0) -> Date {
        Date(timeIntervalSince1970: TimeInterval(hour * 3600 + minute * 60 + second))
    }

    static func near(_ a: Vec3, _ b: Vec3, _ tolerance: Double = 1e-9) -> Bool { simd_distance(a, b) <= tolerance }
    static func near(_ a: Double, _ b: Double, _ tolerance: Double = 1e-9) -> Bool { abs(a - b) <= tolerance }
}

extension DrawerFront {
    /// The interior quad for a drawer that slides along A's own +y (true in the fixture).
    func interiorQuadInA(depth: Double) -> [Vec3] { interiorQuad(axisInA: Vec3(0, 1, 0), depth: depth) }
}
