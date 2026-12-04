import simd
import Testing
@testable import DrawerMemoryCore

@Suite("Rigid transforms")
struct RigidTests {
    @Test("inverse undoes a pose")
    func inverseUndoesPose() {
        let m = Fixture.pose(axis: Vec3(1, 2, 3), degrees: 40, at: Vec3(0.3, -1, 2))
        let product = Rigid.inverse(m) * m
        #expect(Rigid.rotationAngleDegrees(from: matrix_identity_double4x4, to: product) < 1e-6)
        #expect(Fixture.near(Rigid.translation(product), .zero, 1e-12))
    }

    @Test("relative pose of A in B does not depend on where the world origin is")
    func relativePoseIsWorldIndependent() {
        let worldShift = Fixture.pose(axis: Vec3(0, 1, 0), degrees: 123, at: Vec3(5, 0, -3))
        let tB = Fixture.pose(axis: Vec3(0, 1, 0), degrees: 20, at: Vec3(1, 0, 0))
        let tA = Fixture.pose(axis: Vec3(1, 0, 0), degrees: -90, at: Vec3(1.2, 0.5, 0.1))
        let before = Rigid.relative(base: tB, target: tA)
        let after = Rigid.relative(base: worldShift * tB, target: worldShift * tA)
        #expect(Rigid.rotationAngleDegrees(from: before, to: after) < 1e-6)
        #expect(Fixture.near(Rigid.translation(before), Rigid.translation(after), 1e-12))
    }

    @Test("rotation angle between two poses", arguments: [0.0, 2.9, 3.1, 45, 179])
    func rotationAngle(degrees: Double) {
        let a = Fixture.pose(axis: Vec3(0, 0, 1), degrees: 10, at: .zero)
        let b = Rigid.make(rotation: Rigid.rotation(axis: Vec3(1, 1, 0), degrees: degrees) * Rigid.rotation(a))
        #expect(Fixture.near(Rigid.rotationAngleDegrees(from: a, to: b), degrees, 1e-5))
    }

    @Test("matrix to 16 numbers and back")
    func arrayRoundTrip() {
        let m = Fixture.pose(axis: Vec3(0, 1, 1), degrees: 33, at: Vec3(1, 2, 3))
        #expect(Rigid.matrix(Rigid.array(m)) == m)
        #expect(Rigid.matrix([1, 2, 3]) == nil)
        #expect(Rigid.matrix(Array(repeating: .nan, count: 16)) == nil)
    }

    @Test("Float and Double conversions keep the pose")
    func floatRoundTrip() {
        let m = Fixture.pose(axis: Vec3(0, 1, 0), degrees: 12, at: Vec3(0.5, 1, -2))
        let back = Rigid.double(Rigid.float(m))
        #expect(Fixture.near(Rigid.translation(back), Rigid.translation(m), 1e-6))
    }

    @Test("averaging a burst of poses removes zero-mean jitter and handles quaternion sign")
    func averagerMeansPoses() {
        let base = Fixture.closedA
        let jitters: [(Vec3, Double)] = [(Vec3(0.002, 0, 0), 0.5), (Vec3(-0.002, 0, 0), -0.5),
                                         (Vec3(0, 0.001, 0), 0.3), (Vec3(0, -0.001, 0), -0.3)]
        var averager = PoseAverager(sampleCount: 4)
        for (shift, degrees) in jitters {
            let turned = Rigid.rotation(axis: Vec3(0, 0, 1), degrees: degrees) * Rigid.rotation(base)
            averager = averager.adding(Rigid.make(rotation: turned, translation: Rigid.translation(base) + shift))
        }
        #expect(averager.isComplete)
        let mean = averager.average()!
        #expect(Fixture.near(Rigid.translation(mean), Rigid.translation(base), 1e-12))
        #expect(Rigid.rotationAngleDegrees(from: base, to: mean) < 1e-6)
        #expect(Fixture.near(averager.spread(), 0.002, 1e-12))
        // A complete averager ignores further samples.
        #expect(averager.adding(matrix_identity_double4x4) == averager)
    }

    @Test("an empty averager has no average")
    func emptyAverager() {
        #expect(PoseAverager(sampleCount: 3).average() == nil)
        #expect(PoseAverager(sampleCount: 3).spread() == 0)
    }
}
