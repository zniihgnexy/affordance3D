import simd
import Testing
@testable import DrawerMemoryCore

@Suite("Drawer front, tap rays, snapshot projection")
struct FrontAndCameraTests {
    @Test("two tapped corners give an upright rectangle even when the marker is stuck on sideways")
    func frontFromDiagonalFollowsGravity() throws {
        let up = Fixture.upInA                       // (-1, 0, 0): the marker is turned by 90 degrees
        let front = try #require(DrawerFront.fromDiagonal(Vec3(-0.08, 0, -0.20), Vec3(0.12, 0, 0.20), up: up))
        #expect(Fixture.near(front.width, 0.40, 1e-12))
        #expect(Fixture.near(front.height, 0.20, 1e-12))
        // Top edge is higher than the bottom edge along gravity.
        #expect(simd_dot(front.corners[0], up) > simd_dot(front.corners[3], up))
        // Top-left is on the viewer's left: right = up x normal.
        let right = simd_cross(up, Vec3(0, 1, 0))
        #expect(simd_dot(front.corners[0], right) < simd_dot(front.corners[1], right))
        // Tapping the other diagonal, in either order, gives the same rectangle.
        let again = try #require(DrawerFront.fromDiagonal(Vec3(0.12, 0, -0.20), Vec3(-0.08, 0, 0.20), up: up))
        #expect(zip(front.corners, again.corners).allSatisfy { Fixture.near($0, $1, 1e-12) })
    }

    @Test("without taps the box has the set size, centred on the marker")
    func frontCentered() throws {
        let front = try #require(DrawerFront.centered(width: 0.40, height: 0.12, up: Vec3(0, 0, -1)))
        #expect(Fixture.near(front.width, 0.40, 1e-12))
        #expect(Fixture.near(front.height, 0.12, 1e-12))
        #expect(Fixture.near(front.center, .zero, 1e-12))
        #expect(DrawerFront.centered(width: 0, height: 0.12, up: Vec3(0, 0, -1)) == nil)
    }

    @Test("a tap hits the front, grown by 5 cm; a tap beside it does not")
    func tapHitsFront() throws {
        let front = try #require(DrawerFront.centered(width: 0.40, height: 0.12, up: Vec3(0, 0, -1)))
        let down = Vec3(0, -1, 0)   // looking at the front along -normal
        // A's up is -z here, right is +x (up x normal).
        #expect(front.isHit(rayOrigin: Vec3(0.10, 1.2, 0.02), rayDirection: down, margin: 0.05))
        #expect(front.isHit(rayOrigin: Vec3(0.24, 1.2, 0), rayDirection: down, margin: 0.05))     // in the margin
        #expect(!front.isHit(rayOrigin: Vec3(0.26, 1.2, 0), rayDirection: down, margin: 0.05))    // beside it
        #expect(!front.isHit(rayOrigin: Vec3(0, 1.2, -0.12), rayDirection: down, margin: 0.05))   // above it
        #expect(!front.isHit(rayOrigin: Vec3(0, 1.2, 0), rayDirection: -down, margin: 0.05))      // facing away
    }

    @Test("gravity along the marker's normal (marker lying flat) gives no front")
    func frontNeedsAnUpright() {
        #expect(DrawerFront.fromDiagonal(Vec3(0, 0, 0), Vec3(0.1, 0, 0.1), up: Vec3(0, 1, 0)) == nil)
    }

    @Test("the inside quad is the top edge and the same edge pushed back along the axis")
    func interiorQuad() throws {
        let front = try #require(DrawerFront.centered(width: 0.20, height: 0.20, up: Vec3(0, 0, -1)))
        let quad = front.interiorQuad(axisInA: Vec3(0, 2, 0), depth: 0.30)
        #expect(quad.count == 4)
        #expect(Fixture.near(quad[2], front.topRight) && Fixture.near(quad[3], front.topLeft))
        #expect(Fixture.near(quad[0], front.topLeft - Vec3(0, 0.30, 0), 1e-12))
        #expect(Fixture.near(quad[1], front.topRight - Vec3(0, 0.30, 0), 1e-12))
    }

    @Test("a tap ray meets the marker plane; parallel or backwards rays do not")
    func rayPlane() {
        let hit = RayPlane.intersect(origin: Vec3(0.1, 2, 0.3), direction: Vec3(0, -1, 0),
                                     planePoint: .zero, planeNormal: Vec3(0, 1, 0))
        #expect(hit.map { Fixture.near($0, Vec3(0.1, 0, 0.3)) } == true)
        #expect(RayPlane.intersect(origin: Vec3(0, 1, 0), direction: Vec3(1, 0, 0),
                                   planePoint: .zero, planeNormal: Vec3(0, 1, 0)) == nil)
        #expect(RayPlane.intersect(origin: Vec3(0, 1, 0), direction: Vec3(0, 1, 0),
                                   planePoint: .zero, planeNormal: Vec3(0, 1, 0)) == nil)
    }

    static let k = PinholeIntrinsics(fx: 1000, fy: 1000, cx: 960, cy: 720, width: 1920, height: 1440)

    @Test("projection follows ARKit's camera axes: -z forward, +y up, pixel v down")
    func projection() throws {
        let camera = Fixture.pose(axis: Vec3(0, 1, 0), degrees: 30, at: Vec3(1, 2, 3))
        let ahead = Rigid.apply(camera, toPoint: Vec3(0, 0, -2))
        let centre = try #require(CameraModel.project(ahead, cameraPose: camera, intrinsics: Self.k))
        #expect(Fixture.near(centre, SIMD2(960, 720)))
        let rightUp = Rigid.apply(camera, toPoint: Vec3(0.2, 0.1, -2))
        let pixel = try #require(CameraModel.project(rightUp, cameraPose: camera, intrinsics: Self.k))
        #expect(Fixture.near(pixel, SIMD2(960 + 100, 720 - 50), 1e-9))
        #expect(CameraModel.project(Rigid.apply(camera, toPoint: Vec3(0, 0, 1)), cameraPose: camera,
                                    intrinsics: Self.k) == nil)
    }

    @Test("a quad partly outside the picture is rejected")
    func projectQuad() {
        let camera = matrix_identity_double4x4
        let inside = [Vec3(-0.1, 0.1, -1), Vec3(0.1, 0.1, -1), Vec3(0.1, -0.1, -1), Vec3(-0.1, -0.1, -1)]
        #expect(CameraModel.projectQuad(inside, cameraPose: camera, intrinsics: Self.k)?.count == 4)
        let tooWide = inside.map { $0 * Vec3(20, 1, 1) }
        #expect(CameraModel.projectQuad(tooWide, cameraPose: camera, intrinsics: Self.k) == nil)
    }

    @Test("Core Image coordinates flip v")
    func coreImagePoint() {
        #expect(CameraModel.coreImagePoint(SIMD2(10, 40), imageHeight: 1440) == SIMD2(10, 1400))
    }
}

extension Fixture {
    static func near(_ a: SIMD2<Double>, _ b: SIMD2<Double>, _ tolerance: Double = 1e-9) -> Bool {
        simd_distance(a, b) <= tolerance
    }
}
