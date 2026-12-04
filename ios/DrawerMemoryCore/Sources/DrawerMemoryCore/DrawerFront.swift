import simd

/// The drawer front as a rectangle in the frame of marker A, upright with respect to gravity.
///
/// Marker A lies in its anchor's x-z plane with the anchor's +y as the normal towards the viewer (ARKit's image
/// anchor convention), so the front is the plane y = 0 of A. The rectangle's edges follow gravity rather than the
/// marker's edges, so a marker stuck on at an angle still gives an upright box.
public struct DrawerFront: Codable, Equatable {
    /// Corners in A's frame, in the order top-left, top-right, bottom-right, bottom-left as seen facing the drawer.
    public let corners: [Vec3]

    public init(corners: [Vec3]) { self.corners = corners }

    public var isValid: Bool { corners.count == 4 && corners.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite } }

    public var center: Vec3 { corners.reduce(.zero, +) / Double(max(1, corners.count)) }
    public var topLeft: Vec3 { corners[0] }
    public var topRight: Vec3 { corners[1] }
    public var topCenter: Vec3 { (corners[0] + corners[1]) / 2 }
    public var width: Double { simd_distance(corners[0], corners[1]) }
    public var height: Double { simd_distance(corners[1], corners[2]) }

    /// In-plane unit vectors of the front: `up` is gravity's up projected onto the plane, `right` is to the
    /// viewer's right when facing the drawer. `normal` points from the drawer towards the viewer.
    public static func planeAxes(up: Vec3, normal: Vec3) -> (right: Vec3, up: Vec3)? {
        let n = simd_normalize(normal)
        let inPlaneUp = up - simd_dot(up, n) * n
        guard simd_length(inPlaneUp) > 1e-6 else { return nil }
        let v = simd_normalize(inPlaneUp)
        return (simd_cross(v, n), v)
    }

    /// Rectangle spanned by two opposite corners that the user tapped (any order, either diagonal).
    /// `up` is gravity's up in A's frame; `normal` is A's normal in A's frame, (0, 1, 0).
    public static func fromDiagonal(_ p: Vec3, _ q: Vec3, up: Vec3, normal: Vec3 = Vec3(0, 1, 0)) -> DrawerFront? {
        guard let axes = planeAxes(up: up, normal: normal) else { return nil }
        let n = simd_normalize(normal)
        let xs = [simd_dot(p, axes.right), simd_dot(q, axes.right)]
        let ys = [simd_dot(p, axes.up), simd_dot(q, axes.up)]
        let depth = (simd_dot(p, n) + simd_dot(q, n)) / 2
        return rectangle(axes: axes, normal: n, depth: depth,
                         left: xs.min()!, right: xs.max()!, bottom: ys.min()!, top: ys.max()!)
    }

    /// Default front when the corners were not tapped: a rectangle of the given size centred on marker A
    /// (the size comes from the app's settings, measured with a tape).
    public static func centered(width: Double, height: Double, up: Vec3, normal: Vec3 = Vec3(0, 1, 0)) -> DrawerFront? {
        guard width > 0, height > 0, let axes = planeAxes(up: up, normal: normal) else { return nil }
        return rectangle(axes: axes, normal: simd_normalize(normal), depth: 0,
                         left: -width / 2, right: width / 2, bottom: -height / 2, top: height / 2)
    }

    private static func rectangle(axes: (right: Vec3, up: Vec3), normal: Vec3, depth: Double,
                                  left: Double, right: Double, bottom: Double, top: Double) -> DrawerFront {
        let point = { (x: Double, y: Double) in x * axes.right + y * axes.up + depth * normal }
        return DrawerFront(corners: [point(left, top), point(right, top), point(right, bottom), point(left, bottom)])
    }

    /// Whether a point of the front's plane (A's frame) lies on the front, grown by `margin` metres on every
    /// side so that a tap from 1 to 1.5 m hits it easily.
    public func contains(_ point: Vec3, margin: Double) -> Bool {
        let bottomLeft = corners[3]
        let across = corners[2] - bottomLeft
        let upwards = corners[0] - bottomLeft
        let x = simd_dot(point - bottomLeft, simd_normalize(across))
        let y = simd_dot(point - bottomLeft, simd_normalize(upwards))
        return x >= -margin && x <= width + margin && y >= -margin && y <= height + margin
    }

    /// Whether a tap's ray, given in A's frame, hits the front (grown by `margin`).
    public func isHit(rayOrigin: Vec3, rayDirection: Vec3, margin: Double) -> Bool {
        guard let point = RayPlane.intersect(origin: rayOrigin, direction: rayDirection, planePoint: center,
                                             planeNormal: Vec3(0, 1, 0)) else { return false }
        return contains(point, margin: margin)
    }

    /// The drawer's opening seen from above when it is pulled out by `depth` metres: the front's top edge and the
    /// same edge moved back along the slide axis. Order: back-left, back-right, front-right, front-left, which are
    /// the top-left, top-right, bottom-right, bottom-left of the rectified "inside" picture.
    /// `axisInA` is the slide direction (closed to open) in A's frame.
    public func interiorQuad(axisInA: Vec3, depth: Double) -> [Vec3] {
        let back = -simd_normalize(axisInA) * depth
        return [topLeft + back, topRight + back, topRight, topLeft]
    }
}

/// Where a ray (for example the tap on the screen) meets a plane; nil if parallel or behind the ray's origin.
public enum RayPlane {
    public static func intersect(origin: Vec3, direction: Vec3, planePoint: Vec3, planeNormal: Vec3) -> Vec3? {
        let denominator = simd_dot(direction, planeNormal)
        guard abs(denominator) > 1e-9 else { return nil }
        let t = simd_dot(planePoint - origin, planeNormal) / denominator
        guard t > 0 else { return nil }
        return origin + t * direction
    }
}
