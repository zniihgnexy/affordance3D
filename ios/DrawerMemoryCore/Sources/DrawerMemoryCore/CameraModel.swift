import simd

/// Pinhole intrinsics of ARKit's captured image (`ARCamera.intrinsics` for `ARCamera.imageResolution`).
/// The captured image is in the sensor's landscape orientation, whatever the orientation of the app.
public struct PinholeIntrinsics: Codable, Equatable {
    public let fx: Double
    public let fy: Double
    public let cx: Double
    public let cy: Double
    public let width: Int
    public let height: Int

    public init(fx: Double, fy: Double, cx: Double, cy: Double, width: Int, height: Int) {
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
    }

    public var isValid: Bool { fx > 0 && fy > 0 && width > 0 && height > 0 && [fx, fy, cx, cy].allSatisfy(\.isFinite) }
}

public enum CameraModel {
    /// Pixel (u right, v down, origin at the top-left of the captured image) of a point given in the same frame
    /// as the camera pose. ARKit's camera space: +x right and +y up in the sensor image, the camera looks along -z.
    /// Nil if the point is behind the camera.
    public static func project(_ point: Vec3, cameraPose: Mat4, intrinsics k: PinholeIntrinsics) -> SIMD2<Double>? {
        let q = Rigid.apply(Rigid.inverse(cameraPose), toPoint: point)
        let depth = -q.z
        guard depth > 1e-6 else { return nil }
        return SIMD2(k.fx * q.x / depth + k.cx, k.fy * -q.y / depth + k.cy)
    }

    /// The four corners of a quad in pixels, or nil if a corner is behind the camera or more than `margin`
    /// pixels outside the image (the snapshot then does not show the whole quad).
    public static func projectQuad(_ quad: [Vec3], cameraPose: Mat4, intrinsics k: PinholeIntrinsics,
                                   margin: Double = 0) -> [SIMD2<Double>]? {
        let pixels = quad.compactMap { project($0, cameraPose: cameraPose, intrinsics: k) }
        guard pixels.count == quad.count else { return nil }
        let inside = pixels.allSatisfy {
            $0.x >= -margin && $0.y >= -margin && $0.x <= Double(k.width) + margin && $0.y <= Double(k.height) + margin
        }
        return inside ? pixels : nil
    }

    /// Core Image puts the origin at the bottom-left, so v is flipped (used for CIPerspectiveCorrection).
    public static func coreImagePoint(_ pixel: SIMD2<Double>, imageHeight: Int) -> SIMD2<Double> {
        SIMD2(pixel.x, Double(imageHeight) - pixel.y)
    }
}
