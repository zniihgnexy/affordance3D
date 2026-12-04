import ARKit
import CoreImage
import CoreImage.CIFilterBuiltins
import DrawerMemoryCore
import UIKit

enum ImagingError: Error {
    case missingMarker(String)
}

/// The two printed markers, bundled as PNGs whose side is the printed side (see ios/markers/make_markers.py).
enum MarkerImages {
    static func referenceImages() throws -> Set<ARReferenceImage> {
        let images = try [MarkerSpec.drawerFront, MarkerSpec.cabinetBody].map { spec -> ARReferenceImage in
            guard let url = Bundle.main.url(forResource: spec.name, withExtension: "png"),
                  let image = UIImage(contentsOfFile: url.path)?.cgImage else {
                throw ImagingError.missingMarker(spec.name)
            }
            let reference = ARReferenceImage(image, orientation: .up, physicalWidth: CGFloat(spec.widthMetres))
            reference.name = spec.name
            return reference
        }
        return Set(images)
    }
}

/// The first visit's picture of the open drawer: the camera image as it is, and the drawer's opening cut out of it
/// and straightened (seen from above), for the see-through in the second visit.
enum SnapshotImaging {
    private static let context = CIContext()
    static let maximumInteriorSide: CGFloat = 1024

    static func cgImage(from pixelBuffer: CVPixelBuffer) -> CGImage? {
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        return context.createCGImage(image, from: image.extent)
    }

    /// `corners` are pixels (origin top-left) of the opening's top-left, top-right, bottom-right, bottom-left.
    static func rectify(_ image: CGImage, corners: [SIMD2<Double>]) -> CGImage? {
        guard corners.count == 4 else { return nil }
        let point = { (pixel: SIMD2<Double>) -> CGPoint in
            let p = CameraModel.coreImagePoint(pixel, imageHeight: image.height)
            return CGPoint(x: p.x, y: p.y)
        }
        let filter = CIFilter.perspectiveCorrection()
        filter.inputImage = CIImage(cgImage: image)
        filter.topLeft = point(corners[0])
        filter.topRight = point(corners[1])
        filter.bottomRight = point(corners[2])
        filter.bottomLeft = point(corners[3])
        guard var output = filter.outputImage else { return nil }
        let side = max(output.extent.width, output.extent.height)
        if side > maximumInteriorSide {
            let scale = maximumInteriorSide / side
            output = output.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        return context.createCGImage(output, from: output.extent)
    }

    static func jpeg(_ image: CGImage) -> Data? { UIImage(cgImage: image).jpegData(compressionQuality: 0.85) }

    static func png(_ image: CGImage) -> Data? { UIImage(cgImage: image).pngData() }

    static func intrinsics(of camera: ARCamera) -> PinholeIntrinsics {
        let k = camera.intrinsics
        return PinholeIntrinsics(fx: Double(k.columns.0.x), fy: Double(k.columns.1.y),
                                 cx: Double(k.columns.2.x), cy: Double(k.columns.2.y),
                                 width: Int(camera.imageResolution.width), height: Int(camera.imageResolution.height))
    }
}
