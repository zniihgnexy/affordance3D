import ARKit
import DrawerMemoryCore
import RealityKit
import UIKit

/// Colours shared by the 3D overlay and the SwiftUI labels and buttons.
enum Palette {
    static let orange = UIColor(red: 1.0, green: 0.55, blue: 0.0, alpha: 1)
}

/// The 3D part of the overlay. Geometry that moves with the drawer (the orange box, the see-through picture) is
/// built once in marker A's frame; the arrow is in marker B's frame. Each frame only the two frame transforms and
/// the arrow are set. Text labels are 2D views placed by the controller (sharper in screen recordings).
@MainActor
final class OverlayScene {
    static let edgeThickness: Float = 0.006
    static let arrowThickness: Float = 0.008
    static let arrowHeadLength = 0.04
    static let arrowHeadHalfWidth = 0.025
    static let seeThroughOpacity: Float = 0.8
    static let flashNanoseconds: UInt64 = 180_000_000

    private let root = AnchorEntity(world: SIMD3<Float>(0, 0, 0))
    private let aFrame = Entity()
    private let bFrame = Entity()
    private var frontEdges: [ModelEntity] = []
    private let arrowParts: [ModelEntity]
    private var seeThrough: ModelEntity?
    private(set) var front: DrawerFront?

    init(arView: ARView) {
        arrowParts = (0..<3).map { _ in Self.bar(color: Palette.orange) }
        root.addChild(aFrame)
        root.addChild(bFrame)
        arrowParts.forEach { part in
            part.isEnabled = false
            bFrame.addChild(part)
        }
        arView.scene.addAnchor(root)
    }

    /// The orange box: four bars along the front's edges, in A's frame.
    func showFront(_ newFront: DrawerFront) {
        guard newFront != front, newFront.isValid else { return }
        front = newFront
        frontEdges.forEach { $0.removeFromParent() }
        let c = newFront.corners.map { SIMD3<Float>($0) }
        frontEdges = (0..<4).map { i in
            let edge = Self.bar(color: Palette.orange)
            Self.place(edge, from: c[i], to: c[(i + 1) % 4], thickness: Self.edgeThickness)
            aFrame.addChild(edge)
            return edge
        }
    }

    /// A short white flash of the orange box, when a tap on the drawer is taken.
    func flashFront() {
        frontEdges.forEach { $0.model?.materials = [UnlitMaterial(color: .white)] }
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: Self.flashNanoseconds)
            self?.frontEdges.forEach { $0.model?.materials = [UnlitMaterial(color: Palette.orange)] }
        }
    }

    /// The inside picture on a quad in A's frame (corners: top-left, top-right, bottom-right, bottom-left).
    func setSeeThrough(quadInA: [Vec3], image: CGImage) throws {
        seeThrough?.removeFromParent()
        seeThrough = nil
        guard quadInA.count == 4 else { return }
        var descriptor = MeshDescriptor(name: "inside")
        descriptor.positions = MeshBuffers.Positions(quadInA.map { SIMD3<Float>($0) })
        // RealityKit's texture origin is the bottom-left (USD convention): the picture's top row is v = 1.
        descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(
            [SIMD2<Float>(0, 1), SIMD2<Float>(1, 1), SIMD2<Float>(1, 0), SIMD2<Float>(0, 0)])
        // Both windings, so the picture shows from either side.
        descriptor.primitives = .triangles([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2])
        let mesh = try MeshResource.generate(from: [descriptor])
        let texture = try TextureResource.generate(from: image, options: .init(semantic: .color))
        var material = UnlitMaterial()
        material.color = .init(tint: .white, texture: .init(texture))
        material.blending = .transparent(opacity: .init(scale: Self.seeThroughOpacity))
        let entity = ModelEntity(mesh: mesh, materials: [material])
        entity.isEnabled = false
        aFrame.addChild(entity)
        seeThrough = entity
    }

    /// Per frame. Nil poses hide what hangs off that frame.
    func update(worldFromA: Mat4?, worldFromB: Mat4?, arrow: Segment?, up: Vec3, seeThroughVisible: Bool) {
        aFrame.isEnabled = worldFromA != nil
        if let worldFromA { aFrame.transform = Transform(matrix: Rigid.float(worldFromA)) }
        bFrame.isEnabled = worldFromB != nil
        if let worldFromB { bFrame.transform = Transform(matrix: Rigid.float(worldFromB)) }
        seeThrough?.isEnabled = seeThroughVisible
        placeArrow(arrow, up: up)
    }

    /// Shaft plus a two-bar head at the current position, in B's frame.
    private func placeArrow(_ arrow: Segment?, up: Vec3) {
        guard let arrow, simd_distance(arrow.from, arrow.to) > 1e-3 else {
            arrowParts.forEach { $0.isEnabled = false }
            return
        }
        let direction = simd_normalize(arrow.to - arrow.from)
        let sideways = simd_cross(direction, up)
        let side = simd_length(sideways) > 1e-6 ? simd_normalize(sideways) : Vec3(1, 0, 0)
        let base = arrow.to - Self.arrowHeadLength * direction
        let ends = [(arrow.from, arrow.to),
                    (arrow.to, base + Self.arrowHeadHalfWidth * side),
                    (arrow.to, base - Self.arrowHeadHalfWidth * side)]
        for (part, end) in zip(arrowParts, ends) {
            Self.place(part, from: SIMD3<Float>(end.0), to: SIMD3<Float>(end.1), thickness: Self.arrowThickness)
            part.isEnabled = true
        }
    }

    private static func bar(color: UIColor) -> ModelEntity {
        ModelEntity(mesh: .generateBox(size: 1), materials: [UnlitMaterial(color: color)])
    }

    /// A unit box stretched into a bar from `a` to `b`.
    private static func place(_ entity: Entity, from a: SIMD3<Float>, to b: SIMD3<Float>, thickness: Float) {
        let delta = b - a
        let length = simd_length(delta)
        entity.position = (a + b) / 2
        entity.orientation = length > 1e-6 ? simd_quatf(from: SIMD3<Float>(0, 0, 1), to: delta / length)
                                           : simd_quatf(angle: 0, axis: SIMD3<Float>(0, 1, 0))
        entity.scale = SIMD3<Float>(thickness, thickness, max(length, 1e-4))
    }
}
