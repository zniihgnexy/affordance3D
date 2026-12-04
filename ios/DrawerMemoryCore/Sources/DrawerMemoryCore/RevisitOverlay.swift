import simd

public struct Segment: Equatable {
    public let from: Vec3
    public let to: Vec3

    public init(from: Vec3, to: Vec3) {
        self.from = from
        self.to = to
    }
}

/// Where the see-through picture is drawn (a setting; the default is `top`).
public enum SeeThroughPlacement: String, Codable, CaseIterable {
    /// Where the inside really is: the opening's quad, pushed back into the cabinet with the drawer.
    case top
    /// Flat on the drawer front.
    case front
}

/// What the second visit draws for one frame, all in B's frame. Pure: the app maps it to RealityKit entities and
/// screen labels.
public struct RevisitOverlay: Equatable {
    public static let labelHeight = 0.06
    public static let arrowHeight = 0.015
    public static let insideLabelOffset = 0.03
    public static let frontLift = 0.003

    public let opening: Double
    public let changed: Bool
    public let label: String
    /// The orange box on the drawer front (follows the drawer).
    public let frontCornersInB: [Vec3]
    /// The state label sits above the middle of the front's top edge, so it slides with the drawer.
    public let labelAnchorInB: Vec3
    /// Along the slide axis, from the remembered position to the current one; nil when nothing changed.
    public let arrow: Segment?
    /// See-through quad (top-left, top-right, bottom-right, bottom-left of the inside picture); nil unless
    /// see-through is switched on, the drawer is closed and a snapshot exists.
    public let seeThroughQuadInB: [Vec3]?
    public let insideLabelAnchorInB: Vec3?

    /// Opening of the drawer now, unsmoothed, from the live pose of A in B.
    public static func rawOpening(memory: DrawerMemoryRecord, poseAInB: Mat4) -> Double {
        SlideFit.opening(current: poseAInB, closed: memory.closedPose, axis: memory.axis.direction)
    }

    /// - Parameters:
    ///   - poseAInB: live pose of marker A in B's frame.
    ///   - opening: the (smoothed) opening to display.
    ///   - seeThroughOn: see-through switched on by tapping (it still shows only while the drawer is closed).
    public static func make(memory: DrawerMemoryRecord, poseAInB: Mat4, opening: Double, seeThroughOn: Bool,
                            placement: SeeThroughPlacement = .top) -> RevisitOverlay {
        let up = simd_normalize(memory.upInB)
        let u = memory.axis.direction
        let remembered = memory.remembered.opening
        let changed = SlideFit.hasChanged(remembered: remembered, current: opening)
        let corners = memory.front.corners.map { Rigid.apply(poseAInB, toPoint: $0) }
        let topNow = Rigid.apply(poseAInB, toPoint: memory.front.topCenter)
        let topClosed = Rigid.apply(memory.closedPose, toPoint: memory.front.topCenter) + arrowHeight * up
        let arrow = changed ? Segment(from: topClosed + remembered * u, to: topClosed + opening * u) : nil
        let seeThrough = seeThroughOn
            ? seeThroughQuad(memory: memory, poseAInB: poseAInB, opening: opening, placement: placement) : nil
        return RevisitOverlay(
            opening: opening, changed: changed,
            label: DrawerText.stateLabel(remembered: remembered, current: opening),
            frontCornersInB: corners, labelAnchorInB: topNow + labelHeight * up, arrow: arrow,
            seeThroughQuadInB: seeThrough, insideLabelAnchorInB: seeThrough.map { insideAnchor($0, placement, up) })
    }

    /// The see-through quad in A's frame (it moves with the drawer, so the app builds its mesh once in A's frame).
    /// Corners match the inside picture: top-left, top-right, bottom-right, bottom-left. Nil without a snapshot.
    public static func seeThroughQuadInA(memory: DrawerMemoryRecord, placement: SeeThroughPlacement) -> [Vec3]? {
        guard let snapshot = memory.snapshot else { return nil }
        switch placement {
        case .top: return snapshot.interiorQuadInA
        case .front: return memory.front.corners.map { $0 + frontLift * Vec3(0, 1, 0) }
        }
    }

    private static func seeThroughQuad(memory: DrawerMemoryRecord, poseAInB: Mat4, opening: Double,
                                       placement: SeeThroughPlacement) -> [Vec3]? {
        guard SlideFit.isClosed(opening) else { return nil }
        return seeThroughQuadInA(memory: memory, placement: placement)?.map { Rigid.apply(poseAInB, toPoint: $0) }
    }

    /// Above the back edge for the top placement, below the bottom edge for the front placement.
    private static func insideAnchor(_ quad: [Vec3], _ placement: SeeThroughPlacement, _ up: Vec3) -> Vec3 {
        switch placement {
        case .top: return (quad[0] + quad[1]) / 2 + insideLabelOffset * up
        case .front: return (quad[2] + quad[3]) / 2 - insideLabelOffset * up
        }
    }
}
