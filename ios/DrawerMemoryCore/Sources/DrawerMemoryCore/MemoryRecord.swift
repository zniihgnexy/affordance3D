import Foundation
import simd

public struct MarkerSpec: Codable, Equatable {
    public let name: String
    /// Printed side length in metres (ARKit's physicalWidth).
    public let widthMetres: Double

    public init(name: String, widthMetres: Double) {
        self.name = name
        self.widthMetres = widthMetres
    }

    public static let drawerFront = MarkerSpec(name: "marker_A_10cm", widthMetres: 0.10)
    public static let cabinetBody = MarkerSpec(name: "marker_B_15cm", widthMetres: 0.15)
}

/// The drawer's state when the first visit was saved.
public struct RememberedState: Codable, Equatable {
    public let opening: Double
    public let savedAt: Date

    public init(opening: Double, savedAt: Date) {
        self.opening = opening
        self.savedAt = savedAt
    }
}

/// The picture of the open drawer's inside, taken in the first visit, for see-through in the second.
public struct SnapshotRecord: Codable, Equatable {
    /// File names in the app's Documents folder: the camera image and the rectified view of the opening.
    public let imageFile: String
    public let interiorFile: String
    public let intrinsics: PinholeIntrinsics
    public let cameraPoseInB: [Double]
    public let poseAInB: [Double]
    /// Opening of the drawer when the picture was taken (metres); the depth of the visible inside.
    public let opening: Double
    /// The opening's quad in A's frame (see `DrawerFront.interiorQuad`); it moves with the drawer.
    public let interiorQuadInA: [Vec3]
    public let takenAt: Date

    public init(imageFile: String, interiorFile: String, intrinsics: PinholeIntrinsics, cameraPoseInB: Mat4,
                poseAInB: Mat4, opening: Double, interiorQuadInA: [Vec3], takenAt: Date) {
        self.imageFile = imageFile
        self.interiorFile = interiorFile
        self.intrinsics = intrinsics
        self.cameraPoseInB = Rigid.array(cameraPoseInB)
        self.poseAInB = Rigid.array(poseAInB)
        self.opening = opening
        self.interiorQuadInA = interiorQuadInA
        self.takenAt = takenAt
    }
}

/// Everything the first visit remembers about the drawer, all in the frame of marker B. Saved as memory.json.
public struct DrawerMemoryRecord: Codable, Equatable {
    public static let currentFormatVersion = 1

    public let formatVersion: Int
    public let markerA: MarkerSpec
    public let markerB: MarkerSpec
    public let axis: SlideAxis
    public let closedPoseAInB: [Double]
    public let openPoseAInB: [Double]
    public let front: DrawerFront
    /// Gravity's up in B's frame (B does not move, so this holds in every visit).
    public let upInB: Vec3
    public let remembered: RememberedState
    public let snapshot: SnapshotRecord?
    /// State history written in the first visit (the second visit's observations are shown, not saved, so the
    /// second visit can be rehearsed again and again).
    public let events: [DrawerEvent]

    public init(axis: SlideAxis, closedPoseAInB: Mat4, openPoseAInB: Mat4, front: DrawerFront, upInB: Vec3,
                remembered: RememberedState, snapshot: SnapshotRecord?, events: [DrawerEvent] = [],
                markerA: MarkerSpec = .drawerFront, markerB: MarkerSpec = .cabinetBody) {
        self.formatVersion = Self.currentFormatVersion
        self.markerA = markerA
        self.markerB = markerB
        self.axis = axis
        self.closedPoseAInB = Rigid.array(closedPoseAInB)
        self.openPoseAInB = Rigid.array(openPoseAInB)
        self.front = front
        self.upInB = upInB
        self.remembered = remembered
        self.snapshot = snapshot
        self.events = events
    }

    /// Closed pose of A in B. Only call on a validated record (identity otherwise).
    public var closedPose: Mat4 { Rigid.matrix(closedPoseAInB) ?? matrix_identity_double4x4 }

    /// The slide direction in A's own frame (constant for a straight slide).
    public var axisInA: Vec3 { Rigid.rotation(closedPose).transpose * axis.direction }
}

public enum MemoryError: Error, Equatable {
    case invalid(String)
}

/// memory.json reading and writing. Anything read back is checked before use: the file is outside input.
public enum MemoryCodec {
    public static func encode(_ record: DrawerMemoryRecord) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(record)
    }

    public static func decode(_ data: Data) throws -> DrawerMemoryRecord {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let record = try decoder.decode(DrawerMemoryRecord.self, from: data)
        try validate(record)
        return record
    }

    public static func validate(_ r: DrawerMemoryRecord) throws {
        func require(_ ok: Bool, _ what: String) throws { if !ok { throw MemoryError.invalid(what) } }
        try require(r.formatVersion == DrawerMemoryRecord.currentFormatVersion, "formatVersion")
        try require(Rigid.matrix(r.closedPoseAInB) != nil, "closedPoseAInB")
        try require(Rigid.matrix(r.openPoseAInB) != nil, "openPoseAInB")
        try require(isUnit(r.axis.direction), "axis.direction")
        try require(r.axis.travel.isFinite && r.axis.travel > 0, "axis.travel")
        try require(r.front.isValid, "front")
        try require(isUnit(r.upInB), "upInB")
        try require(r.remembered.opening.isFinite, "remembered.opening")
        try require(r.events.count <= maximumEvents && r.events.allSatisfy { $0.openingCm.isFinite }, "events")
        guard let s = r.snapshot else { return }
        try require(isPlainFileName(s.imageFile) && isPlainFileName(s.interiorFile), "snapshot file names")
        try require(s.intrinsics.isValid, "snapshot.intrinsics")
        try require(Rigid.matrix(s.cameraPoseInB) != nil && Rigid.matrix(s.poseAInB) != nil, "snapshot poses")
        try require(s.interiorQuadInA.count == 4, "snapshot.interiorQuadInA")
        try require(s.opening.isFinite && s.opening > 0, "snapshot.opening")
    }

    static let maximumEvents = 1000

    static func isUnit(_ v: Vec3) -> Bool { abs(simd_length(v) - 1) < 1e-3 }

    /// File names from the JSON are joined to the Documents folder, so no folders and no "..".
    static func isPlainFileName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && !name.contains("\\") && name != "." && name != ".." && !name.hasPrefix(".")
    }
}
