import Foundation
import simd
import Testing
@testable import DrawerMemoryCore

@Suite("Labels, memory.json, second-visit overlay")
struct MemoryAndOverlayTests {
    @Test("state label", arguments: [
        (0.0, 0.231, "Drawer: closed → opened 23 cm"),
        (0.0, 0.015, "Drawer: closed (unchanged)"),
        (0.0, -0.004, "Drawer: closed (unchanged)"),
        (0.20, 0.004, "Drawer: open 20 cm → closed"),
        (0.10, 0.23, "Drawer: open 10 cm → open 23 cm"),
        (0.20, 0.19, "Drawer: open 20 cm (unchanged)"),
    ])
    func stateLabel(remembered: Double, current: Double, text: String) {
        #expect(DrawerText.stateLabel(remembered: remembered, current: current) == text)
    }

    @Test("first-visit label", arguments: [(0.004, "Drawer: closed"), (0.236, "Drawer: open 24 cm")])
    func currentLabel(opening: Double, text: String) {
        #expect(DrawerText.currentLabel(opening: opening) == text)
    }

    @Test("see-through quad in A's frame for both placements")
    func seeThroughQuadInA() throws {
        let memory = Fixture.memory()
        let top = try #require(RevisitOverlay.seeThroughQuadInA(memory: memory, placement: .top))
        #expect(top == memory.snapshot?.interiorQuadInA)
        let front = try #require(RevisitOverlay.seeThroughQuadInA(memory: memory, placement: .front))
        #expect(Fixture.near(front[0] - memory.front.corners[0], Vec3(0, RevisitOverlay.frontLift, 0), 1e-12))
        #expect(RevisitOverlay.seeThroughQuadInA(memory: Fixture.memory(snapshot: false), placement: .top) == nil)
    }

    @Test("inside label shows the snapshot time")
    func insideLabel() throws {
        let utc = try #require(TimeZone(identifier: "UTC"))
        let nineOhTwo = Date(timeIntervalSince1970: 9 * 3600 + 2 * 60 + 30)
        #expect(DrawerText.insideLabel(seenAt: nineOhTwo, timeZone: utc) == "Inside (seen 09:02)")
    }

    @Test("memory.json round trip")
    func memoryRoundTrip() throws {
        let memory = Fixture.memory()
        let decoded = try MemoryCodec.decode(try MemoryCodec.encode(memory))
        #expect(decoded == memory)
        #expect(Fixture.near(decoded.axisInA, Vec3(0, 1, 0), 1e-12))
    }

    @Test("a damaged memory.json is refused", arguments: [
        ("\"formatVersion\" : 1", "\"formatVersion\" : 9"),
        ("\"imageFile\" : \"snapshot.jpg\"", "\"imageFile\" : \"..\\/..\\/etc\\/passwd\""),
        ("\"travel\" : ", "\"travel\" : -"),
    ])
    func damagedMemory(find: String, replace: String) throws {
        let text = try #require(String(data: try MemoryCodec.encode(Fixture.memory()), encoding: .utf8))
        #expect(text.contains(find))
        let broken = Data(text.replacingOccurrences(of: find, with: replace).utf8)
        #expect(throws: MemoryError.self) { try MemoryCodec.decode(broken) }
    }

    @Test("a non-unit axis is refused")
    func nonUnitAxis() {
        let m = Fixture.memory()
        let bad = DrawerMemoryRecord(axis: SlideAxis(direction: Vec3(2, 0, 0), travel: 0.3, rotationDegrees: 0),
                                     closedPoseAInB: m.closedPose, openPoseAInB: m.closedPose, front: m.front,
                                     upInB: m.upInB, remembered: m.remembered, snapshot: nil)
        #expect(throws: MemoryError.invalid("axis.direction")) { try MemoryCodec.validate(bad) }
    }

    @Test("opened since last time: label, arrow along the axis, no see-through")
    func overlayWhenOpened() throws {
        let memory = Fixture.memory(remembered: 0)
        let now = Fixture.opened(0.23)
        let d = RevisitOverlay.rawOpening(memory: memory, poseAInB: now)
        #expect(Fixture.near(d, 0.23, 1e-12))
        let overlay = RevisitOverlay.make(memory: memory, poseAInB: now, opening: d, seeThroughOn: true)
        #expect(overlay.changed)
        #expect(overlay.label == "Drawer: closed → opened 23 cm")
        let arrow = try #require(overlay.arrow)
        #expect(Fixture.near(arrow.to - arrow.from, 0.23 * Fixture.slideDirection, 1e-12))
        #expect(overlay.seeThroughQuadInB == nil)
        // The box and the label move with the drawer.
        let closedOverlay = RevisitOverlay.make(memory: memory, poseAInB: Fixture.closedA, opening: 0, seeThroughOn: false)
        let shift = overlay.labelAnchorInB - closedOverlay.labelAnchorInB
        #expect(Fixture.near(shift, 0.23 * Fixture.slideDirection, 1e-12))
        #expect(Fixture.near(overlay.frontCornersInB[0] - closedOverlay.frontCornersInB[0], shift, 1e-12))
        // The label is above the top edge.
        #expect(overlay.labelAnchorInB.y > overlay.frontCornersInB[0].y)
    }

    @Test("closed again: see-through quad sits inside the cabinet behind the front")
    func overlayWhenClosed() throws {
        let memory = Fixture.memory(remembered: 0)
        let overlay = RevisitOverlay.make(memory: memory, poseAInB: Fixture.closedA, opening: 0.004, seeThroughOn: true)
        #expect(!overlay.changed && overlay.arrow == nil)
        let quad = try #require(overlay.seeThroughQuadInB)
        // Back edge 25 cm behind the front edge, against the slide direction.
        let back = (quad[0] + quad[1]) / 2
        let frontEdge = (quad[2] + quad[3]) / 2
        #expect(Fixture.near(back - frontEdge, -0.25 * Fixture.slideDirection, 1e-12))
        #expect(overlay.insideLabelAnchorInB != nil)
        // Front placement: the picture lies on the front, lifted towards the viewer.
        let onFront = RevisitOverlay.make(memory: memory, poseAInB: Fixture.closedA, opening: 0.004, seeThroughOn: true,
                                          placement: .front)
        let frontQuad = try #require(onFront.seeThroughQuadInB)
        let lift = frontQuad[0] - onFront.frontCornersInB[0]
        #expect(Fixture.near(lift, RevisitOverlay.frontLift * Fixture.slideDirection, 1e-12))
    }

    @Test("closed but see-through not switched on: no see-through")
    func overlayClosedWithoutSeeThrough() {
        let overlay = RevisitOverlay.make(memory: Fixture.memory(), poseAInB: Fixture.closedA, opening: 0,
                                          seeThroughOn: false)
        #expect(overlay.seeThroughQuadInB == nil && overlay.insideLabelAnchorInB == nil)
    }

    @Test("no snapshot, no see-through")
    func overlayWithoutSnapshot() {
        let overlay = RevisitOverlay.make(memory: Fixture.memory(snapshot: false), poseAInB: Fixture.closedA, opening: 0,
                                          seeThroughOn: true)
        #expect(overlay.seeThroughQuadInB == nil && overlay.insideLabelAnchorInB == nil)
    }

    @Test("the snapshot fixture's opening projects inside the picture")
    func snapshotQuadIsVisible() throws {
        let memory = Fixture.memory()
        let shot = try #require(memory.snapshot)
        let poseA = try #require(Rigid.matrix(shot.poseAInB))
        let quadInB = shot.interiorQuadInA.map { Rigid.apply(poseA, toPoint: $0) }
        // Camera 1.2 m in front, looking back at the drawer (its -z towards -x of B), 0.6 m up.
        let look = Rigid.rotation(axis: Vec3(0, 1, 0), degrees: 90)
        let tilt = Rigid.rotation(axis: Vec3(1, 0, 0), degrees: -25)
        let camera = Rigid.make(rotation: look * tilt, translation: Vec3(1.2, 0.6, -0.2))
        #expect(CameraModel.projectQuad(quadInB, cameraPose: camera, intrinsics: shot.intrinsics) != nil)
    }
}
