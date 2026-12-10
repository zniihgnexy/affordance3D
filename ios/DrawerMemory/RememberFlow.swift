import ARKit
import DrawerMemoryCore
import Foundation

/// What the first visit has recorded so far.
struct RememberProgress: Equatable {
    var frontTaps: [Vec3] = []
    var front: DrawerFront?
    var closedPose: Mat4?
    var closedAt: Date?
    var upInB: Vec3?
    var openPose: Mat4?
    var openAt: Date?
    var axis: SlideAxis?
    var snapshot: SnapshotRecord?
    var saved = false
}

enum BurstTarget {
    case closed
    case open
}

/// A state is recorded as the average of a short burst of frames in which both markers are tracked.
struct Burst {
    let target: BurstTarget
    let averager: PoseAverager
    let startedAt: Date
}

/// First visit ("Remember"), one step at a time: record closed, record open, picture of the inside, save.
/// To start again, go back to the home screen and enter the first visit again.
extension VisitController {
    static let burstFrames = 20
    /// A burst that cannot finish (a marker lost) is given up after this long.
    static let burstTimeout: TimeInterval = 3
    static let maximumBurstSpread = 0.015
    static let minimumSnapshotOpening = 0.05
    static let frontSizeRange = 0.03...1.5

    var rememberStep: RememberStep {
        RememberStep.current(markersSeen: track.bothTracked, hasClosed: remember.closedPose != nil,
                             hasAxis: remember.axis != nil, hasSnapshot: remember.snapshot != nil,
                             saved: remember.saved)
    }

    func rememberFrame() {
        if let burst, Date().timeIntervalSince(burst.startedAt) > Self.burstTimeout {
            self.burst = nil
            isBusy = false
            message = "Not recorded: keep both A and B in view. Hold steady and press again"
        } else if let burst, track.bothTracked, let pose = track.poseAInB {
            let next = Burst(target: burst.target, averager: burst.averager.adding(pose), startedAt: burst.startedAt)
            self.burst = next.averager.isComplete ? nil : next
            if next.averager.isComplete { finish(next) }
        }
        let stepHint = isTappingFront ? (remember.frontTaps.isEmpty ? "Tap the top-left corner of the drawer front" : "Now tap the bottom-right corner")
                                      : (isBusy ? "Hold steady…" : rememberStep.hint)
        setIfChanged(\.hint, trackingProblem ?? stepHint)
        guard let worldFromA = track.worldFromA else {
            overlay.update(worldFromA: nil, worldFromB: nil, arrow: nil, up: Vec3(0, 1, 0), seeThroughVisible: false)
            setIfChanged(\.labels, [])
            return
        }
        if let front = currentFront(worldFromA: worldFromA) { overlay.showFront(front) }
        overlay.update(worldFromA: worldFromA, worldFromB: track.worldFromB, arrow: nil, up: Vec3(0, 1, 0),
                       seeThroughVisible: false)
        setIfChanged(\.labels, liveLabel().map { [$0] } ?? [])
    }

    /// Tapped front, or the size from the settings centred on marker A.
    func currentFront(worldFromA: Mat4) -> DrawerFront? {
        if let front = remember.front { return front }
        if let fallbackFront { return fallbackFront }
        let upInA = Rigid.rotation(worldFromA).transpose * Vec3(0, 1, 0)
        fallbackFront = DrawerFront.centered(width: DemoSettings.frontWidth, height: DemoSettings.frontHeight,
                                             up: upInA)
        return fallbackFront
    }

    /// The settings changed the front size: rebuild the default box.
    func resetFallbackFront() { fallbackFront = nil }

    /// "Drawer: open 23 cm" above the front once the axis is known.
    private func liveLabel() -> ScreenLabel? {
        guard let axis = remember.axis, let closed = remember.closedPose, let pose = track.poseAInB,
              let worldFromB = track.worldFromB, let worldFromA = track.worldFromA,
              let front = currentFront(worldFromA: worldFromA), let up = remember.upInB else { return nil }
        let opening = SlideFit.opening(current: pose, closed: closed, axis: axis.direction)
        let anchor = Rigid.apply(pose, toPoint: front.topCenter) + RevisitOverlay.labelHeight * up
        return screenPoint(anchor, worldFromB: worldFromB)
            .map { ScreenLabel(kind: .state, text: DrawerText.currentLabel(opening: opening), point: $0) }
    }

    // MARK: Main button

    func performStep() {
        switch rememberStep {
        case .recordClosed: startBurst(.closed)
        case .recordOpen: startBurst(.open)
        case .takeSnapshot: takeSnapshot()
        case .save: saveMemory()
        case .findMarkers, .done: break
        }
    }

    private func startBurst(_ target: BurstTarget) {
        guard track.bothTracked else {
            message = "Markers A and B must both be in view"
            return
        }
        burst = Burst(target: target, averager: PoseAverager(sampleCount: Self.burstFrames), startedAt: Date())
        isBusy = true
        message = nil
    }

    private func finish(_ burst: Burst) {
        isBusy = false
        guard let pose = burst.averager.average() else { return }
        let spread = burst.averager.spread()
        guard spread <= Self.maximumBurstSpread else {
            message = String(format: "The phone or the drawer moved (%.1f cm). Hold steady and press again", spread * 100)
            return
        }
        switch burst.target {
        case .closed:
            guard let worldFromB = track.worldFromB else { return }
            remember.closedPose = pose
            remember.closedAt = Date()
            remember.upInB = simd_normalize(Rigid.rotation(worldFromB).transpose * Vec3(0, 1, 0))
            message = "Recorded: closed"
        case .open:
            finishOpen(pose)
        }
    }

    private func finishOpen(_ pose: Mat4) {
        guard let closed = remember.closedPose else { return }
        switch SlideFit.fit(closed: closed, open: pose) {
        case .success(let axis):
            remember.openPose = pose
            remember.openAt = Date()
            remember.axis = axis
            let summary = String(format: "Travel %.1f cm, rotation %.1f°", axis.travel * 100, axis.rotationDegrees)
            message = axis.isStraightSlide ? summary : summary + ". This does not look like a straight slide: go back to the home screen to start again"
        case .failure(.tooShort(let travel)):
            message = String(format: "Only %.1f cm open: pull it out further and press again", travel * 100)
        }
    }

    // MARK: Drawer front by two taps (from the settings)

    func beginFrontTaps() {
        remember.frontTaps = []
        isTappingFront = true
    }

    func calibrationTap(at point: CGPoint) {
        guard isTappingFront else { return }
        guard let worldFromA = track.worldFromA, let ray = tapRayInA(point, worldFromA: worldFromA) else {
            message = "Point the camera at marker A first"
            return
        }
        guard let hit = RayPlane.intersect(origin: ray.origin, direction: ray.direction, planePoint: .zero,
                                           planeNormal: Vec3(0, 1, 0)) else {
            message = "That tap missed the plane of the drawer front. Tap again"
            return
        }
        let taps = remember.frontTaps + [hit]
        guard taps.count == 2 else {
            remember.frontTaps = taps
            return
        }
        remember.frontTaps = []
        isTappingFront = false
        let upInA = Rigid.rotation(worldFromA).transpose * Vec3(0, 1, 0)
        guard let front = DrawerFront.fromDiagonal(taps[0], taps[1], up: upInA),
              Self.frontSizeRange.contains(front.width), Self.frontSizeRange.contains(front.height) else {
            message = "The front's size looks wrong. Tap its corners again in Settings"
            return
        }
        remember.front = front
        message = String(format: "Drawer front %.0f × %.0f cm", front.width * 100, front.height * 100)
    }
}
