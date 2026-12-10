import ARKit
import Combine
import DrawerMemoryCore
import RealityKit
import SwiftUI

enum VisitMode: String, Identifiable {
    case remember
    case revisit

    var id: String { rawValue }
}

/// A text label drawn as a 2D view at the screen position of a 3D point.
struct ScreenLabel: Identifiable, Equatable {
    enum Kind: String {
        case state
        case inside
    }

    let kind: Kind
    let text: String
    let point: CGPoint

    var id: String { kind.rawValue }
}

/// The history card on screen: it sits on top of the state label; a short line joins it to the drawer's top edge.
struct CardModel: Equatable {
    let rows: [HistoryRow]
    let footer: String?
    let labelPoint: CGPoint
    let edgePoint: CGPoint
}

/// Latest poses of the two markers in ARKit's world frame.
struct MarkerTrack: Equatable {
    var worldFromA: Mat4?
    var worldFromB: Mat4?
    var isATracked = false
    var isBTracked = false

    /// Pose of A in B's frame: every measured quantity lives in B's frame.
    var poseAInB: Mat4? {
        guard let worldFromA, let worldFromB else { return nil }
        return Rigid.relative(base: worldFromB, target: worldFromA)
    }

    var bothTracked: Bool { isATracked && isBTracked }

    func updated(with anchors: [ARAnchor]) -> MarkerTrack {
        var next = self
        for case let image as ARImageAnchor in anchors {
            let pose = Rigid.double(image.transform)
            let name = image.referenceImage.name
            if name == MarkerSpec.drawerFront.name {
                next.worldFromA = pose
                next.isATracked = image.isTracked
            } else if name == MarkerSpec.cabinetBody.name {
                next.worldFromB = pose
                next.isBTracked = image.isTracked
            }
        }
        return next
    }
}

/// Runs the AR session for one visit and publishes what the SwiftUI view shows. Visit-specific steps are in
/// RememberFlow.swift (first visit) and RevisitFlow.swift (second visit).
@MainActor
final class VisitController: NSObject, ObservableObject {
    static let fpsWindow: TimeInterval = 1

    let mode: VisitMode
    let arView: ARView
    let store: MemoryStore
    let overlay: OverlayScene
    let haptics = UIImpactFeedbackGenerator(style: .medium)

    /// The one line at the bottom that says what to do next.
    @Published var hint = "Starting the camera…"
    /// Result of the last button (first visit), under the hint.
    @Published var message: String?
    @Published var markers = "A –  B –"
    @Published var fps = 0
    @Published var labels: [ScreenLabel] = []
    @Published var card: CardModel?
    @Published var controlsHidden = false
    @Published var remember = RememberProgress()
    @Published var isBusy = false
    @Published var isTappingFront = false
    @Published var stage: RevisitStage = .summary

    var track = MarkerTrack()
    var trackingProblem: String?
    var burst: Burst?
    var memory: DrawerMemoryRecord?
    var interiorImage: CGImage?
    var filter = OpeningFilter(alpha: 0.35)
    var history = EventTracker(events: [])
    var fallbackFront: DrawerFront?
    var hasSeenCabinet = false
    private var updateSubscription: Cancellable?
    private var framesInWindow = 0
    private var windowTime: TimeInterval = 0

    init(mode: VisitMode, store: MemoryStore = .standard) {
        self.mode = mode
        self.store = store
        arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        overlay = OverlayScene(arView: arView)
        super.init()
        arView.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disablePersonOcclusion,
                                .disableGroundingShadows, .disableCameraGrain]
        arView.session.delegate = self
        updateSubscription = arView.scene.subscribe(to: SceneEvents.Update.self) { [weak self] event in
            self?.countRenderedFrame(event.deltaTime)
        }
    }

    func start() {
        guard ARWorldTrackingConfiguration.isSupported else {
            hint = "This device does not support world tracking"
            return
        }
        do {
            let configuration = ARWorldTrackingConfiguration()
            configuration.detectionImages = try MarkerImages.referenceImages()
            configuration.maximumNumberOfTrackedImages = 2
            configuration.environmentTexturing = .none
            if mode == .revisit { prepareRevisit() }
            arView.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
            haptics.prepare()
        } catch {
            hint = "Could not start: \(error.localizedDescription)"
        }
    }

    func stop() {
        arView.session.pause()
    }

    func handleTap(at point: CGPoint) {
        switch mode {
        case .remember: calibrationTap(at: point)
        case .revisit: drawerTap(at: point)
        }
    }

    /// A tap's ray in marker A's frame.
    func tapRayInA(_ point: CGPoint, worldFromA: Mat4) -> (origin: Vec3, direction: Vec3)? {
        guard let ray = arView.ray(through: point) else { return nil }
        let aFromWorld = Rigid.inverse(worldFromA)
        return (Rigid.apply(aFromWorld, toPoint: Vec3(ray.origin)),
                Rigid.apply(aFromWorld, toDirection: Vec3(ray.direction)))
    }

    func setIfChanged<T: Equatable>(_ keyPath: ReferenceWritableKeyPath<VisitController, T>, _ value: T) {
        if self[keyPath: keyPath] != value { self[keyPath: keyPath] = value }
    }

    /// Screen position of a point given in B's frame; nil when behind the camera or off screen.
    func screenPoint(_ pointInB: Vec3, worldFromB: Mat4) -> CGPoint? {
        let world = SIMD3<Float>(Rigid.apply(worldFromB, toPoint: pointInB))
        guard let point = arView.project(world), arView.bounds.insetBy(dx: -40, dy: -40).contains(point) else {
            return nil
        }
        return point
    }

    private func handle(_ frame: ARFrame) {
        track = track.updated(with: frame.anchors)
        setIfChanged(\.markers, "A \(track.isATracked ? "✓" : "–")  B \(track.isBTracked ? "✓" : "–")")
        trackingProblem = Self.problem(frame.camera.trackingState)
        switch mode {
        case .remember: rememberFrame()
        case .revisit: revisitFrame()
        }
    }

    private static func problem(_ state: ARCamera.TrackingState) -> String? {
        switch state {
        case .normal: return nil
        case .notAvailable: return "Tracking not available"
        case .limited(.initializing): return "Starting tracking: move the phone slowly"
        case .limited(.excessiveMotion): return "The phone is moving too fast. Slow down"
        case .limited(.insufficientFeatures): return "Too little detail in view: include the desk and its surroundings"
        case .limited: return "Tracking limited: move the phone slowly"
        }
    }

    private func countRenderedFrame(_ delta: TimeInterval) {
        framesInWindow += 1
        windowTime += delta
        guard windowTime >= Self.fpsWindow else { return }
        setIfChanged(\.fps, Int((Double(framesInWindow) / windowTime).rounded()))
        framesInWindow = 0
        windowTime = 0
    }
}

extension VisitController: ARSessionDelegate {
    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        MainActor.assumeIsolated { self.handle(frame) }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        let text = "AR error: \(error.localizedDescription)"
        MainActor.assumeIsolated { self.hint = text }
    }

    nonisolated func sessionWasInterrupted(_ session: ARSession) {
        MainActor.assumeIsolated { self.hint = "Camera interrupted" }
    }
}
