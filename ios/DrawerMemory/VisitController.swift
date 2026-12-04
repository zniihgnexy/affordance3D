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

    @Published var status = "启动相机…"
    @Published var markers = "A –  B –"
    @Published var message: String?
    @Published var labels: [ScreenLabel] = []
    @Published var fps = 0
    @Published var controlsHidden = false
    @Published var remember = RememberProgress()
    @Published var isTappingFront = false
    @Published var placement: SeeThroughPlacement = .top

    var track = MarkerTrack()
    var burst: Burst?
    var memory: DrawerMemoryRecord?
    var interiorImage: CGImage?
    var filter = OpeningFilter(alpha: 0.35)
    var hasWorldMap = false
    /// First-visit box before the corners are tapped; computed once so the box is not rebuilt every frame.
    var fallbackFront: DrawerFront?
    var hasRelocalized = false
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
            status = "这台设备不支持世界跟踪"
            return
        }
        do {
            let configuration = ARWorldTrackingConfiguration()
            configuration.detectionImages = try MarkerImages.referenceImages()
            configuration.maximumNumberOfTrackedImages = 2
            configuration.environmentTexturing = .none
            if mode == .revisit {
                configuration.initialWorldMap = prepareRevisit()
            }
            arView.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        } catch {
            status = "启动失败：\(error.localizedDescription)"
        }
    }

    func stop() {
        arView.session.pause()
    }

    func setIfChanged<T: Equatable>(_ keyPath: ReferenceWritableKeyPath<VisitController, T>, _ value: T) {
        if self[keyPath: keyPath] != value { self[keyPath: keyPath] = value }
    }

    /// Screen position of a point given in B's frame; nil when behind the camera.
    func screenLabel(_ kind: ScreenLabel.Kind, _ text: String, pointInB: Vec3, worldFromB: Mat4) -> ScreenLabel? {
        let world = SIMD3<Float>(Rigid.apply(worldFromB, toPoint: pointInB))
        guard let point = arView.project(world) else { return nil }
        return ScreenLabel(kind: kind, text: text, point: point)
    }

    private func handle(_ frame: ARFrame) {
        track = track.updated(with: frame.anchors)
        setIfChanged(\.markers, "A \(track.isATracked ? "✓" : "–")  B \(track.isBTracked ? "✓" : "–")")
        updateStatus(frame)
        switch mode {
        case .remember: rememberFrame()
        case .revisit: revisitFrame()
        }
    }

    private func updateStatus(_ frame: ARFrame) {
        let text: String
        switch frame.camera.trackingState {
        case .notAvailable:
            text = "跟踪不可用"
        case .limited(.relocalizing):
            text = "正在认出房间…"
        case .limited(.initializing):
            text = hasWorldMap ? "正在认出房间…" : "正在初始化：慢慢移动手机"
        case .limited(.excessiveMotion):
            text = "手机动得太快"
        case .limited(.insufficientFeatures):
            text = "画面里可认的东西太少：对准桌面和周围"
        case .limited:
            text = "跟踪受限"
        case .normal:
            if hasWorldMap { hasRelocalized = true }
            text = normalStatus(frame)
        }
        setIfChanged(\.status, text)
    }

    private func normalStatus(_ frame: ARFrame) -> String {
        switch mode {
        case .revisit:
            return hasRelocalized ? "已定位" : "没有房间地图：只靠标记"
        case .remember:
            switch frame.worldMappingStatus {
            case .mapped: return "跟踪正常 · 房间地图已够"
            case .extending: return "跟踪正常 · 房间地图在扩展"
            default: return "跟踪正常 · 房间地图还不够：在柜子周围慢慢走一走"
            }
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
        let text = "AR 出错：\(error.localizedDescription)"
        MainActor.assumeIsolated { self.status = text }
    }

    nonisolated func sessionWasInterrupted(_ session: ARSession) {
        MainActor.assumeIsolated { self.status = "相机被打断" }
    }
}
