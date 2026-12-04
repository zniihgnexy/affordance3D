import ARKit
import DrawerMemoryCore
import Foundation

/// What the first visit has recorded so far.
struct RememberProgress: Equatable {
    var frontTaps: [Vec3] = []
    var front: DrawerFront?
    var closedPose: Mat4?
    var upInB: Vec3?
    var openPose: Mat4?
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
}

/// First visit ("记住"): drawer front (optional taps), closed and open states, the inside picture, then save.
extension VisitController {
    static let burstFrames = 20
    static let maximumBurstSpread = 0.015
    static let minimumSnapshotOpening = 0.05
    static let markerMargin = 0.02
    static let frontSizeRange = 0.03...1.5

    func rememberFrame() {
        if let burst, track.isATracked, track.isBTracked, let pose = track.poseAInB {
            let next = Burst(target: burst.target, averager: burst.averager.adding(pose))
            self.burst = next.averager.isComplete ? nil : next
            if next.averager.isComplete { finish(next) }
        }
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

    /// Tapped front, or the marker square plus a margin until the corners are tapped.
    func currentFront(worldFromA: Mat4) -> DrawerFront? {
        if let front = remember.front { return front }
        if let fallbackFront { return fallbackFront }
        let upInA = Rigid.rotation(worldFromA).transpose * Vec3(0, 1, 0)
        fallbackFront = DrawerFront.aroundMarker(side: MarkerSpec.drawerFront.widthMetres, margin: Self.markerMargin,
                                                 up: upInA)
        return fallbackFront
    }

    /// "Drawer: open 23 cm" above the front once the axis is known.
    private func liveLabel() -> ScreenLabel? {
        guard let axis = remember.axis, let closed = remember.closedPose, let pose = track.poseAInB,
              let worldFromB = track.worldFromB, let worldFromA = track.worldFromA,
              let front = currentFront(worldFromA: worldFromA), let up = remember.upInB else { return nil }
        let opening = SlideFit.opening(current: pose, closed: closed, axis: axis.direction)
        let anchor = Rigid.apply(pose, toPoint: front.topCenter) + RevisitOverlay.labelHeight * up
        return screenLabel(.state, DrawerText.currentLabel(opening: opening), pointInB: anchor, worldFromB: worldFromB)
    }

    // MARK: Buttons

    func beginFrontTaps() {
        remember.frontTaps = []
        isTappingFront = true
        message = "点抽屉正面的左上角"
    }

    func handleTap(at point: CGPoint) {
        guard mode == .remember, isTappingFront else { return }
        guard let worldFromA = track.worldFromA, let ray = arView.ray(through: point) else {
            message = "先让相机看到标记 A"
            return
        }
        let aFromWorld = Rigid.inverse(worldFromA)
        let origin = Rigid.apply(aFromWorld, toPoint: Vec3(ray.origin))
        let direction = Rigid.apply(aFromWorld, toDirection: Vec3(ray.direction))
        guard let hit = RayPlane.intersect(origin: origin, direction: direction, planePoint: .zero,
                                           planeNormal: Vec3(0, 1, 0)) else {
            message = "没点到抽屉正面所在的平面，再点一次"
            return
        }
        let taps = remember.frontTaps + [hit]
        guard taps.count == 2 else {
            remember.frontTaps = taps
            message = "再点右下角"
            return
        }
        remember.frontTaps = []
        isTappingFront = false
        let upInA = Rigid.rotation(worldFromA).transpose * Vec3(0, 1, 0)
        guard let front = DrawerFront.fromDiagonal(taps[0], taps[1], up: upInA),
              Self.frontSizeRange.contains(front.width), Self.frontSizeRange.contains(front.height) else {
            message = "正面的大小不对，重新标定"
            return
        }
        remember.front = front
        message = String(format: "正面 %.0f × %.0f cm", front.width * 100, front.height * 100)
    }

    func recordClosed() { startBurst(.closed) }

    func recordOpen() {
        guard remember.closedPose != nil else {
            message = "先关好抽屉，按「记录：关」"
            return
        }
        startBurst(.open)
    }

    private func startBurst(_ target: BurstTarget) {
        guard track.isATracked, track.isBTracked else {
            message = "要同时看到标记 A 和 B"
            return
        }
        burst = Burst(target: target, averager: PoseAverager(sampleCount: Self.burstFrames))
        message = "拿稳，正在记录…"
    }

    private func finish(_ burst: Burst) {
        guard let pose = burst.averager.average() else { return }
        let spread = burst.averager.spread()
        guard spread <= Self.maximumBurstSpread else {
            message = String(format: "手机或抽屉在动（晃了 %.1f cm），拿稳再录一次", spread * 100)
            return
        }
        switch burst.target {
        case .closed:
            guard let worldFromB = track.worldFromB else { return }
            remember.closedPose = pose
            remember.upInB = simd_normalize(Rigid.rotation(worldFromB).transpose * Vec3(0, 1, 0))
            remember.openPose = nil
            remember.axis = nil
            remember.snapshot = nil
            message = "已记录：关。现在拉开抽屉，按「记录：开」"
        case .open:
            finishOpen(pose)
        }
    }

    private func finishOpen(_ pose: Mat4) {
        guard let closed = remember.closedPose else { return }
        switch SlideFit.fit(closed: closed, open: pose) {
        case .success(let axis):
            remember.openPose = pose
            remember.axis = axis
            let summary = String(format: "开合量 %.1f cm，转角 %.1f°", axis.travel * 100, axis.rotationDegrees)
            message = axis.isStraightSlide ? summary : summary + "。看起来不是直线滑动，可以重录"
        case .failure(.tooShort(let travel)):
            message = String(format: "只拉开了 %.1f cm，拉开多一点再录", travel * 100)
        }
    }

    func takeSnapshot() {
        guard let axis = remember.axis, let closed = remember.closedPose else {
            message = "先录「关」和「开」"
            return
        }
        guard let frame = arView.session.currentFrame, track.isATracked, track.isBTracked,
              let poseA = track.poseAInB, let worldFromA = track.worldFromA, let worldFromB = track.worldFromB,
              let front = currentFront(worldFromA: worldFromA) else {
            message = "要同时看到标记 A 和 B"
            return
        }
        let depth = SlideFit.opening(current: poseA, closed: closed, axis: axis.direction)
        guard depth >= Self.minimumSnapshotOpening else {
            message = "抽屉拉开得太少，拉开再拍"
            return
        }
        let quadInA = front.interiorQuad(axisInA: Rigid.rotation(closed).transpose * axis.direction, depth: depth)
        let cameraInB = Rigid.relative(base: worldFromB, target: Rigid.double(frame.camera.transform))
        let intrinsics = SnapshotImaging.intrinsics(of: frame.camera)
        let quadInB = quadInA.map { Rigid.apply(poseA, toPoint: $0) }
        guard let pixels = CameraModel.projectQuad(quadInB, cameraPose: cameraInB, intrinsics: intrinsics) else {
            message = "抽屉里面没拍全：退后一点，或从更高处往下拍"
            return
        }
        guard let image = SnapshotImaging.cgImage(from: frame.capturedImage),
              let inside = SnapshotImaging.rectify(image, corners: pixels),
              let jpeg = SnapshotImaging.jpeg(image), let png = SnapshotImaging.png(inside) else {
            message = "图片处理失败，再拍一次"
            return
        }
        do {
            try store.write(jpeg, to: MemoryStore.snapshotFile)
            try store.write(png, to: MemoryStore.interiorFile)
        } catch {
            message = "图片保存失败：\(error.localizedDescription)"
            return
        }
        remember.snapshot = SnapshotRecord(
            imageFile: MemoryStore.snapshotFile, interiorFile: MemoryStore.interiorFile, intrinsics: intrinsics,
            cameraPoseInB: cameraInB, poseAInB: poseA, opening: depth, interiorQuadInA: quadInA, takenAt: Date())
        message = String(format: "已拍下抽屉内部（拉开 %.0f cm）。关上抽屉后按「保存记忆」", depth * 100)
    }

    func saveMemory() {
        guard let closed = remember.closedPose, let open = remember.openPose, let axis = remember.axis,
              let up = remember.upInB else {
            message = "先录「关」和「开」"
            return
        }
        guard let worldFromA = track.worldFromA, let front = currentFront(worldFromA: worldFromA) else {
            message = "先让相机看到标记 A"
            return
        }
        let opening = track.poseAInB.map { SlideFit.opening(current: $0, closed: closed, axis: axis.direction) } ?? 0
        let record = DrawerMemoryRecord(
            axis: axis, closedPoseAInB: closed, openPoseAInB: open, front: front, upInB: up,
            remembered: RememberedState(opening: opening, savedAt: Date()), snapshot: remember.snapshot)
        let mapIsThin = arView.session.currentFrame?.worldMappingStatus != .mapped
        message = "正在保存…"
        arView.session.getCurrentWorldMap { [weak self] map, error in
            Task { @MainActor in self?.finishSave(record, map: map, error: error, mapIsThin: mapIsThin) }
        }
    }

    private func finishSave(_ record: DrawerMemoryRecord, map: ARWorldMap?, error: Error?, mapIsThin: Bool) {
        guard let map else {
            message = "房间地图取不到（\(error?.localizedDescription ?? "未知原因")）：在柜子周围慢慢走一走再存"
            return
        }
        do {
            try store.save(worldMap: map)
            try store.save(memory: record)
        } catch {
            message = "保存失败：\(error.localizedDescription)"
            return
        }
        remember.saved = true
        let state = SlideFit.isClosed(record.remembered.opening)
            ? "关着" : String(format: "开着 %.0f cm", record.remembered.opening * 100)
        message = "已保存，抽屉现在\(state)。" + (mapIsThin ? "房间地图还不够完整，多走几步再存一次更稳。" : "")
    }
}
