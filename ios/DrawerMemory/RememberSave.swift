import ARKit
import DrawerMemoryCore
import Foundation

/// First visit, last two steps: the picture of the open drawer's inside, and saving the memory.
extension VisitController {
    func takeSnapshot() {
        guard let axis = remember.axis, let closed = remember.closedPose else { return }
        guard let frame = arView.session.currentFrame, track.bothTracked, let poseA = track.poseAInB,
              let worldFromA = track.worldFromA, let worldFromB = track.worldFromB,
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
        message = String(format: "已拍下抽屉内部（拉开 %.0f cm）", depth * 100)
    }

    /// Saves memory.json with the axis, the closed pose, the state now and the history of this visit.
    func saveMemory() {
        guard let closed = remember.closedPose, let open = remember.openPose, let axis = remember.axis,
              let up = remember.upInB, let closedAt = remember.closedAt, let openAt = remember.openAt else { return }
        guard track.isATracked, let pose = track.poseAInB, let worldFromA = track.worldFromA,
              let front = currentFront(worldFromA: worldFromA) else {
            message = "先让相机看到标记 A"
            return
        }
        let now = Date()
        let opening = SlideFit.opening(current: pose, closed: closed, axis: axis.direction)
        let events = [
            DrawerEvent(at: closedAt, opening: 0, source: .recorded, note: "recorded"),
            DrawerEvent(at: openAt, opening: axis.travel, source: .recorded, note: "axis set"),
            DrawerEvent(at: now, opening: opening, source: .recorded, note: "recorded"),
        ]
        let record = DrawerMemoryRecord(
            axis: axis, closedPoseAInB: closed, openPoseAInB: open, front: front, upInB: up,
            remembered: RememberedState(opening: opening, savedAt: now), snapshot: remember.snapshot, events: events)
        do {
            try store.save(memory: record)
        } catch {
            message = "保存失败：\(error.localizedDescription)"
            return
        }
        remember.saved = true
        message = "抽屉现在" + (SlideFit.isClosed(opening) ? "关着" : String(format: "开着 %.0f cm", opening * 100))
    }
}
