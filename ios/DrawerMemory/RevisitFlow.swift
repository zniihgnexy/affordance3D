import ARKit
import DrawerMemoryCore
import Foundation

/// Second visit ("Come back"): seeing marker B finds the cabinet again; the drawer is measured against the memory.
/// Tapping the drawer cycles summary → history → history with see-through → summary.
extension VisitController {
    /// A tap within this distance of the drawer front (metres) counts as a tap on the drawer.
    static let tapMargin = 0.05

    func prepareRevisit() {
        do {
            guard let loaded = try store.loadMemory() else {
                hint = "No memory yet: do visit 1 first"
                return
            }
            memory = loaded
            history = EventTracker(events: loaded.events)
            overlay.showFront(loaded.front)
            if let snapshot = loaded.snapshot, let image = store.image(snapshot.interiorFile) {
                interiorImage = image
                applyPlacement()
            }
        } catch {
            hint = "Could not read the memory: \(error.localizedDescription)"
        }
    }

    /// Builds the see-through picture where the settings say (top or front).
    func applyPlacement() {
        guard let memory, let interiorImage,
              let quad = RevisitOverlay.seeThroughQuadInA(memory: memory, placement: DemoSettings.placement) else {
            return
        }
        do {
            try overlay.setSeeThrough(quadInA: quad, image: interiorImage)
        } catch {
            hint = "Could not make the see-through picture: \(error.localizedDescription)"
        }
    }

    func drawerTap(at point: CGPoint) {
        guard let memory, let worldFromA = track.worldFromA,
              let ray = tapRayInA(point, worldFromA: worldFromA),
              memory.front.isHit(rayOrigin: ray.origin, rayDirection: ray.direction, margin: Self.tapMargin) else {
            return
        }
        stage = stage.next
        haptics.impactOccurred()
        haptics.prepare()
        overlay.flashFront()
    }

    func revisitFrame() {
        guard let memory else { return }
        if track.isBTracked && !hasSeenCabinet { hasSeenCabinet = true }
        guard let pose = track.poseAInB, let worldFromB = track.worldFromB else {
            setIfChanged(\.hint, trackingProblem ?? (hasSeenCabinet ? "Point at marker A on the drawer" : "Looking for the cabinet (marker B)…"))
            overlay.update(worldFromA: nil, worldFromB: nil, arrow: nil, up: Vec3(0, 1, 0), seeThroughVisible: false)
            setIfChanged(\.labels, [])
            setIfChanged(\.card, nil)
            return
        }
        setIfChanged(\.hint, trackingProblem ?? stage.hint)
        let raw = RevisitOverlay.rawOpening(memory: memory, poseAInB: pose)
        if track.isATracked {
            filter = filter.updated(with: raw)
            history = history.observing(opening: filter.value ?? raw, at: Date())
        }
        let opening = filter.value ?? raw
        let drawn = RevisitOverlay.make(memory: memory, poseAInB: pose, opening: opening,
                                        seeThroughOn: stage.isSeeThroughOn && interiorImage != nil,
                                        placement: DemoSettings.placement)
        overlay.update(worldFromA: worldFromB * pose, worldFromB: worldFromB, arrow: drawn.arrow, up: memory.upInB,
                       seeThroughVisible: drawn.seeThroughQuadInB != nil)
        let labelPoint = screenPoint(drawn.labelAnchorInB, worldFromB: worldFromB)
        var next = labelPoint.map { [ScreenLabel(kind: .state, text: drawn.label, point: $0)] } ?? []
        if let anchor = drawn.insideLabelAnchorInB, let snapshot = memory.snapshot,
           let point = screenPoint(anchor, worldFromB: worldFromB) {
            next.append(ScreenLabel(kind: .inside, text: DrawerText.insideLabel(seenAt: snapshot.takenAt), point: point))
        }
        setIfChanged(\.labels, next)
        setIfChanged(\.card, historyCard(memory: memory, pose: pose, opening: opening, labelPoint: labelPoint,
                                         worldFromB: worldFromB))
    }

    private func historyCard(memory: DrawerMemoryRecord, pose: Mat4, opening: Double, labelPoint: CGPoint?,
                             worldFromB: Mat4) -> CardModel? {
        guard stage.showsHistory, let labelPoint,
              let edgePoint = screenPoint(Rigid.apply(pose, toPoint: memory.front.topCenter), worldFromB: worldFromB)
        else { return nil }
        return CardModel(rows: HistoryCard.rows(events: history.events, currentOpening: opening, now: Date()),
                         footer: stage.historyFooter(opening: opening), labelPoint: labelPoint, edgePoint: edgePoint)
    }
}
