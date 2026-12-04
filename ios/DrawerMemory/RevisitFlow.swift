import ARKit
import DrawerMemoryCore
import Foundation

/// Second visit ("回来"): relocalise with the saved map, measure the drawer against the memory, draw the overlay.
extension VisitController {
    /// Loads memory.json, the inside picture and the world map; returns the map for the session (or nil).
    func prepareRevisit() -> ARWorldMap? {
        do {
            guard let loaded = try store.loadMemory() else {
                message = "还没有记忆：先做第 1 次来访"
                return nil
            }
            memory = loaded
            overlay.showFront(loaded.front)
            if let snapshot = loaded.snapshot, let image = store.image(snapshot.interiorFile) {
                interiorImage = image
                try applyPlacement(placement)
            }
            let map = try store.loadWorldMap()
            hasWorldMap = map != nil
            return map
        } catch {
            message = "记忆读不出来：\(error.localizedDescription)"
            return nil
        }
    }

    func togglePlacement() {
        let next: SeeThroughPlacement = placement == .top ? .front : .top
        do {
            try applyPlacement(next)
            placement = next
        } catch {
            message = "透视画面换不了：\(error.localizedDescription)"
        }
    }

    private func applyPlacement(_ newPlacement: SeeThroughPlacement) throws {
        guard let memory, let interiorImage,
              let quad = RevisitOverlay.seeThroughQuadInA(memory: memory, placement: newPlacement) else { return }
        try overlay.setSeeThrough(quadInA: quad, image: interiorImage)
    }

    func revisitFrame() {
        guard let memory, let pose = track.poseAInB, let worldFromB = track.worldFromB else {
            overlay.update(worldFromA: nil, worldFromB: nil, arrow: nil, up: Vec3(0, 1, 0), seeThroughVisible: false)
            setIfChanged(\.labels, [])
            return
        }
        let raw = RevisitOverlay.rawOpening(memory: memory, poseAInB: pose)
        if track.isATracked { filter = filter.updated(with: raw) }
        let drawn = RevisitOverlay.make(memory: memory, poseAInB: pose, opening: filter.value ?? raw,
                                        placement: placement)
        overlay.update(worldFromA: worldFromB * pose, worldFromB: worldFromB, arrow: drawn.arrow, up: memory.upInB,
                       seeThroughVisible: drawn.seeThroughQuadInB != nil && interiorImage != nil)
        var next = [screenLabel(.state, drawn.label, pointInB: drawn.labelAnchorInB, worldFromB: worldFromB)]
        if let anchor = drawn.insideLabelAnchorInB, let snapshot = memory.snapshot, interiorImage != nil {
            next.append(screenLabel(.inside, DrawerText.insideLabel(seenAt: snapshot.takenAt), pointInB: anchor,
                                    worldFromB: worldFromB))
        }
        setIfChanged(\.labels, next.compactMap { $0 })
    }
}
