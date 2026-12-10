import DrawerMemoryCore
import SwiftUI

/// Start screen: the two visits and what is remembered so far.
struct HomeView: View {
    @State private var visit: VisitMode?
    @State private var summary = MemorySummary.load()
    @State private var confirmClear = false

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("DrawerMemory").font(.largeTitle.bold())
            Text("Drawer state memory · v0 (printed markers)").font(.title3).foregroundStyle(.secondary)
            Text(summary.text)
                .font(.body)
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(uiColor: .secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            Spacer()
            bigButton("Visit 1: Remember", color: Color(uiColor: Palette.orange)) { visit = .remember }
            bigButton("Visit 2: Come back", color: .blue) { visit = .revisit }
                .disabled(!summary.exists)
            Button("Clear memory", role: .destructive) { confirmClear = true }
                .frame(maxWidth: .infinity)
                .disabled(!summary.exists)
        }
        .padding(24)
        .fullScreenCover(item: $visit, onDismiss: { summary = .load() }) { VisitView(mode: $0) }
        .confirmationDialog("Clear the memory, room map and pictures?", isPresented: $confirmClear, titleVisibility: .visible) {
            Button("Clear", role: .destructive) {
                do {
                    try MemoryStore.standard.clear()
                    summary = .load()
                } catch {
                    summary = MemorySummary(exists: true, text: "Could not clear: \(error.localizedDescription)")
                }
            }
        }
    }

    private func bigButton(_ title: String, color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title).font(.title3.weight(.semibold)).frame(maxWidth: .infinity, minHeight: 56)
        }
        .buttonStyle(.borderedProminent)
        .tint(color)
    }
}

struct MemorySummary {
    let exists: Bool
    let text: String

    static func load(store: MemoryStore = .standard) -> MemorySummary {
        do {
            guard let memory = try store.loadMemory() else {
                return MemorySummary(exists: false, text: "No memory yet. Do visit 1 first.")
            }
            let time = memory.remembered.savedAt.formatted(date: .abbreviated, time: .shortened)
            let state = SlideFit.isClosed(memory.remembered.opening)
                ? "closed" : String(format: "open %.0f cm", memory.remembered.opening * 100)
            let lines = [
                "Remembered \(time); the drawer was \(state).",
                String(format: "Slide axis: recorded travel %.1f cm, rotation %.1f°.", memory.axis.travel * 100,
                       memory.axis.rotationDegrees),
                memory.snapshot == nil ? "No picture of the inside." : "Picture of the inside taken.",
            ]
            return MemorySummary(exists: true, text: lines.joined(separator: "\n"))
        } catch {
            return MemorySummary(exists: true, text: "Could not read the memory file (\(error.localizedDescription)). Clear it and start again.")
        }
    }
}
