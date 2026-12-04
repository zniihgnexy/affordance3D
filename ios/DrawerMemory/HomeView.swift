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
            Text("抽屉状态记忆 · v0（打印标记）").font(.title3).foregroundStyle(.secondary)
            Text(summary.text)
                .font(.body)
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(uiColor: .secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            Spacer()
            bigButton("第 1 次来访：记住", color: Color(uiColor: Palette.orange)) { visit = .remember }
            bigButton("第 2 次来访：回来", color: .blue) { visit = .revisit }
                .disabled(!summary.exists)
            Button("清除记忆", role: .destructive) { confirmClear = true }
                .frame(maxWidth: .infinity)
                .disabled(!summary.exists)
        }
        .padding(24)
        .fullScreenCover(item: $visit, onDismiss: { summary = .load() }) { VisitView(mode: $0) }
        .confirmationDialog("清除记忆、房间地图和照片？", isPresented: $confirmClear, titleVisibility: .visible) {
            Button("清除", role: .destructive) {
                do {
                    try MemoryStore.standard.clear()
                    summary = .load()
                } catch {
                    summary = MemorySummary(exists: true, text: "清除失败：\(error.localizedDescription)")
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
                return MemorySummary(exists: false, text: "还没有记忆。先做第 1 次来访。")
            }
            let time = memory.remembered.savedAt.formatted(date: .abbreviated, time: .shortened)
            let state = SlideFit.isClosed(memory.remembered.opening)
                ? "关着" : String(format: "开着 %.0f cm", memory.remembered.opening * 100)
            let lines = [
                "记住于 \(time)，当时抽屉\(state)。",
                String(format: "滑动轴：录到的开合量 %.1f cm，转角 %.1f°。", memory.axis.travel * 100,
                       memory.axis.rotationDegrees),
                memory.snapshot == nil ? "没有拍抽屉内部。" : "拍了抽屉内部。",
            ]
            return MemorySummary(exists: true, text: lines.joined(separator: "\n"))
        } catch {
            return MemorySummary(exists: true, text: "记忆文件读不出来（\(error.localizedDescription)）。可以清除后重做。")
        }
    }
}
