import DrawerMemoryCore
import RealityKit
import SwiftUI

struct ARViewContainer: UIViewRepresentable {
    let arView: ARView

    func makeUIView(context: Context) -> ARView { arView }

    func updateUIView(_ uiView: ARView, context: Context) {}
}

/// One visit: the camera with the AR overlay, English labels in AR, Chinese buttons. "隐藏按钮" leaves a clean
/// picture for iOS screen recording; tapping the (invisible) top-right corner brings the buttons back.
struct VisitView: View {
    @StateObject private var controller: VisitController
    @Environment(\.dismiss) private var dismiss

    init(mode: VisitMode) {
        _controller = StateObject(wrappedValue: VisitController(mode: mode))
    }

    var body: some View {
        ZStack {
            ARViewContainer(arView: controller.arView)
                .ignoresSafeArea()
                .gesture(SpatialTapGesture().onEnded { controller.handleTap(at: $0.location) })
            labelLayer
            banner
            if controller.controlsHidden { revealCorner } else { panel }
        }
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear { controller.start() }
        .onDisappear { controller.stop() }
    }

    /// Labels sit at the projected 3D anchor, in the AR view's full-screen coordinates.
    private var labelLayer: some View {
        ZStack {
            ForEach(controller.labels) { label in
                Text(label.text)
                    .font(.system(size: label.kind == .state ? 19 : 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(label.kind == .state ? Color(uiColor: Palette.orange) : Color.black.opacity(0.6),
                                in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .fixedSize()
                    .position(label.point)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }

    private var banner: some View {
        VStack {
            HStack {
                Text(DrawerText.versionBanner)
                    .font(.caption.monospaced())
                    .foregroundStyle(.white)
                    .padding(6)
                    .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 6))
                Spacer()
            }
            Spacer()
        }
        .padding(12)
        .allowsHitTesting(false)
    }

    private var revealCorner: some View {
        VStack {
            HStack {
                Spacer()
                Color.clear
                    .frame(width: 80, height: 80)
                    .contentShape(Rectangle())
                    .onTapGesture { controller.controlsHidden = false }
            }
            Spacer()
        }
    }

    private var panel: some View {
        VStack(spacing: 10) {
            Spacer()
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(controller.status).font(.headline)
                    Spacer()
                    Text("\(controller.markers)  \(controller.fps) fps").font(.caption.monospaced())
                }
                if let message = controller.message {
                    Text(message).font(.subheadline).fixedSize(horizontal: false, vertical: true)
                }
            }
            .foregroundStyle(.white)
            .padding(12)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            buttons
        }
        .padding(12)
    }

    @ViewBuilder private var buttons: some View {
        let columns = [GridItem(.flexible()), GridItem(.flexible())]
        LazyVGrid(columns: columns, spacing: 8) {
            switch controller.mode {
            case .remember: rememberButtons
            case .revisit: revisitButtons
            }
            PanelButton(title: "隐藏按钮", done: false) { controller.controlsHidden = true }
            PanelButton(title: "返回", done: false) { dismiss() }
        }
    }

    @ViewBuilder private var rememberButtons: some View {
        let progress = controller.remember
        PanelButton(title: controller.isTappingFront ? "点两个角…" : "标定正面（可选）", done: progress.front != nil) {
            controller.beginFrontTaps()
        }
        PanelButton(title: "记录：关", done: progress.closedPose != nil) { controller.recordClosed() }
        PanelButton(title: "记录：开", done: progress.axis != nil) { controller.recordOpen() }
        PanelButton(title: "拍下抽屉内部", done: progress.snapshot != nil) { controller.takeSnapshot() }
        PanelButton(title: "保存记忆", done: progress.saved) { controller.saveMemory() }
    }

    @ViewBuilder private var revisitButtons: some View {
        PanelButton(title: controller.placement == .top ? "透视：顶面" : "透视：正面", done: false) {
            controller.togglePlacement()
        }
    }
}

private struct PanelButton: View {
    let title: String
    let done: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if done { Image(systemName: "checkmark.circle.fill") }
                Text(title)
            }
            .font(.system(size: 16, weight: .semibold))
            .frame(maxWidth: .infinity, minHeight: 44)
        }
        .buttonStyle(.borderedProminent)
        .tint(done ? .green : Color(uiColor: Palette.orange))
    }
}
