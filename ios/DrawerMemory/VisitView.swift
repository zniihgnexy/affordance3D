import DrawerMemoryCore
import RealityKit
import SwiftUI

struct ARViewContainer: UIViewRepresentable {
    let arView: ARView

    func makeUIView(context: Context) -> ARView { arView }

    func updateUIView(_ uiView: ARView, context: Context) {}
}

/// One visit: the camera with the AR overlay; all text, in AR and in the hint and
/// buttons, is English (it goes into the paper video). "Hide" leaves a clean picture for iOS screen recording (labels, card and see-through stay); tapping the
/// invisible top-right corner brings the buttons back.
struct VisitView: View {
    @StateObject private var controller: VisitController
    @Environment(\.dismiss) private var dismiss
    @State private var showSettings = false

    init(mode: VisitMode) {
        _controller = StateObject(wrappedValue: VisitController(mode: mode))
    }

    var body: some View {
        ZStack {
            ARViewContainer(arView: controller.arView)
                .ignoresSafeArea()
                .gesture(SpatialTapGesture().onEnded { controller.handleTap(at: $0.location) })
            OverlayLabels(labels: controller.labels, card: controller.card)
            banner
            if controller.controlsHidden { revealCorner } else { controls }
        }
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear { controller.start() }
        .onDisappear { controller.stop() }
        .sheet(isPresented: $showSettings) {
            SettingsView(mode: controller.mode,
                         onCalibrate: { controller.beginFrontTaps() },
                         onPlacementChange: { controller.applyPlacement() })
                .onDisappear { controller.resetFallbackFront() }
        }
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

    private var controls: some View {
        VStack(spacing: 10) {
            HStack {
                Spacer()
                Text("\(controller.markers)  \(controller.fps) fps")
                    .font(.caption.monospaced())
                    .foregroundStyle(.white)
                    .padding(6)
                    .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 6))
            }
            .padding(.top, 34)
            Spacer()
            VStack(alignment: .leading, spacing: 4) {
                Text(controller.hint).font(.title3.weight(.semibold))
                if let message = controller.message {
                    Text(message).font(.subheadline).foregroundStyle(.white.opacity(0.85))
                }
            }
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            HStack(spacing: 8) {
                SmallButton(systemImage: "chevron.left", title: "Back") { dismiss() }
                if controller.mode == .remember, let title = controller.rememberStep.buttonTitle {
                    Button(action: controller.performStep) {
                        Text(title).font(.title3.weight(.bold)).frame(maxWidth: .infinity, minHeight: 50)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color(uiColor: Palette.orange))
                    .disabled(controller.isBusy)
                } else {
                    Spacer()
                }
                SmallButton(systemImage: "gearshape", title: "Settings") { showSettings = true }
                SmallButton(systemImage: "eye.slash", title: "Hide") { controller.controlsHidden = true }
            }
        }
        .padding(12)
    }
}

private struct SmallButton: View {
    let systemImage: String
    let title: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 2) {
                Image(systemName: systemImage).font(.system(size: 17, weight: .semibold))
                Text(title).font(.caption2).lineLimit(1).minimumScaleFactor(0.7)
            }
            .frame(width: 52, height: 50)
        }
        .buttonStyle(.bordered)
        .tint(.white)
    }
}
