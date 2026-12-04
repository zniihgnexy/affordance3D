import DrawerMemoryCore
import SwiftUI

/// The few things that are not on the main screen. Stored in UserDefaults.
enum DemoSettings {
    static let frontWidthKey = "frontWidthCm"
    static let frontHeightKey = "frontHeightCm"
    static let placementKey = "seeThroughPlacement"
    /// Default drawer front when the corners are not tapped, centred on marker A (issue AFFO-40).
    static let defaultWidthCm = 40.0
    static let defaultHeightCm = 12.0

    static var frontWidth: Double { centimetres(frontWidthKey, defaultWidthCm) / 100 }
    static var frontHeight: Double { centimetres(frontHeightKey, defaultHeightCm) / 100 }

    static var placement: SeeThroughPlacement {
        SeeThroughPlacement(rawValue: UserDefaults.standard.string(forKey: placementKey) ?? "") ?? .top
    }

    private static func centimetres(_ key: String, _ fallback: Double) -> Double {
        let value = UserDefaults.standard.double(forKey: key)
        return value > 0 ? value : fallback
    }
}

/// Settings sheet (the gear). Front size and corner taps matter in the first visit; the see-through position in
/// the second.
struct SettingsView: View {
    let mode: VisitMode
    let onCalibrate: () -> Void
    let onPlacementChange: () -> Void
    @Environment(\.dismiss) private var dismiss
    @AppStorage(DemoSettings.frontWidthKey) private var widthCm = DemoSettings.defaultWidthCm
    @AppStorage(DemoSettings.frontHeightKey) private var heightCm = DemoSettings.defaultHeightCm
    @AppStorage(DemoSettings.placementKey) private var placement = SeeThroughPlacement.top.rawValue

    var body: some View {
        NavigationStack {
            Form {
                if mode == .remember {
                    Section {
                        Stepper("宽 \(Int(widthCm)) cm", value: $widthCm, in: 10...150, step: 1)
                        Stepper("高 \(Int(heightCm)) cm", value: $heightCm, in: 5...80, step: 1)
                        Button("在画面上点抽屉正面的两个角") {
                            onCalibrate()
                            dismiss()
                        }
                    } header: {
                        Text("抽屉正面（橙色框，也是点击区域）")
                    } footer: {
                        Text("不点两个角时，框按上面的尺寸、以标记 A 为中心。点了两个角，就以点的为准。保存记忆时一起存下。")
                    }
                }
                if mode == .revisit {
                    Section {
                        Picker("透视画面的位置", selection: $placement) {
                            Text("顶面（内部真实所在的位置）").tag(SeeThroughPlacement.top.rawValue)
                            Text("正面（贴在抽屉正面）").tag(SeeThroughPlacement.front.rawValue)
                        }
                        .pickerStyle(.inline)
                        .onChange(of: placement) { onPlacementChange() }
                    } header: {
                        Text("透视")
                    }
                }
            }
            .navigationTitle("设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("完成") { dismiss() } }
        }
        .presentationDetents([.medium])
    }
}
