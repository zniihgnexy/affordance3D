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
                        Stepper("Width \(Int(widthCm)) cm", value: $widthCm, in: 10...150, step: 1)
                        Stepper("Height \(Int(heightCm)) cm", value: $heightCm, in: 5...80, step: 1)
                        Button("Tap two corners of the drawer front on screen") {
                            onCalibrate()
                            dismiss()
                        }
                    } header: {
                        Text("Drawer front (orange box, also the tap area)")
                    } footer: {
                        Text("Without corner taps the box has the size above, centred on marker A. Once two corners are tapped, the taps are used. Saved with the memory.")
                    }
                }
                if mode == .revisit {
                    Section {
                        Picker("See-through position", selection: $placement) {
                            Text("Top (where the inside really is)").tag(SeeThroughPlacement.top.rawValue)
                            Text("Front (on the drawer front)").tag(SeeThroughPlacement.front.rawValue)
                        }
                        .pickerStyle(.inline)
                        .onChange(of: placement) { onPlacementChange() }
                    } header: {
                        Text("See-through")
                    }
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .presentationDetents([.medium])
    }
}
