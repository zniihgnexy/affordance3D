import SwiftUI

/// iPhone AR demo v0 of issue AFFO-40: remember a drawer's sliding axis and state with two printed markers,
/// come back, and explain what changed. Guide: docs/iphone_ar_demo.md.
@main
struct DrawerMemoryApp: App {
    var body: some Scene {
        WindowGroup {
            HomeView()
        }
    }
}
