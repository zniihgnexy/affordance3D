// swift-tools-version:5.9
// Geometry of the iPhone drawer demo (issue AFFO-40), with no ARKit or UIKit in it, so that it is tested on the
// Mac with `swift test` (see ../test_core.sh) and linked into the app as a local package.
import PackageDescription

let package = Package(
    name: "DrawerMemoryCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "DrawerMemoryCore", targets: ["DrawerMemoryCore"])],
    targets: [
        .target(name: "DrawerMemoryCore"),
        .testTarget(name: "DrawerMemoryCoreTests", dependencies: ["DrawerMemoryCore"]),
    ]
)
