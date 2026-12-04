import ARKit
import DrawerMemoryCore
import Foundation
import UIKit

/// The app's Documents folder: memory.json, the ARWorldMap and the two snapshot pictures. Nothing leaves the phone.
struct MemoryStore {
    static let memoryFile = "memory.json"
    static let worldMapFile = "worldmap.arexperience"
    static let snapshotFile = "snapshot.jpg"
    static let interiorFile = "interior.png"

    let folder: URL

    static var standard: MemoryStore {
        MemoryStore(folder: FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0])
    }

    func url(_ file: String) -> URL { folder.appendingPathComponent(file, isDirectory: false) }

    var hasMemory: Bool { FileManager.default.fileExists(atPath: url(Self.memoryFile).path) }

    /// Nil when there is no memory yet; throws when the file is there but cannot be used.
    func loadMemory() throws -> DrawerMemoryRecord? {
        guard hasMemory else { return nil }
        return try MemoryCodec.decode(try Data(contentsOf: url(Self.memoryFile)))
    }

    func save(memory: DrawerMemoryRecord) throws {
        try MemoryCodec.encode(memory).write(to: url(Self.memoryFile), options: .atomic)
    }

    /// Image anchors are taken out of the map: the markers are found again live, and an old anchor for A would
    /// sit where the drawer was when the map was saved.
    func save(worldMap: ARWorldMap) throws {
        worldMap.anchors = worldMap.anchors.filter { !($0 is ARImageAnchor) }
        let data = try NSKeyedArchiver.archivedData(withRootObject: worldMap, requiringSecureCoding: true)
        try data.write(to: url(Self.worldMapFile), options: .atomic)
    }

    func loadWorldMap() throws -> ARWorldMap? {
        let file = url(Self.worldMapFile)
        guard FileManager.default.fileExists(atPath: file.path) else { return nil }
        return try NSKeyedUnarchiver.unarchivedObject(ofClass: ARWorldMap.self, from: try Data(contentsOf: file))
    }

    func write(_ data: Data, to file: String) throws {
        try data.write(to: url(file), options: .atomic)
    }

    func image(_ file: String) -> CGImage? {
        UIImage(contentsOfFile: url(file).path)?.cgImage
    }

    func clear() throws {
        for file in [Self.memoryFile, Self.worldMapFile, Self.snapshotFile, Self.interiorFile] {
            let path = url(file).path
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
        }
    }
}
