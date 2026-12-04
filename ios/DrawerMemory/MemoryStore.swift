import DrawerMemoryCore
import Foundation
import UIKit

/// The app's Documents folder: memory.json and the two snapshot pictures. Nothing leaves the phone.
/// There is no ARWorldMap: every measurement is in marker B's frame, so seeing B is enough to find the cabinet again.
struct MemoryStore {
    static let memoryFile = "memory.json"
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

    func write(_ data: Data, to file: String) throws {
        try data.write(to: url(file), options: .atomic)
    }

    func image(_ file: String) -> CGImage? {
        UIImage(contentsOfFile: url(file).path)?.cgImage
    }

    func clear() throws {
        for file in [Self.memoryFile, Self.snapshotFile, Self.interiorFile] {
            let path = url(file).path
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
        }
    }
}
