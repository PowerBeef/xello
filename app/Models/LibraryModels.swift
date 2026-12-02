// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct GameDiscEntry: Identifiable, Equatable, Hashable, Sendable {
  let id: String
  let path: String
  let discNumber: UInt32
  let packageFormat: String
  let fileSizeBytes: UInt64

  var displayLabel: String {
    if discNumber > 0 {
      return "Disc \(discNumber)"
    }
    return URL(fileURLWithPath: path).lastPathComponent
  }
}

nonisolated struct PackageExecutableEntry: Identifiable, Equatable, Hashable, Sendable {
  var id: String { relativePath }
  let relativePath: String
  let titleID: UInt32
  let isDefault: Bool

  var titleIDHex: String {
    String(format: "%08X", titleID)
  }

  var displayLabel: String {
    isDefault ? "\(relativePath) (Default)" : relativePath
  }
}

nonisolated struct TitlePatchInfo: Identifiable, Equatable, Hashable, Sendable {
  var id: String { "\(sourceFile)::\(name)" }
  let name: String
  let desc: String
  let author: String
  let sourceFile: String
  let entryCount: UInt32
  let defaultEnabled: Bool
  let isEnabled: Bool
  let hasUserOverride: Bool
}

nonisolated struct LibraryGameItem: Identifiable, Equatable, Hashable, Sendable {
  let id: String
  let titleID: UInt32
  let titleIDHex: String
  let mediaIDHex: String
  let titleName: String
  let primaryPath: String
  let packageFormat: String
  let engineFamily: String
  let defaultEdramMode: String
  let hasProfile: Bool
  let hasUserOverride: Bool
  let pdataFunctionCount: UInt32
  let totalSizeBytes: UInt64
  let discs: [GameDiscEntry]
  let sourceFolderPath: String
  let lastPlayedDate: Date?

  var isMultiDisc: Bool {
    discs.count > 1
  }

  var formattedSize: String {
    ByteCountFormatter.string(fromByteCount: Int64(totalSizeBytes), countStyle: .file)
  }

  var shortFormatTag: String {
    let upper = packageFormat.uppercased()
    if upper.contains("XGD3") { return "XGD3" }
    if upper.contains("XGD2") { return "XGD2" }
    if upper.contains("XISO") { return "XISO" }
    if upper.contains("ZAR") || upper.contains("ZARCHIVE") { return "ZAR" }
    if upper.contains("STFS") { return "STFS" }
    if upper.contains("GOD") || upper.contains("SVOD") { return "GOD" }
    if upper.contains("XEX") { return "XEX2" }
    if upper.contains("HOST") { return "DIR" }
    return upper.isEmpty ? "XBOX360" : String(upper.prefix(8))
  }

  var monogramLetters: String {
    let words = titleName.split { !$0.isLetter && !$0.isNumber }
    if words.count >= 2 {
      let first = words[0].prefix(1)
      let second = words[1].prefix(1)
      return "\(first)\(second)".uppercased()
    }
    return String(titleName.prefix(2)).uppercased()
  }
}

nonisolated struct LibraryScanError: Identifiable, Equatable, Sendable {
  let id: String
  let fileName: String
  let filePath: String
  let detail: String
}

nonisolated enum LibraryCollection: Hashable, Identifiable, Sendable {
  case allGames
  case recentlyPlayed
  case multiDisc
  case customOverrides
  case folder(String)

  var id: String {
    switch self {
    case .allGames:
      return "collection.all"
    case .recentlyPlayed:
      return "collection.recent"
    case .multiDisc:
      return "collection.multidisc"
    case .customOverrides:
      return "collection.overrides"
    case .folder(let path):
      return "folder.\(path)"
    }
  }

  var title: String {
    switch self {
    case .allGames:
      return "All Games"
    case .recentlyPlayed:
      return "Recently Played"
    case .multiDisc:
      return "Multi-Disc"
    case .customOverrides:
      return "Custom Overrides"
    case .folder(let path):
      return URL(fileURLWithPath: path).lastPathComponent
    }
  }

  var symbolName: String {
    switch self {
    case .allGames:
      return "square.grid.2x2"
    case .recentlyPlayed:
      return "clock"
    case .multiDisc:
      return "opticaldisc"
    case .customOverrides:
      return "slider.horizontal.3"
    case .folder:
      return "folder"
    }
  }
}

nonisolated enum EngineBridgeError: Error, LocalizedError, Equatable, Sendable {
  case engineUnavailable
  case bridgeCallFailed(operation: String, message: String)

  var errorDescription: String? {
    switch self {
    case .engineUnavailable:
      return "Xello engine instance is not initialized."
    case .bridgeCallFailed(let operation, let message):
      return message.isEmpty ? "\(operation) failed." : message
    }
  }
}
