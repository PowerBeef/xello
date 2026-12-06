// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct TitleSaveDataSummary: Equatable, Sendable {
  let titleIDHex: String
  /// Canonical XAM save path (`content/<XUID>/<TitleID>/00000001/`).
  let saveDirectory: URL
  let xamSaveDirectories: [URL]
  /// Optional legacy `saves/<TitleID>/` folder read strictly for export compatibility if pre-existing.
  let legacySaveDirectory: URL?
  let fileCount: Int
  let totalBytes: UInt64
  let formattedSize: String
  let lastModified: Date?

  init(
    titleIDHex: String,
    saveDirectory: URL,
    xamSaveDirectories: [URL],
    legacySaveDirectory: URL? = nil,
    fileCount: Int,
    totalBytes: UInt64,
    lastModified: Date?
  ) {
    self.titleIDHex = titleIDHex
    self.saveDirectory = saveDirectory
    self.xamSaveDirectories = xamSaveDirectories
    self.legacySaveDirectory = legacySaveDirectory
    self.fileCount = fileCount
    self.totalBytes = totalBytes
    self.formattedSize = ByteCountFormatter.string(
      fromByteCount: Int64(clamping: totalBytes),
      countStyle: .file
    )
    self.lastModified = lastModified
  }

  var hasSaveData: Bool { fileCount > 0 }

  /// Always prefers real XAM `content/<XUID>/<TitleID>/00000001/` directories over any legacy folder.
  var preferredRevealURL: URL {
    let fm = FileManager.default
    if let existingXam = xamSaveDirectories.first(where: { fm.fileExists(atPath: $0.path) }) {
      return existingXam
    }
    return saveDirectory
  }
}

nonisolated enum InstalledContentKind: String, CaseIterable, Equatable, Hashable, Sendable {
  case dlc = "00000002"
  case titleUpdate = "000B0000"
  case other = "other"

  var displayLabel: String {
    switch self {
    case .dlc:
      return "DLC"
    case .titleUpdate:
      return "Title Update"
    case .other:
      return "STFS Content"
    }
  }
}

nonisolated enum StfsMagicKind: String, Equatable, Hashable, Sendable {
  case con = "CON "
  case pirs = "PIRS"
  case live = "LIVE"

  var shortTag: String {
    rawValue.trimmingCharacters(in: .whitespaces)
  }
}

nonisolated struct StfsHeaderInspection: Equatable, Sendable {
  let magic: StfsMagicKind
  let contentType: UInt32
  let titleID: UInt32
  let displayName: String

  var titleIDHex: String {
    String(format: "%08X", titleID)
  }

  var contentTypeHex: String {
    String(format: "%08X", contentType)
  }

  var inferredKind: InstalledContentKind {
    switch contentType {
    case 0x000B_0000:
      return .titleUpdate
    case 0x0000_0002:
      return .dlc
    default:
      return .other
    }
  }
}

nonisolated struct InstalledContentPackage: Identifiable, Equatable, Hashable, Sendable {
  var id: String { path.path }
  let fileName: String
  let displayName: String
  let kind: InstalledContentKind
  let contentTypeHex: String
  let magicTag: String
  let sizeBytes: UInt64
  let formattedSize: String
  let path: URL

  init(
    fileName: String,
    displayName: String,
    kind: InstalledContentKind,
    contentTypeHex: String? = nil,
    magicTag: String,
    sizeBytes: UInt64,
    path: URL
  ) {
    self.fileName = fileName
    self.displayName = displayName
    self.kind = kind
    self.contentTypeHex = (contentTypeHex ?? kind.rawValue).uppercased()
    self.magicTag = magicTag
    self.sizeBytes = sizeBytes
    self.formattedSize = ByteCountFormatter.string(
      fromByteCount: Int64(clamping: sizeBytes),
      countStyle: .file
    )
    self.path = path
  }
}

nonisolated struct TitleContentSummary: Equatable, Sendable {
  let titleIDHex: String
  let dlcDirectory: URL
  let titleUpdatesDirectory: URL
  let dlcPackages: [InstalledContentPackage]
  let titleUpdatePackages: [InstalledContentPackage]
  let discEmbeddedDlcCount: Int

  var totalInstalledCount: Int {
    dlcPackages.count + titleUpdatePackages.count
  }
}

nonisolated enum SaveAndContentError: Error, LocalizedError, Equatable, Sendable {
  case invalidTitleID
  case invalidContentType(String)
  case noSaveDataToExport
  case sourceNotReadable(String)
  case invalidStfsHeader(String)
  case unsupportedSvodPackage(String)
  case titleIDMismatch(packageTitleID: String, expectedTitleID: String)
  case exportFailed(String)
  case installFailed(String)

  var errorDescription: String? {
    switch self {
    case .invalidTitleID:
      return "Title ID is missing or invalid."
    case .invalidContentType(let hex):
      return "Invalid Xbox 360 content type '\(hex)'."
    case .noSaveDataToExport:
      return "No save files exist for this title yet."
    case .sourceNotReadable(let name):
      return "Could not read '\(name)'. Verify the file exists and is readable."
    case .invalidStfsHeader(let name):
      return "'\(name)' is not a valid Xbox 360 STFS package (expected CON, PIRS, or LIVE STFS header)."
    case .unsupportedSvodPackage(let name):
      return "'\(name)' is an SVOD/GOD container, not an installable STFS DLC or Title Update package."
    case .titleIDMismatch(let packageTitleID, let expectedTitleID):
      return "Package Title ID '\(packageTitleID)' does not match selected title '\(expectedTitleID)'."
    case .exportFailed(let detail):
      return "Save backup export failed: \(detail)"
    case .installFailed(let detail):
      return "Content installation failed: \(detail)"
    }
  }
}
