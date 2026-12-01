// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct LibraryScanResult: Equatable, Sendable {
  let games: [LibraryGameItem]
  let errors: [LibraryScanError]
}

nonisolated enum XMetalStoragePaths {
  static var applicationSupportDirectory: URL {
    let base =
      FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
      ?? URL(fileURLWithPath: NSTemporaryDirectory())
    return base.appendingPathComponent("X-Metal", isDirectory: true)
  }

  static var cachesDirectory: URL {
    let base =
      FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
      ?? URL(fileURLWithPath: NSTemporaryDirectory())
    return base.appendingPathComponent("X-Metal", isDirectory: true)
  }

  static var userProfilesDirectory: URL {
    applicationSupportDirectory.appendingPathComponent("profiles", isDirectory: true)
  }

  static var aotCacheDirectory: URL {
    cachesDirectory.appendingPathComponent("aot", isDirectory: true)
  }

  static var shaderCacheDirectory: URL {
    cachesDirectory.appendingPathComponent("shaders", isDirectory: true)
  }

  static func resolveBundledProfilesDirectory(
    bundle: Bundle = .main,
    environment: [String: String] = ProcessInfo.processInfo.environment
  ) -> String? {
    resolveSubdirectory(
      envKey: "XMETAL_PROFILES_DIR",
      folderName: "profiles",
      bundle: bundle,
      environment: environment
    )
  }

  static func resolveBundledPatchesDirectory(
    bundle: Bundle = .main,
    environment: [String: String] = ProcessInfo.processInfo.environment
  ) -> String? {
    resolveSubdirectory(
      envKey: "XMETAL_PATCHES_DIR",
      folderName: "patches",
      bundle: bundle,
      environment: environment
    )
  }

  static func directorySizeBytes(at url: URL) -> UInt64 {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
      return 0
    }
    guard
      let enumerator = fm.enumerator(
        at: url,
        includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
        options: [.skipsHiddenFiles]
      )
    else {
      return 0
    }
    var total: UInt64 = 0
    for case let fileURL as URL in enumerator {
      let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      if values?.isRegularFile == true, let size = values?.fileSize, size > 0 {
        total += UInt64(size)
      }
    }
    return total
  }

  private static func resolveSubdirectory(
    envKey: String,
    folderName: String,
    bundle: Bundle,
    environment: [String: String]
  ) -> String? {
    let fm = FileManager.default
    let candidates: [String] = [
      environment[envKey] ?? "",
      bundle.resourceURL?.appendingPathComponent(folderName, isDirectory: true).path ?? "",
      URL(fileURLWithPath: fm.currentDirectoryPath)
        .appendingPathComponent(folderName, isDirectory: true).path,
    ]
    for path in candidates where !path.isEmpty {
      var isDir: ObjCBool = false
      if fm.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue {
        return path
      }
    }
    return nil
  }
}

/// Read-only off-main @concurrent library scanner using XMetalBridge's C99 package inspector.
nonisolated struct GameLibraryScanner: Sendable {
  private static let supportedFileExtensions: Set<String> = ["iso", "zar", "xex"]
  private static let maxScanDepth = 4

  private struct CandidateFile {
    let path: String
    let folderPath: String
  }

  private struct InspectedCandidate {
    let path: String
    let sourceFolderPath: String
    let metadata: GamePackageMetadata
    let hasUserOverride: Bool
  }

  @concurrent
  func scanFolders(
    _ folderPaths: [String],
    bundledProfilesDir: String?,
    userProfilesDir: String,
    lastPlayedDates: [String: Date]
  ) async -> LibraryScanResult {
    var candidates: [CandidateFile] = []
    var errors: [LibraryScanError] = []

    for folderPath in folderPaths {
      let collected = Self.collectCandidatesReadOnly(in: folderPath)
      candidates.append(contentsOf: collected.candidates)
      errors.append(contentsOf: collected.errors)
    }

    let inspected = Self.inspectCandidates(
      candidates,
      bundledProfilesDir: bundledProfilesDir,
      userProfilesDir: userProfilesDir
    )
    guard !Task.isCancelled else {
      return LibraryScanResult(games: [], errors: [])
    }

    errors.append(contentsOf: inspected.errors)
    let games = Self.buildGroupedGames(
      from: inspected.grouped,
      lastPlayedDates: lastPlayedDates
    )
    errors.sort {
      $0.fileName.localizedStandardCompare($1.fileName) == .orderedAscending
    }
    return LibraryScanResult(games: games, errors: errors)
  }

  @concurrent
  func inspectSinglePackage(
    at path: String,
    bundledProfilesDir: String?,
    userProfilesDir: String
  ) async -> GamePackageMetadata? {
    XMetalEngineHandle.inspectGamePackage(path: path, profilesDir: userProfilesDir)
      ?? XMetalEngineHandle.inspectGamePackage(path: path, profilesDir: bundledProfilesDir)
  }

  private static func inspectCandidates(
    _ candidates: [CandidateFile],
    bundledProfilesDir: String?,
    userProfilesDir: String
  ) -> (grouped: [String: [InspectedCandidate]], errors: [LibraryScanError]) {
    var grouped: [String: [InspectedCandidate]] = [:]
    var errors: [LibraryScanError] = []

    for candidate in candidates {
      if Task.isCancelled { return ([:], []) }
      let meta =
        XMetalEngineHandle.inspectGamePackage(path: candidate.path, profilesDir: userProfilesDir)
        ?? XMetalEngineHandle.inspectGamePackage(
          path: candidate.path,
          profilesDir: bundledProfilesDir
        )

      guard let meta else {
        let fileURL = URL(fileURLWithPath: candidate.path)
        let detail = Self.describeInspectionFailure(
          fileName: fileURL.lastPathComponent,
          fileExtension: fileURL.pathExtension.lowercased()
        )
        errors.append(
          LibraryScanError(
            id: candidate.path,
            fileName: fileURL.lastPathComponent,
            filePath: candidate.path,
            detail: detail
          )
        )
        continue
      }

      let groupKey = meta.titleID != 0 ? meta.titleIDHex : candidate.path
      let hasUserOverride = Self.userOverrideExists(
        titleID: meta.titleID,
        userProfilesDir: userProfilesDir
      )
      grouped[groupKey, default: []].append(
        InspectedCandidate(
          path: candidate.path,
          sourceFolderPath: candidate.folderPath,
          metadata: meta,
          hasUserOverride: hasUserOverride
        )
      )
    }
    return (grouped, errors)
  }

  private static func buildGroupedGames(
    from grouped: [String: [InspectedCandidate]],
    lastPlayedDates: [String: Date]
  ) -> [LibraryGameItem] {
    var games: [LibraryGameItem] = []
    games.reserveCapacity(grouped.count)

    for (groupKey, entries) in grouped {
      let sortedEntries = entries.sorted { lhs, rhs in
        if lhs.metadata.discNumber != rhs.metadata.discNumber {
          return lhs.metadata.discNumber < rhs.metadata.discNumber
        }
        return lhs.path.localizedStandardCompare(rhs.path) == .orderedAscending
      }
      guard let primary = sortedEntries.first else { continue }
      let discs = sortedEntries.map { entry in
        GameDiscEntry(
          id: entry.path,
          path: entry.path,
          discNumber: entry.metadata.discNumber,
          packageFormat: entry.metadata.packageFormat,
          fileSizeBytes: entry.metadata.fileSizeBytes
        )
      }
      let totalSize = sortedEntries.reduce(UInt64(0)) { $0 + $1.metadata.fileSizeBytes }
      let titleIDHex = primary.metadata.titleIDHex
      let fallbackName = URL(fileURLWithPath: primary.path).deletingPathExtension()
        .lastPathComponent

      games.append(
        LibraryGameItem(
          id: groupKey,
          titleID: primary.metadata.titleID,
          titleIDHex: titleIDHex,
          mediaIDHex: primary.metadata.mediaIDHex,
          titleName: primary.metadata.titleName.isEmpty ? fallbackName : primary.metadata.titleName,
          primaryPath: primary.path,
          packageFormat: primary.metadata.packageFormat,
          engineFamily: primary.metadata.engineFamily,
          defaultEdramMode: primary.metadata.defaultEdramMode,
          hasProfile: sortedEntries.contains { $0.metadata.hasProfile },
          hasUserOverride: sortedEntries.contains { $0.hasUserOverride },
          pdataFunctionCount: primary.metadata.pdataFunctionCount,
          totalSizeBytes: totalSize,
          discs: discs,
          sourceFolderPath: primary.sourceFolderPath,
          lastPlayedDate: lastPlayedDates[titleIDHex] ?? lastPlayedDates[primary.path]
        )
      )
    }

    games.sort { $0.titleName.localizedStandardCompare($1.titleName) == .orderedAscending }
    return games
  }

  private struct WalkState {
    var visitedDirs: Set<String> = []
    var candidates: [CandidateFile] = []
    var errors: [LibraryScanError] = []
  }

  private static func collectCandidatesReadOnly(
    in folderPath: String
  ) -> (candidates: [CandidateFile], errors: [LibraryScanError]) {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: folderPath, isDirectory: &isDir), isDir.boolValue else {
      let folderName = URL(fileURLWithPath: folderPath).lastPathComponent
      let detail =
        "Folder '\(folderName)' could not be read — "
        + "verify the drive is mounted or remove it from Library."
      let scanErr = LibraryScanError(
        id: folderPath,
        fileName: folderName,
        filePath: folderPath,
        detail: detail
      )
      return ([], [scanErr])
    }

    var state = WalkState()
    Self.walkDirectory(
      URL(fileURLWithPath: folderPath),
      rootFolderPath: folderPath,
      depth: 0,
      state: &state
    )
    return (state.candidates, state.errors)
  }

  private static func walkDirectory(
    _ directoryURL: URL,
    rootFolderPath: String,
    depth: Int,
    state: inout WalkState
  ) {
    guard depth <= Self.maxScanDepth else { return }
    let canonicalPath = directoryURL.standardizedFileURL.path
    guard state.visitedDirs.insert(canonicalPath).inserted else { return }

    let fm = FileManager.default
    if depth > 0 {
      let defaultXex = directoryURL.appendingPathComponent("default.xex").path
      if fm.fileExists(atPath: defaultXex) {
        state.candidates.append(CandidateFile(path: canonicalPath, folderPath: rootFolderPath))
        return
      }
    }

    let entries: [URL]
    do {
      entries = try fm.contentsOfDirectory(
        at: directoryURL,
        includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey],
        options: [.skipsHiddenFiles]
      )
    } catch {
      let name = directoryURL.lastPathComponent
      state.errors.append(
        LibraryScanError(
          id: canonicalPath,
          fileName: name,
          filePath: canonicalPath,
          detail: "Unable to list '\(name)': \(error.localizedDescription)"
        )
      )
      return
    }

    for entry in entries {
      let values = try? entry.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
      let entryPath = entry.standardizedFileURL.path
      if values?.isDirectory == true {
        Self.walkDirectory(
          entry,
          rootFolderPath: rootFolderPath,
          depth: depth + 1,
          state: &state
        )
      } else if values?.isRegularFile == true {
        let ext = entry.pathExtension.lowercased()
        let isSupported = Self.supportedFileExtensions.contains(ext)
        let isXContent = ext.isEmpty && Self.hasXContentMagicReadOnly(at: entry)
        if isSupported || isXContent {
          state.candidates.append(CandidateFile(path: entryPath, folderPath: rootFolderPath))
        }
      }
    }
  }

  /// Peeks only the first 4 bytes read-only to detect extensionless STFS / GOD packages.
  private static func hasXContentMagicReadOnly(at url: URL) -> Bool {
    guard let handle = try? FileHandle(forReadingFrom: url) else {
      return false
    }
    defer { try? handle.close() }
    guard let header = try? handle.read(upToCount: 4), header.count == 4 else {
      return false
    }
    let bytes = [UInt8](header)
    return bytes == [0x4C, 0x49, 0x56, 0x45]
      || bytes == [0x50, 0x49, 0x52, 0x53]
      || bytes == [0x43, 0x4F, 0x4E, 0x20]
  }

  private static func userOverrideExists(titleID: UInt32, userProfilesDir: String) -> Bool {
    guard titleID != 0, !userProfilesDir.isEmpty else { return false }
    let hex = String(format: "%08X", titleID)
    let candidate = URL(fileURLWithPath: userProfilesDir)
      .appendingPathComponent("\(hex).toml")
      .path
    return FileManager.default.fileExists(atPath: candidate)
  }

  private static func describeInspectionFailure(fileName: String, fileExtension: String) -> String {
    switch fileExtension {
    case "iso":
      return
        "Invalid GDFX volume descriptor or XEX2 header in \(fileName) — "
        + "verify dump integrity or choose another image."
    case "zar":
      return
        "Unreadable ZArchive container \(fileName) — "
        + "verify archive integrity or re-create the .zar package."
    case "xex":
      return
        "Unsupported or corrupt XEX2 executable \(fileName) — "
        + "verify the binary is a valid Xbox 360 XEX2 file."
    default:
      return
        "Could not parse Xbox 360 package \(fileName) — "
        + "verify container headers are intact."
    }
  }
}
