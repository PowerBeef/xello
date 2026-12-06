// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct LibraryScanResult: Equatable, Sendable {
  let games: [LibraryGameItem]
  let errors: [LibraryScanError]
}

nonisolated struct CacheFootprintSnapshot: Equatable, Sendable {
  let aotBytes: UInt64
  let shaderBytes: UInt64
}

nonisolated enum XelloStoragePaths {
  static var applicationSupportDirectory: URL {
    let base =
      FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
      ?? URL(fileURLWithPath: NSTemporaryDirectory())
    return base.appendingPathComponent("Xello", isDirectory: true)
  }

  static var cachesDirectory: URL {
    let base =
      FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
      ?? URL(fileURLWithPath: NSTemporaryDirectory())
    return base.appendingPathComponent("Xello", isDirectory: true)
  }

  static var userProfilesDirectory: URL {
    applicationSupportDirectory.appendingPathComponent("profiles", isDirectory: true)
  }

  static var userPatchOverridesDirectory: URL {
    applicationSupportDirectory.appendingPathComponent("patch_overrides", isDirectory: true)
  }

  static var savesDirectory: URL {
    applicationSupportDirectory.appendingPathComponent("saves", isDirectory: true)
  }

  static var contentDirectory: URL {
    applicationSupportDirectory.appendingPathComponent("content", isDirectory: true)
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
      envKey: "XELLO_PROFILES_DIR",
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
      envKey: "XELLO_PATCHES_DIR",
      folderName: "patches",
      bundle: bundle,
      environment: environment
    )
  }

  @concurrent
  static func computeCacheFootprints() async -> CacheFootprintSnapshot {
    let aot = directorySizeBytes(at: aotCacheDirectory)
    let shaders = directorySizeBytes(at: shaderCacheDirectory)
    return CacheFootprintSnapshot(aotBytes: aot, shaderBytes: shaders)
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
    // Dev fallback relative to source tree when launched from Xcode DerivedData.
    let devRepoRoot = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()
    let candidates: [String] = [
      environment[envKey] ?? "",
      bundle.resourceURL?.appendingPathComponent(folderName, isDirectory: true).path ?? "",
      URL(fileURLWithPath: fm.currentDirectoryPath)
        .appendingPathComponent(folderName, isDirectory: true).path,
      devRepoRoot.appendingPathComponent(folderName, isDirectory: true).path,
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

/// Read-only off-main @concurrent library scanner using XelloBridge's C99 package inspector.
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
    // Share a single WalkState across all configured folders so overlapping paths or symlinks
    // never emit duplicate candidates or fake multi-disc entries (HIGH-6).
    var walkState = WalkState()
    for folderPath in folderPaths {
      Self.collectCandidatesReadOnly(in: folderPath, state: &walkState)
    }

    let inspected = Self.inspectCandidates(
      walkState.candidates,
      bundledProfilesDir: bundledProfilesDir,
      userProfilesDir: userProfilesDir
    )
    guard !Task.isCancelled else {
      return LibraryScanResult(games: [], errors: [])
    }

    var allErrors = walkState.errors
    allErrors.append(contentsOf: inspected.errors)
    let games = Self.buildGroupedGames(
      from: inspected.grouped,
      lastPlayedDates: lastPlayedDates
    )
    allErrors.sort {
      $0.fileName.localizedStandardCompare($1.fileName) == .orderedAscending
    }
    return LibraryScanResult(games: games, errors: allErrors)
  }

  @concurrent
  func inspectSinglePackage(
    at path: String,
    bundledProfilesDir: String?,
    userProfilesDir: String
  ) async -> GamePackageMetadata? {
    XelloEngineHandle.inspectGamePackage(
      path: path,
      userProfilesDir: userProfilesDir,
      bundledProfilesDir: bundledProfilesDir
    )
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
      // CRIT-4: Single mount with deterministic user -> bundled profile fallback.
      let meta = XelloEngineHandle.inspectGamePackage(
        path: candidate.path,
        userProfilesDir: userProfilesDir,
        bundledProfilesDir: bundledProfilesDir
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
    var visitedCandidateKeys: Set<String> = []
    var candidates: [CandidateFile] = []
    var errors: [LibraryScanError] = []
  }

  private static func canonicalIdentityKey(for url: URL) -> String {
    let resolved = url.resolvingSymlinksInPath().standardizedFileURL
    let values = try? resolved.resourceValues(forKeys: [.fileResourceIdentifierKey])
    if let identifier = values?.fileResourceIdentifier {
      return "inode:\(String(describing: identifier))"
    }
    return "path:\(resolved.path)"
  }

  private static func collectCandidatesReadOnly(in folderPath: String, state: inout WalkState) {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: folderPath, isDirectory: &isDir), isDir.boolValue else {
      let folderName = URL(fileURLWithPath: folderPath).lastPathComponent
      let detail =
        "Folder '\(folderName)' could not be read — "
        + "verify the drive is mounted or remove it from Library."
      state.errors.append(
        LibraryScanError(
          id: folderPath,
          fileName: folderName,
          filePath: folderPath,
          detail: detail
        )
      )
      return
    }

    Self.walkDirectory(
      URL(fileURLWithPath: folderPath),
      rootFolderPath: folderPath,
      depth: 0,
      state: &state
    )
  }

  private static func walkDirectory(
    _ directoryURL: URL,
    rootFolderPath: String,
    depth: Int,
    state: inout WalkState
  ) {
    guard depth <= Self.maxScanDepth else { return }
    let resolvedDir = directoryURL.resolvingSymlinksInPath().standardizedFileURL
    let dirKey = Self.canonicalIdentityKey(for: resolvedDir)
    guard state.visitedDirs.insert(dirKey).inserted else { return }

    let fm = FileManager.default
    let defaultXex = resolvedDir.appendingPathComponent("default.xex").path
    if fm.fileExists(atPath: defaultXex) {
      let candidateKey = Self.canonicalIdentityKey(for: resolvedDir)
      if state.visitedCandidateKeys.insert(candidateKey).inserted {
        state.candidates.append(
          CandidateFile(path: resolvedDir.path, folderPath: rootFolderPath)
        )
      }
      return
    }

    let entries: [URL]
    do {
      entries = try fm.contentsOfDirectory(
        at: resolvedDir,
        includingPropertiesForKeys: [
          .isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey, .fileResourceIdentifierKey,
        ],
        options: [.skipsHiddenFiles]
      )
    } catch {
      let name = resolvedDir.lastPathComponent
      state.errors.append(
        LibraryScanError(
          id: resolvedDir.path,
          fileName: name,
          filePath: resolvedDir.path,
          detail: "Unable to list '\(name)': \(error.localizedDescription)"
        )
      )
      return
    }

    Self.processDirectoryEntries(
      entries,
      rootFolderPath: rootFolderPath,
      depth: depth,
      state: &state
    )
  }

  private static func processDirectoryEntries(
    _ entries: [URL],
    rootFolderPath: String,
    depth: Int,
    state: inout WalkState
  ) {
    for entry in entries {
      let resolvedEntry = entry.resolvingSymlinksInPath().standardizedFileURL
      let values = try? resolvedEntry.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
      if values?.isDirectory == true {
        Self.walkDirectory(
          resolvedEntry,
          rootFolderPath: rootFolderPath,
          depth: depth + 1,
          state: &state
        )
      } else if values?.isRegularFile == true {
        let ext = resolvedEntry.pathExtension.lowercased()
        let isSupported = Self.supportedFileExtensions.contains(ext)
        let isXContent = ext.isEmpty && Self.hasXContentMagicReadOnly(at: resolvedEntry)
        if isSupported || isXContent {
          let candidateKey = Self.canonicalIdentityKey(for: resolvedEntry)
          if state.visitedCandidateKeys.insert(candidateKey).inserted {
            state.candidates.append(
              CandidateFile(path: resolvedEntry.path, folderPath: rootFolderPath)
            )
          }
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
