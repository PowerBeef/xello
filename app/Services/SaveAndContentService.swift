// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated private struct DirectoryFileStats {
  let fileCount: Int
  let totalBytes: UInt64
  let lastModified: Date?
}

/// Manages per-title save data (`content/<XUID>/<TitleID>/00000001/`) backups and STFS DLC /
/// Title Update (`content/0000000000000000/<TitleID>/<contentTypeHex>/`) packages strictly under
/// Application Support — never mutating read-only user game folders (`[P1-APP-07]`).
nonisolated enum SaveAndContentService {
  static let commonProfileFolder = "0000000000000000"
  static let defaultOfflineProfileXuid = "0009000000000001"
  static let savedGameContentType = "00000001"

  static func validateTitleIDHex(_ raw: String) throws -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    guard trimmed.count == 8,
      trimmed != "00000000",
      trimmed.allSatisfy({ $0.isASCII && $0.isHexDigit })
    else {
      throw SaveAndContentError.invalidTitleID
    }
    return trimmed
  }

  static func validateContentTypeHex(_ raw: String) throws -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    guard trimmed.count == 8,
      trimmed != "00000000",
      trimmed.allSatisfy({ $0.isASCII && $0.isHexDigit })
    else {
      throw SaveAndContentError.invalidContentType(raw)
    }
    return trimmed
  }

  /// Canonical XAM save directory: `<contentRoot>/<XUID>/<TitleID>/00000001/`.
  static func canonicalSaveDirectoryURL(
    titleIDHex: String,
    xuidHex: String = defaultOfflineProfileXuid,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> URL {
    let normalizedTitle = try Self.validateTitleIDHex(titleIDHex)
    let normalizedXuid = xuidHex.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    let validXuid =
      normalizedXuid.count == 16 && normalizedXuid.allSatisfy { $0.isASCII && $0.isHexDigit }
      ? normalizedXuid
      : Self.defaultOfflineProfileXuid
    return
      contentRoot
      .appendingPathComponent(validXuid, isDirectory: true)
      .appendingPathComponent(normalizedTitle, isDirectory: true)
      .appendingPathComponent(Self.savedGameContentType, isDirectory: true)
  }

  /// Canonical save directory URL unified on `content/<XUID>/<TitleID>/00000001/` (`[P1-APP-07]`).
  static func saveDirectoryURL(
    titleIDHex: String,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> URL {
    try Self.canonicalSaveDirectoryURL(titleIDHex: titleIDHex, contentRoot: contentRoot)
  }

  static func installedContentDirectoryURL(
    titleIDHex: String,
    contentTypeHex: String,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> URL {
    let normalizedTitle = try Self.validateTitleIDHex(titleIDHex)
    let normalizedType = try Self.validateContentTypeHex(contentTypeHex)
    return
      contentRoot
      .appendingPathComponent(Self.commonProfileFolder, isDirectory: true)
      .appendingPathComponent(normalizedTitle, isDirectory: true)
      .appendingPathComponent(normalizedType, isDirectory: true)
  }

  static func installedContentDirectoryURL(
    titleIDHex: String,
    kind: InstalledContentKind,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> URL {
    let typeHex = kind == .other ? InstalledContentKind.dlc.rawValue : kind.rawValue
    return try Self.installedContentDirectoryURL(
      titleIDHex: titleIDHex,
      contentTypeHex: typeHex,
      contentRoot: contentRoot
    )
  }

  @concurrent
  static func inspectSaveDataAsync(
    titleIDHex: String,
    savesRoot: URL = XelloStoragePaths.savesDirectory,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) async -> TitleSaveDataSummary {
    Self.inspectSaveData(titleIDHex: titleIDHex, savesRoot: savesRoot, contentRoot: contentRoot)
  }

  static func inspectSaveData(
    titleIDHex: String,
    savesRoot: URL = XelloStoragePaths.savesDirectory,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) -> TitleSaveDataSummary {
    guard let normalized = try? Self.validateTitleIDHex(titleIDHex),
      let defaultCanonicalDir = try? Self.canonicalSaveDirectoryURL(
        titleIDHex: normalized,
        contentRoot: contentRoot
      )
    else {
      return Self.emptySaveSummary(contentRoot: contentRoot)
    }

    let xamDirs = Self.discoverXamSaveDirectories(titleIDHex: normalized, contentRoot: contentRoot)
    let legacyDir = Self.existingDirectoryOrNil(
      savesRoot.appendingPathComponent(normalized, isDirectory: true)
    )
    let aggregated = Self.aggregateSaveStats(xamDirs: xamDirs, legacyDir: legacyDir)
    let primaryCanonicalDir = aggregated.firstPopulatedXamDir ?? xamDirs.first ?? defaultCanonicalDir
    return TitleSaveDataSummary(
      titleIDHex: normalized,
      saveDirectory: primaryCanonicalDir,
      xamSaveDirectories: xamDirs,
      legacySaveDirectory: legacyDir,
      fileCount: aggregated.fileCount,
      totalBytes: aggregated.totalBytes,
      lastModified: aggregated.lastModified
    )
  }

  private static func emptySaveSummary(contentRoot: URL) -> TitleSaveDataSummary {
    let fallbackDir =
      contentRoot
      .appendingPathComponent(Self.defaultOfflineProfileXuid, isDirectory: true)
      .appendingPathComponent("00000000", isDirectory: true)
      .appendingPathComponent(Self.savedGameContentType, isDirectory: true)
    return TitleSaveDataSummary(
      titleIDHex: "00000000",
      saveDirectory: fallbackDir,
      xamSaveDirectories: [],
      legacySaveDirectory: nil,
      fileCount: 0,
      totalBytes: 0,
      lastModified: nil
    )
  }

  private struct AggregatedSaveStats {
    let fileCount: Int
    let totalBytes: UInt64
    let lastModified: Date?
    let firstPopulatedXamDir: URL?
  }

  private static func aggregateSaveStats(
    xamDirs: [URL],
    legacyDir: URL?
  ) -> AggregatedSaveStats {
    var fileCount = 0
    var totalBytes: UInt64 = 0
    var latestModified: Date?
    var firstPopulatedXamDir: URL?

    for dir in xamDirs {
      let stats = Self.directoryFileStats(at: dir)
      if stats.fileCount > 0 && firstPopulatedXamDir == nil {
        firstPopulatedXamDir = dir
      }
      fileCount += stats.fileCount
      totalBytes += stats.totalBytes
      if let mod = stats.lastModified {
        latestModified = latestModified.map { max($0, mod) } ?? mod
      }
    }
    if let legacyDir {
      let stats = Self.directoryFileStats(at: legacyDir)
      fileCount += stats.fileCount
      totalBytes += stats.totalBytes
      if let mod = stats.lastModified {
        latestModified = latestModified.map { max($0, mod) } ?? mod
      }
    }
    return AggregatedSaveStats(
      fileCount: fileCount,
      totalBytes: totalBytes,
      lastModified: latestModified,
      firstPopulatedXamDir: firstPopulatedXamDir
    )
  }

  @concurrent
  static func inspectInstalledContentAsync(
    titleIDHex: String,
    discPaths: [String] = [],
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) async -> TitleContentSummary {
    Self.inspectInstalledContent(
      titleIDHex: titleIDHex,
      discPaths: discPaths,
      contentRoot: contentRoot
    )
  }

  static func inspectInstalledContent(
    titleIDHex: String,
    discPaths: [String] = [],
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) -> TitleContentSummary {
    guard let normalized = try? Self.validateTitleIDHex(titleIDHex),
      let dlcDir = try? Self.installedContentDirectoryURL(
        titleIDHex: normalized,
        kind: .dlc,
        contentRoot: contentRoot
      ),
      let tuDir = try? Self.installedContentDirectoryURL(
        titleIDHex: normalized,
        kind: .titleUpdate,
        contentRoot: contentRoot
      )
    else {
      return Self.emptyContentSummary(contentRoot: contentRoot)
    }
    return TitleContentSummary(
      titleIDHex: normalized,
      dlcDirectory: dlcDir,
      titleUpdatesDirectory: tuDir,
      dlcPackages: Self.scanInstalledDirectory(dlcDir, kind: .dlc),
      titleUpdatePackages: Self.scanInstalledDirectory(tuDir, kind: .titleUpdate),
      discEmbeddedDlcCount: Self.countDiscEmbeddedDlcReadOnly(
        discPaths: discPaths,
        titleIDHex: normalized
      )
    )
  }

  @concurrent
  static func exportSaveBackupAsync(
    summary: TitleSaveDataSummary,
    to destinationZipURL: URL
  ) async throws {
    try Self.exportSaveBackup(summary: summary, to: destinationZipURL)
  }

  /// Atomically exports per-title save data to a `.zip` archive using `/usr/bin/ditto` without
  /// touching read-only game folders or mutating original saves.
  static func exportSaveBackup(
    summary: TitleSaveDataSummary,
    to destinationZipURL: URL
  ) throws {
    let normalizedTitleID = try Self.validateTitleIDHex(summary.titleIDHex)
    guard summary.hasSaveData else {
      throw SaveAndContentError.noSaveDataToExport
    }
    let fm = FileManager.default
    var candidateSources: [URL] = []
    var seenPaths = Set<String>()
    let ordered =
      summary.xamSaveDirectories
      + [summary.saveDirectory]
      + (summary.legacySaveDirectory.map { [$0] } ?? [])
    for url in ordered where fm.fileExists(atPath: url.path) {
      let key = url.standardizedFileURL.path
      if seenPaths.insert(key).inserted {
        candidateSources.append(url)
      }
    }
    guard !candidateSources.isEmpty else {
      throw SaveAndContentError.noSaveDataToExport
    }

    let parentDir = destinationZipURL.deletingLastPathComponent()
    try? fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
    let tempZip = parentDir.appendingPathComponent(
      ".\(destinationZipURL.lastPathComponent).tmp.\(UUID().uuidString).zip"
    )
    defer { try? fm.removeItem(at: tempZip) }

    let (archiveSource, stagingRoot) = try Self.prepareArchiveSource(
      normalizedTitleID: normalizedTitleID,
      legacySaveDirectory: summary.legacySaveDirectory,
      existingSources: candidateSources
    )
    defer {
      if let stagingRoot {
        try? fm.removeItem(at: stagingRoot)
      }
    }

    try Self.runDittoZip(sourceDir: archiveSource, destinationZip: tempZip)
    do {
      if fm.fileExists(atPath: destinationZipURL.path) {
        _ = try fm.replaceItemAt(destinationZipURL, withItemAt: tempZip)
      } else {
        try fm.moveItem(at: tempZip, to: destinationZipURL)
      }
    } catch {
      throw SaveAndContentError.exportFailed(error.localizedDescription)
    }
  }
}

nonisolated extension SaveAndContentService {
  private static func existingDirectoryOrNil(_ url: URL) -> URL? {
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue
    else {
      return nil
    }
    return url
  }

  private static func emptyContentSummary(contentRoot: URL) -> TitleContentSummary {
    let base =
      contentRoot
      .appendingPathComponent(Self.commonProfileFolder, isDirectory: true)
      .appendingPathComponent("00000000", isDirectory: true)
    return TitleContentSummary(
      titleIDHex: "00000000",
      dlcDirectory: base.appendingPathComponent(InstalledContentKind.dlc.rawValue, isDirectory: true),
      titleUpdatesDirectory: base.appendingPathComponent(
        InstalledContentKind.titleUpdate.rawValue,
        isDirectory: true
      ),
      dlcPackages: [],
      titleUpdatePackages: [],
      discEmbeddedDlcCount: 0
    )
  }

  private static func prepareArchiveSource(
    normalizedTitleID: String,
    legacySaveDirectory: URL?,
    existingSources: [URL]
  ) throws -> (source: URL, stagingRoot: URL?) {
    if existingSources.count == 1, let onlySource = existingSources.first {
      return (onlySource, nil)
    }
    let fm = FileManager.default
    let stage = fm.temporaryDirectory.appendingPathComponent(
      "xello-save-export-\(normalizedTitleID)-\(UUID().uuidString)",
      isDirectory: true
    )
    do {
      try fm.createDirectory(at: stage, withIntermediateDirectories: true)
      for (idx, src) in existingSources.enumerated() {
        let isLegacy = legacySaveDirectory?.standardizedFileURL == src.standardizedFileURL
        let label = isLegacy ? "legacy_saves_\(normalizedTitleID)" : "xam_\(idx)_\(normalizedTitleID)"
        try fm.copyItem(at: src, to: stage.appendingPathComponent(label, isDirectory: true))
      }
      return (stage, stage)
    } catch {
      try? fm.removeItem(at: stage)
      throw SaveAndContentError.exportFailed(error.localizedDescription)
    }
  }

  private static func runDittoZip(sourceDir: URL, destinationZip: URL) throws {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
    process.arguments = [
      "-c", "-k", "--sequesterRsrc", "--keepParent", sourceDir.path, destinationZip.path,
    ]
    let stderrPipe = Pipe()
    process.standardError = stderrPipe
    do {
      try process.run()
      process.waitUntilExit()
    } catch {
      throw SaveAndContentError.exportFailed(error.localizedDescription)
    }
    guard process.terminationStatus == 0 else {
      let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
      let errText =
        String(data: errData, encoding: .utf8)?
        .trimmingCharacters(in: .whitespacesAndNewlines) ?? "ditto exit \(process.terminationStatus)"
      throw SaveAndContentError.exportFailed(errText)
    }
  }

  private static func discoverXamSaveDirectories(titleIDHex: String, contentRoot: URL) -> [URL] {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: contentRoot.path, isDirectory: &isDir), isDir.boolValue,
      let profileDirs = try? fm.contentsOfDirectory(
        at: contentRoot,
        includingPropertiesForKeys: [.isDirectoryKey],
        options: [.skipsHiddenFiles]
      )
    else { return [] }

    var found: [URL] = []
    for profileDir in profileDirs
    where (try? profileDir.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
      let saveDir =
        profileDir
        .appendingPathComponent(titleIDHex, isDirectory: true)
        .appendingPathComponent(Self.savedGameContentType, isDirectory: true)
      var saveIsDir: ObjCBool = false
      if fm.fileExists(atPath: saveDir.path, isDirectory: &saveIsDir), saveIsDir.boolValue {
        found.append(saveDir)
      }
    }
    return found.sorted { $0.path < $1.path }
  }

  private static func directoryFileStats(at dir: URL) -> DirectoryFileStats {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
      return DirectoryFileStats(fileCount: 0, totalBytes: 0, lastModified: nil)
    }
    guard
      let enumerator = fm.enumerator(
        at: dir,
        includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
        options: [.skipsHiddenFiles]
      )
    else {
      return DirectoryFileStats(fileCount: 0, totalBytes: 0, lastModified: nil)
    }
    var count = 0
    var bytes: UInt64 = 0
    var latest: Date?
    for case let fileURL as URL in enumerator {
      let vals = try? fileURL.resourceValues(
        forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
      )
      guard vals?.isRegularFile == true else { continue }
      count += 1
      if let size = vals?.fileSize, size > 0 { bytes += UInt64(size) }
      if let mod = vals?.contentModificationDate {
        latest = latest.map { max($0, mod) } ?? mod
      }
    }
    return DirectoryFileStats(fileCount: count, totalBytes: bytes, lastModified: latest)
  }

  private static func scanInstalledDirectory(
    _ dir: URL,
    kind: InstalledContentKind
  ) -> [InstalledContentPackage] {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
      return []
    }
    guard
      let entries = try? fm.contentsOfDirectory(
        at: dir,
        includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey, .fileSizeKey],
        options: [.skipsHiddenFiles]
      )
    else {
      return []
    }
    var packages = entries.compactMap { Self.makeInstalledPackage(entry: $0, kind: kind) }
    packages.sort { $0.displayName.localizedStandardCompare($1.displayName) == .orderedAscending }
    return packages
  }

  private static func makeInstalledPackage(
    entry: URL,
    kind: InstalledContentKind
  ) -> InstalledContentPackage? {
    let vals = try? entry.resourceValues(
      forKeys: [.isRegularFileKey, .isDirectoryKey, .fileSizeKey]
    )
    let name = entry.lastPathComponent
    if vals?.isRegularFile == true {
      let size = UInt64(max(vals?.fileSize ?? 0, 0))
      let stfs = try? Self.inspectStfsHeader(at: entry)
      return InstalledContentPackage(
        fileName: name,
        displayName: stfs?.displayName ?? name,
        kind: kind,
        contentTypeHex: stfs?.contentTypeHex ?? kind.rawValue,
        magicTag: stfs?.magic.shortTag ?? "FILE",
        sizeBytes: size,
        path: entry
      )
    }
    guard vals?.isDirectory == true else { return nil }
    return InstalledContentPackage(
      fileName: name,
      displayName: name,
      kind: kind,
      contentTypeHex: kind.rawValue,
      magicTag: "DIR",
      sizeBytes: XelloStoragePaths.directorySizeBytes(at: entry),
      path: entry
    )
  }
}
