// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated private struct DirectoryFileStats {
  let fileCount: Int
  let totalBytes: UInt64
  let lastModified: Date?
}

/// Manages per-title save data backups and STFS DLC / Title Update (`00000002` / `000B0000`)
/// packages strictly under Application Support — never mutating read-only user game folders.
nonisolated enum SaveAndContentService {
  private static let commonProfileFolder = "0000000000000000"
  private static let savedGameContentType = "00000001"
  private static let stfsProbeByteCount = 0x520
  private static let stfsContentTypeOffset = 0x344
  private static let stfsTitleIDOffset = 0x360
  private static let stfsDisplayNameOffset = 0x411
  private static let stfsDisplayNameByteLen = 0x80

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

  static func saveDirectoryURL(
    titleIDHex: String,
    savesRoot: URL = XelloStoragePaths.savesDirectory
  ) throws -> URL {
    let normalized = try Self.validateTitleIDHex(titleIDHex)
    return savesRoot.appendingPathComponent(normalized, isDirectory: true)
  }

  static func installedContentDirectoryURL(
    titleIDHex: String,
    kind: InstalledContentKind,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> URL {
    let normalized = try Self.validateTitleIDHex(titleIDHex)
    return
      contentRoot
      .appendingPathComponent(commonProfileFolder, isDirectory: true)
      .appendingPathComponent(normalized, isDirectory: true)
      .appendingPathComponent(kind.rawValue, isDirectory: true)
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
      let primaryDir = try? Self.saveDirectoryURL(titleIDHex: normalized, savesRoot: savesRoot)
    else {
      let fallbackDir = savesRoot.appendingPathComponent("00000000", isDirectory: true)
      return TitleSaveDataSummary(
        titleIDHex: "00000000",
        saveDirectory: fallbackDir,
        xamSaveDirectories: [],
        fileCount: 0,
        totalBytes: 0,
        lastModified: nil
      )
    }
    let xamDirs = Self.discoverXamSaveDirectories(titleIDHex: normalized, contentRoot: contentRoot)
    let allDirs = [primaryDir] + xamDirs

    var fileCount = 0
    var totalBytes: UInt64 = 0
    var latestModified: Date?
    for dir in allDirs {
      let stats = Self.directoryFileStats(at: dir)
      fileCount += stats.fileCount
      totalBytes += stats.totalBytes
      if let mod = stats.lastModified {
        latestModified = latestModified.map { max($0, mod) } ?? mod
      }
    }

    return TitleSaveDataSummary(
      titleIDHex: normalized,
      saveDirectory: primaryDir,
      xamSaveDirectories: xamDirs,
      fileCount: fileCount,
      totalBytes: totalBytes,
      lastModified: latestModified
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

  /// Read-only STFS (`CON `, `PIRS`, `LIVE`) header validation & metadata probe.
  static func inspectStfsHeader(at url: URL) throws -> StfsHeaderInspection {
    let fileName = url.lastPathComponent
    guard Self.isRegularNonSymlinkFile(at: url),
      let handle = try? FileHandle(forReadingFrom: url)
    else {
      throw SaveAndContentError.sourceNotReadable(fileName)
    }
    defer { try? handle.close() }

    guard let raw = try? handle.read(upToCount: stfsProbeByteCount),
      raw.count >= stfsTitleIDOffset + 4
    else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }
    let bytes = [UInt8](raw)
    guard let magic = Self.parseMagic(bytes) else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }

    let contentType = Self.readBE32(bytes, at: stfsContentTypeOffset)
    let titleID = Self.readBE32(bytes, at: stfsTitleIDOffset)
    let displayName = Self.readUtf16BEDisplayName(bytes) ?? fileName
    return StfsHeaderInspection(
      magic: magic,
      contentType: contentType,
      titleID: titleID,
      displayName: displayName
    )
  }

  @concurrent
  static func installStfsPackageAsync(
    from sourceURL: URL,
    titleIDHex: String,
    kindOverride: InstalledContentKind? = nil,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) async throws -> InstalledContentPackage {
    try Self.installStfsPackage(
      from: sourceURL,
      titleIDHex: titleIDHex,
      kindOverride: kindOverride,
      contentRoot: contentRoot
    )
  }

  /// Safely verifies STFS magic header and copies the package atomically into Application Support
  /// (`content/0000000000000000/<TitleID>/<00000002|000B0000>/`), never modifying the source folder.
  static func installStfsPackage(
    from sourceURL: URL,
    titleIDHex: String,
    kindOverride: InstalledContentKind? = nil,
    contentRoot: URL = XelloStoragePaths.contentDirectory
  ) throws -> InstalledContentPackage {
    let normalized = try Self.validateTitleIDHex(titleIDHex)
    let sanitizedName = try Self.sanitizePackageFileName(sourceURL.lastPathComponent)
    guard Self.isRegularNonSymlinkFile(at: sourceURL) else {
      throw SaveAndContentError.sourceNotReadable(sanitizedName)
    }

    let inspection = try Self.inspectStfsHeader(at: sourceURL)
    let kind = kindOverride ?? inspection.inferredKind
    let destDir = try Self.installedContentDirectoryURL(
      titleIDHex: normalized,
      kind: kind,
      contentRoot: contentRoot
    )
    let finalURL = try Self.stageAndCommitStfsCopy(
      from: sourceURL,
      sanitizedName: sanitizedName,
      destDir: destDir
    )
    let attrs = try? FileManager.default.attributesOfItem(atPath: finalURL.path)
    let sizeBytes = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
    return InstalledContentPackage(
      fileName: finalURL.lastPathComponent,
      displayName: inspection.displayName,
      kind: kind,
      magicTag: inspection.magic.shortTag,
      sizeBytes: sizeBytes,
      path: finalURL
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
    let existingSources = ([summary.saveDirectory] + summary.xamSaveDirectories).filter {
      fm.fileExists(atPath: $0.path)
    }
    guard !existingSources.isEmpty else {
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
      primarySaveDirectory: summary.saveDirectory,
      existingSources: existingSources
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
  private static func emptyContentSummary(contentRoot: URL) -> TitleContentSummary {
    let base =
      contentRoot
      .appendingPathComponent(commonProfileFolder, isDirectory: true)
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

  private static func isRegularNonSymlinkFile(at url: URL) -> Bool {
    let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
    return vals?.isRegularFile == true && vals?.isSymbolicLink != true
  }

  private static func sanitizePackageFileName(_ rawName: String) throws -> String {
    guard !rawName.isEmpty, rawName != ".", rawName != "..", !rawName.contains("/"), !rawName.contains("\0") else {
      throw SaveAndContentError.installFailed("Invalid package filename.")
    }
    return rawName
  }

  private static func stageAndCommitStfsCopy(
    from sourceURL: URL,
    sanitizedName: String,
    destDir: URL
  ) throws -> URL {
    let fm = FileManager.default
    do {
      try fm.createDirectory(at: destDir, withIntermediateDirectories: true)
    } catch {
      throw SaveAndContentError.installFailed(error.localizedDescription)
    }
    let finalURL = destDir.appendingPathComponent(sanitizedName, isDirectory: false)
    let canonicalDest = destDir.standardizedFileURL.path
    let destPrefix = canonicalDest.hasSuffix("/") ? canonicalDest : canonicalDest + "/"
    guard finalURL.standardizedFileURL.path.hasPrefix(destPrefix) else {
      throw SaveAndContentError.installFailed("Destination path escaped content directory.")
    }
    let tempURL = destDir.appendingPathComponent(".\(sanitizedName).tmp.\(UUID().uuidString)")
    defer { try? fm.removeItem(at: tempURL) }
    do {
      try fm.copyItem(at: sourceURL, to: tempURL)
      if fm.fileExists(atPath: finalURL.path) {
        _ = try fm.replaceItemAt(finalURL, withItemAt: tempURL)
      } else {
        try fm.moveItem(at: tempURL, to: finalURL)
      }
      return finalURL
    } catch {
      throw SaveAndContentError.installFailed(error.localizedDescription)
    }
  }

  private static func prepareArchiveSource(
    normalizedTitleID: String,
    primarySaveDirectory: URL,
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
        let label =
          idx == 0 && src == primarySaveDirectory
          ? "saves_\(normalizedTitleID)"
          : "xam_\(idx)_\(normalizedTitleID)"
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
        .appendingPathComponent(savedGameContentType, isDirectory: true)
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
      magicTag: "DIR",
      sizeBytes: XelloStoragePaths.directorySizeBytes(at: entry),
      path: entry
    )
  }

  private static func countDiscEmbeddedDlcReadOnly(
    discPaths: [String],
    titleIDHex: String
  ) -> Int {
    let fm = FileManager.default
    var count = 0
    for path in discPaths {
      var isDir: ObjCBool = false
      guard fm.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue else { continue }
      let discURL = URL(fileURLWithPath: path, isDirectory: true)
      for contentFolderName in ["Content", "content"] {
        let candidate =
          discURL
          .appendingPathComponent(contentFolderName, isDirectory: true)
          .appendingPathComponent(commonProfileFolder, isDirectory: true)
          .appendingPathComponent(titleIDHex, isDirectory: true)
          .appendingPathComponent(InstalledContentKind.dlc.rawValue, isDirectory: true)
        var subIsDir: ObjCBool = false
        guard fm.fileExists(atPath: candidate.path, isDirectory: &subIsDir), subIsDir.boolValue
        else { continue }
        if let items = try? fm.contentsOfDirectory(
          at: candidate,
          includingPropertiesForKeys: [.isRegularFileKey],
          options: [.skipsHiddenFiles]
        ) {
          for item in items where (try? Self.inspectStfsHeader(at: item)) != nil {
            count += 1
          }
        }
        break
      }
    }
    return count
  }

  private static func parseMagic(_ bytes: [UInt8]) -> StfsMagicKind? {
    guard bytes.count >= 4 else { return nil }
    switch (bytes[0], bytes[1], bytes[2], bytes[3]) {
    case (0x43, 0x4F, 0x4E, 0x20): return .con
    case (0x50, 0x49, 0x52, 0x53): return .pirs
    case (0x4C, 0x49, 0x56, 0x45): return .live
    default: return nil
    }
  }

  private static func readBE32(_ bytes: [UInt8], at offset: Int) -> UInt32 {
    (UInt32(bytes[offset]) << 24)
      | (UInt32(bytes[offset + 1]) << 16)
      | (UInt32(bytes[offset + 2]) << 8)
      | UInt32(bytes[offset + 3])
  }

  private static func readUtf16BEDisplayName(_ bytes: [UInt8]) -> String? {
    guard bytes.count >= stfsDisplayNameOffset + 2 else { return nil }
    let limit = min(bytes.count, stfsDisplayNameOffset + stfsDisplayNameByteLen)
    var codeUnits: [UInt16] = []
    var idx = stfsDisplayNameOffset
    while idx + 1 < limit {
      let unit = (UInt16(bytes[idx]) << 8) | UInt16(bytes[idx + 1])
      if unit == 0 { break }
      codeUnits.append(unit)
      idx += 2
    }
    guard !codeUnits.isEmpty else { return nil }
    let decoded = String(decoding: codeUnits, as: UTF16.self)
      .trimmingCharacters(in: .whitespacesAndNewlines)
    return decoded.isEmpty ? nil : decoded
  }
}
