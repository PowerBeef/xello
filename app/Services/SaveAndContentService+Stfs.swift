// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

/// Read-only STFS header validation (`CON `, `PIRS`, `LIVE`, `volume_type == 0` at `0x3A9`,
/// `descriptor_size == 0x24` at `0x379`) and atomic content installation routed by exact hex
/// `contentType` directory (`[P1-APP-07]`).
nonisolated extension SaveAndContentService {
  private static let stfsProbeByteCount = 0x520
  private static let stfsMinHeaderBytes = 0x3AD
  private static let stfsContentTypeOffset = 0x344
  private static let stfsTitleIDOffset = 0x360
  private static let stfsDescriptorSizeOffset = 0x379
  private static let stfsExpectedDescriptorSize: UInt8 = 0x24
  private static let stfsVolumeTypeOffset = 0x3A9
  private static let stfsDisplayNameOffset = 0x411
  private static let stfsDisplayNameByteLen = 0x80

  /// Read-only STFS (`CON `, `PIRS`, `LIVE`) header validation & metadata probe.
  /// Strictly rejects SVOD/GOD containers (`volume_type != 0` at `0x3A9`) and invalid volume
  /// descriptors (`descriptor_size != 0x24` at `0x379`), matching `xello::vfs::StfsContainerDevice`.
  static func inspectStfsHeader(at url: URL) throws -> StfsHeaderInspection {
    let fileName = url.lastPathComponent
    guard Self.isRegularNonSymlinkFile(at: url),
      let handle = try? FileHandle(forReadingFrom: url)
    else {
      throw SaveAndContentError.sourceNotReadable(fileName)
    }
    defer { try? handle.close() }

    guard let raw = try? handle.read(upToCount: Self.stfsProbeByteCount),
      raw.count >= Self.stfsMinHeaderBytes
    else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }
    let bytes = [UInt8](raw)
    guard let magic = Self.parseMagic(bytes) else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }

    let volumeType = Self.readBE32(bytes, at: Self.stfsVolumeTypeOffset)
    guard volumeType == 0 else {
      throw SaveAndContentError.unsupportedSvodPackage(fileName)
    }
    guard bytes[Self.stfsDescriptorSizeOffset] == Self.stfsExpectedDescriptorSize else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }

    let contentType = Self.readBE32(bytes, at: Self.stfsContentTypeOffset)
    guard contentType != 0 else {
      throw SaveAndContentError.invalidStfsHeader(fileName)
    }
    let titleID = Self.readBE32(bytes, at: Self.stfsTitleIDOffset)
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

  /// Verifies STFS magic, volume type, descriptor size, and TitleID match, then copies the package
  /// atomically into `content/0000000000000000/<TitleID>/<contentTypeHex>/` without modifying the
  /// source folder (`[P1-APP-07]`).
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
    guard inspection.titleID != 0, inspection.titleIDHex == normalized else {
      throw SaveAndContentError.titleIDMismatch(
        packageTitleID: inspection.titleIDHex,
        expectedTitleID: normalized
      )
    }

    let contentTypeHex: String
    let kind: InstalledContentKind
    if let kindOverride, kindOverride != .other {
      kind = kindOverride
      contentTypeHex = kindOverride.rawValue
    } else {
      contentTypeHex = inspection.contentTypeHex
      kind = inspection.inferredKind
    }

    let destDir = try Self.installedContentDirectoryURL(
      titleIDHex: normalized,
      contentTypeHex: contentTypeHex,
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
      contentTypeHex: contentTypeHex,
      magicTag: inspection.magic.shortTag,
      sizeBytes: sizeBytes,
      path: finalURL
    )
  }

  static func countDiscEmbeddedDlcReadOnly(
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
          .appendingPathComponent(Self.commonProfileFolder, isDirectory: true)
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

  private static func isRegularNonSymlinkFile(at url: URL) -> Bool {
    let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
    return vals?.isRegularFile == true && vals?.isSymbolicLink != true
  }

  private static func sanitizePackageFileName(_ rawName: String) throws -> String {
    guard !rawName.isEmpty, rawName != ".", rawName != "..", !rawName.contains("/"),
      !rawName.contains("\0")
    else {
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
    guard bytes.count >= Self.stfsDisplayNameOffset + 2 else { return nil }
    let limit = min(bytes.count, Self.stfsDisplayNameOffset + Self.stfsDisplayNameByteLen)
    var codeUnits: [UInt16] = []
    var idx = Self.stfsDisplayNameOffset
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
