// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

/// Normalized compatibility tier from bundled `COMPATIBILITY_MATRIX.toml`.
nonisolated enum CompatibilityStatus: String, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
  case playable = "playable"
  case inGame = "in_game"
  case menus = "menus"
  case booting = "booting"
  case none = "none"
  case untested = "untested"

  var id: String { rawValue }

  init(rawMatrixValue: String) {
    switch rawMatrixValue.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "playable":
      self = .playable
    case "in_game":
      self = .inGame
    case "menus":
      self = .menus
    case "booting":
      self = .booting
    case "none":
      self = .none
    default:
      self = .untested
    }
  }

  var displayLabel: String {
    switch self {
    case .playable:
      return "Playable"
    case .inGame:
      return "In-Game"
    case .menus:
      return "Menus"
    case .booting:
      return "Booting"
    case .none:
      return "Nothing"
    case .untested:
      return "Untested"
    }
  }

  /// Sidebar filter order for active compatibility filters.
  static let sidebarFilterCases: [Self] = [.playable, .inGame, .menus, .booting]

  /// `Untested` titles remain clean on the Library cover grid and display explicitly in the Inspector.
  var showsOnLibraryGrid: Bool {
    self != .untested
  }

  var symbolName: String {
    switch self {
    case .playable:
      return "checkmark.circle.fill"
    case .inGame:
      return "play.circle.fill"
    case .menus:
      return "list.bullet.circle.fill"
    case .booting:
      return "bolt.circle"
    case .none:
      return "xmark.circle"
    case .untested:
      return "questionmark.circle"
    }
  }
}

nonisolated struct CompatibilityMatrixEntry: Identifiable, Equatable, Hashable, Sendable {
  var id: String { titleIDHex }
  let titleIDHex: String
  let aliasTitleIDs: [String]
  let name: String
  let engine: String
  let genre: String
  let localAnchor: Bool
  let status: CompatibilityStatus
  let stressors: [String]

  init(
    titleIDHex: String,
    aliasTitleIDs: [String] = [],
    name: String,
    engine: String,
    genre: String,
    localAnchor: Bool,
    status: CompatibilityStatus,
    stressors: [String]
  ) {
    self.titleIDHex = titleIDHex
    self.aliasTitleIDs = aliasTitleIDs
    self.name = name
    self.engine = engine
    self.genre = genre
    self.localAnchor = localAnchor
    self.status = status
    self.stressors = stressors
  }
}

nonisolated struct CompatibilityMatrixSnapshot: Equatable, Sendable {
  let schemaVersion: Int
  let totalTitles: Int
  let targetPlayableCount: Int
  let entriesByTitleID: [String: CompatibilityMatrixEntry]
  let aliasToPrimaryTitleID: [String: String]

  init(
    schemaVersion: Int,
    totalTitles: Int,
    targetPlayableCount: Int,
    entriesByTitleID: [String: CompatibilityMatrixEntry],
    aliasToPrimaryTitleID: [String: String] = [:]
  ) {
    self.schemaVersion = schemaVersion
    self.totalTitles = totalTitles
    self.targetPlayableCount = targetPlayableCount
    self.entriesByTitleID = entriesByTitleID
    self.aliasToPrimaryTitleID = aliasToPrimaryTitleID
  }

  static let empty = Self(
    schemaVersion: 0,
    totalTitles: 0,
    targetPlayableCount: 0,
    entriesByTitleID: [:],
    aliasToPrimaryTitleID: [:]
  )

  func entry(forTitleIDHex titleIDHex: String) -> CompatibilityMatrixEntry? {
    let normalized = titleIDHex.uppercased()
    if let direct = entriesByTitleID[normalized] {
      return direct
    }
    if let primary = aliasToPrimaryTitleID[normalized] {
      return entriesByTitleID[primary]
    }
    return nil
  }

  func status(forTitleIDHex titleIDHex: String) -> CompatibilityStatus {
    entry(forTitleIDHex: titleIDHex)?.status ?? .untested
  }
}

/// Read-only off-main parser for the single-source-of-truth bundled `COMPATIBILITY_MATRIX.toml`.
nonisolated enum CompatibilityMatrixStore {
  static func resolveBundledMatrixURL(
    bundle: Bundle = .main,
    environment: [String: String] = ProcessInfo.processInfo.environment
  ) -> URL? {
    let fm = FileManager.default
    let devRepoRoot = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()

    let candidates: [URL?] = [
      environment["XELLO_COMPATIBILITY_MATRIX"].flatMap {
        $0.isEmpty ? nil : URL(fileURLWithPath: $0)
      },
      bundle.url(forResource: "COMPATIBILITY_MATRIX", withExtension: "toml"),
      bundle.resourceURL?.appendingPathComponent("COMPATIBILITY_MATRIX.toml"),
      URL(fileURLWithPath: fm.currentDirectoryPath)
        .appendingPathComponent("docs/COMPATIBILITY_MATRIX.toml"),
      devRepoRoot.appendingPathComponent("docs/COMPATIBILITY_MATRIX.toml"),
    ]

    for case let url? in candidates where fm.fileExists(atPath: url.path) {
      return url
    }
    return nil
  }

  @concurrent
  static func loadBundled(
    bundle: Bundle = .main,
    environment: [String: String] = ProcessInfo.processInfo.environment
  ) async -> CompatibilityMatrixSnapshot {
    guard let url = Self.resolveBundledMatrixURL(bundle: bundle, environment: environment) else {
      return .empty
    }
    return await Self.load(from: url)
  }

  @concurrent
  static func load(from url: URL) async -> CompatibilityMatrixSnapshot {
    guard let toml = try? String(contentsOf: url, encoding: .utf8) else {
      return .empty
    }
    return Self.parse(toml: toml)
  }

  static func parse(toml: String) -> CompatibilityMatrixSnapshot {
    var parser = CompatibilityMatrixParser()
    for rawLine in toml.components(separatedBy: .newlines) {
      parser.consume(line: rawLine)
    }
    return parser.finish()
  }

  static func stripComments(from line: String) -> String {
    var inQuotes = false
    var escaped = false
    var out = ""
    out.reserveCapacity(line.count)
    for ch in line {
      if escaped {
        out.append(ch)
        escaped = false
        continue
      }
      if inQuotes {
        out.append(ch)
        if ch == "\\" {
          escaped = true
        } else if ch == "\"" {
          inQuotes = false
        }
        continue
      }
      if ch == "\"" {
        inQuotes = true
        out.append(ch)
      } else if ch == "#" {
        break
      } else {
        out.append(ch)
      }
    }
    return out
  }

  static func unquote(_ raw: String) -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespaces)
    guard trimmed.count >= 2, trimmed.hasPrefix("\""), trimmed.hasSuffix("\"") else {
      return trimmed
    }
    let inner = String(trimmed.dropFirst().dropLast())
    return
      inner
      .replacingOccurrences(of: "\\\"", with: "\"")
      .replacingOccurrences(of: "\\\\", with: "\\")
  }

  static func parseStringArray(_ raw: String) -> [String] {
    guard let open = raw.firstIndex(of: "["), let close = raw.lastIndex(of: "]"), open < close
    else {
      return []
    }
    let body = raw[raw.index(after: open)..<close]
    var items: [String] = []
    var current = ""
    var inQuotes = false
    var escaped = false

    for ch in body {
      if escaped {
        current.append(ch)
        escaped = false
        continue
      }
      if inQuotes {
        if ch == "\\" {
          escaped = true
        } else if ch == "\"" {
          inQuotes = false
          let cleaned = current.trimmingCharacters(in: .whitespaces)
          if !cleaned.isEmpty {
            items.append(cleaned)
          }
          current = ""
        } else {
          current.append(ch)
        }
      } else if ch == "\"" {
        inQuotes = true
        current = ""
      }
    }
    return items
  }
}

nonisolated private struct CompatibilityMatrixParser {
  private enum Section {
    case root
    case meta
    case title
    case other
  }

  private struct MutableTitle {
    var titleID = ""
    var aliasTitleIDs: [String] = []
    var name = ""
    var engine = ""
    var genre = ""
    var localAnchor = false
    var status: CompatibilityStatus = .untested
    var stressors: [String] = []
  }

  private var section: Section = .root
  private var schemaVersion = 0
  private var totalTitles = 0
  private var targetPlayableCount = 0
  private var currentTitle: MutableTitle?
  private var entries: [String: CompatibilityMatrixEntry] = [:]
  private var aliases: [String: String] = [:]
  private var pendingArrayKey: String?
  private var pendingArrayBuffer = ""

  mutating func consume(line rawLine: String) {
    let cleaned = CompatibilityMatrixStore.stripComments(from: rawLine)
      .trimmingCharacters(in: .whitespaces)
    guard !cleaned.isEmpty else { return }

    if let arrayKey = pendingArrayKey {
      pendingArrayBuffer.append(" ")
      pendingArrayBuffer.append(cleaned)
      if cleaned.contains("]") {
        let completed = pendingArrayBuffer
        pendingArrayKey = nil
        pendingArrayBuffer = ""
        applyAssignment(key: arrayKey, value: completed)
      }
      return
    }

    if cleaned == "[[titles]]" {
      flushCurrentTitle()
      section = .title
      currentTitle = MutableTitle()
      return
    }
    if cleaned == "[meta]" {
      flushCurrentTitle()
      section = .meta
      return
    }
    if cleaned.hasPrefix("[") && cleaned.hasSuffix("]") {
      flushCurrentTitle()
      section = .other
      return
    }

    guard let eqIdx = cleaned.firstIndex(of: "=") else { return }
    let key = cleaned[..<eqIdx].trimmingCharacters(in: .whitespaces)
    let value = cleaned[cleaned.index(after: eqIdx)...].trimmingCharacters(in: .whitespaces)
    guard !key.isEmpty, !value.isEmpty else { return }

    if value.hasPrefix("[") && !value.contains("]") {
      pendingArrayKey = key
      pendingArrayBuffer = value
      return
    }
    applyAssignment(key: key, value: value)
  }

  mutating func finish() -> CompatibilityMatrixSnapshot {
    flushCurrentTitle()
    return CompatibilityMatrixSnapshot(
      schemaVersion: schemaVersion,
      totalTitles: totalTitles,
      targetPlayableCount: targetPlayableCount,
      entriesByTitleID: entries,
      aliasToPrimaryTitleID: aliases
    )
  }

  private mutating func applyAssignment(key: String, value: String) {
    switch section {
    case .meta:
      switch key {
      case "schema_version":
        schemaVersion = Int(value) ?? schemaVersion
      case "total_titles":
        totalTitles = Int(value) ?? totalTitles
      case "target_playable_count":
        targetPlayableCount = Int(value) ?? targetPlayableCount
      default:
        break
      }
    case .title:
      applyTitleField(key: key, value: value)
    case .root, .other:
      break
    }
  }

  private mutating func applyTitleField(key: String, value: String) {
    guard var title = currentTitle else { return }
    switch key {
    case "title_id":
      title.titleID = CompatibilityMatrixStore.unquote(value).uppercased()
    case "alias_title_ids":
      title.aliasTitleIDs = CompatibilityMatrixStore.parseStringArray(value).map {
        $0.uppercased()
      }
    case "name":
      title.name = CompatibilityMatrixStore.unquote(value)
    case "engine":
      title.engine = CompatibilityMatrixStore.unquote(value)
    case "genre":
      title.genre = CompatibilityMatrixStore.unquote(value)
    case "local_anchor":
      title.localAnchor = value.lowercased() == "true"
    case "status":
      title.status = CompatibilityStatus(
        rawMatrixValue: CompatibilityMatrixStore.unquote(value)
      )
    case "stressors":
      title.stressors = CompatibilityMatrixStore.parseStringArray(value)
    default:
      break
    }
    currentTitle = title
  }

  private mutating func flushCurrentTitle() {
    guard let title = currentTitle, !title.titleID.isEmpty else {
      currentTitle = nil
      return
    }
    let entry = CompatibilityMatrixEntry(
      titleIDHex: title.titleID,
      aliasTitleIDs: title.aliasTitleIDs,
      name: title.name,
      engine: title.engine,
      genre: title.genre,
      localAnchor: title.localAnchor,
      status: title.status,
      stressors: title.stressors
    )
    entries[entry.titleIDHex] = entry
    for alias in entry.aliasTitleIDs where !alias.isEmpty && alias != entry.titleIDHex {
      aliases[alias] = entry.titleIDHex
    }
    currentTitle = nil
  }
}
