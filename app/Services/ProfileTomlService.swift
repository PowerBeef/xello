// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct TomlValidationIssue: Error, LocalizedError, Equatable, Sendable {
  let lineNumber: Int
  let message: String

  var errorDescription: String? {
    message
  }
}

nonisolated struct ProfileQuickOverrides: Equatable, Sendable {
  var edramMode = "inherit"
  var upscaler = "inherit"
  var hdrEdr = "inherit"
  var protectZero = "inherit"
  var forceStereo = "inherit"
}

/// Client-side line-numbered TOML validator & profile reader/writer for the Per-Game Inspector.
nonisolated enum ProfileTomlService {
  private struct KeyUpdate {
    let section: String
    let key: String
    let legacyKeys: [String]
    let renderedValue: String?
  }

  static func loadProfile(
    titleID: UInt32,
    userProfilesDir: String,
    bundledProfilesDir: String?
  ) -> (content: String, isUserOverride: Bool) {
    if let userContent = XelloEngineHandle.readProfileToml(
      profilesDir: userProfilesDir,
      titleID: titleID
    ) {
      return (userContent, true)
    }
    if let bundledDir = bundledProfilesDir {
      if let bundled = XelloEngineHandle.readProfileToml(
        profilesDir: bundledDir,
        titleID: titleID
      ) {
        return (bundled, false)
      }
    }
    let hex = String(format: "%08X", titleID)
    let template = """
      # Per-TitleID CVar overrides for \(hex)
      title_id = "\(hex)"
      """
    return (template, false)
  }

  static func saveUserProfile(
    titleID: UInt32,
    toml: String,
    userProfilesDir: String
  ) -> Result<Void, TomlValidationIssue> {
    if let issue = validateSyntax(toml, expectedTitleID: titleID) {
      return .failure(issue)
    }
    let ok = XelloEngineHandle.writeProfileToml(
      profilesDir: userProfilesDir,
      titleID: titleID,
      toml: toml
    )
    if ok {
      return .success(())
    }
    return .failure(
      TomlValidationIssue(
        lineNumber: 1,
        message: "XelloBridge TOML parser rejected this profile. Check key syntax and title_id."
      )
    )
  }

  static func removeUserOverride(titleID: UInt32, userProfilesDir: String) {
    guard titleID != 0 else { return }
    let hex = String(format: "%08X", titleID)
    let path = URL(fileURLWithPath: userProfilesDir).appendingPathComponent("\(hex).toml")
    try? FileManager.default.removeItem(at: path)
  }

  static func extractNotes(from toml: String) -> String? {
    let lines = toml.components(separatedBy: .newlines)
    var collectingMultiline = false
    var collected: [String] = []
    for line in lines {
      if collectingMultiline {
        if let endRange = line.range(of: "\"\"\"") {
          collected.append(String(line[..<endRange.lowerBound]))
          return collected.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        collected.append(line)
      } else if let parsed = parseSingleLineOrStartNotes(line: line) {
        if let finished = parsed.finished {
          return finished
        }
        collectingMultiline = true
        if !parsed.initialChunk.isEmpty {
          collected.append(parsed.initialChunk)
        }
      }
    }
    return nil
  }

  static func extractQuickOverrides(
    from toml: String,
    fallbackEdramMode: String = "inherit"
  ) -> ProfileQuickOverrides {
    var overrides = ProfileQuickOverrides(
      edramMode: fallbackEdramMode.isEmpty ? "inherit" : fallbackEdramMode
    )
    let values = Self.parseSectionKeyValues(from: toml)

    if let edram = values["cvars.gpu.edram_mode"] {
      let unquoted = Self.unquoteStringValue(edram)
      if ["auto", "tier_a", "tier_b"].contains(unquoted) {
        overrides.edramMode = unquoted
      }
    }
    let rawUpscaler = values["cvars.gpu.upscaler"] ?? values["cvars.gpu.metalfx_mode"]
    if let rawUpscaler {
      let unquoted = Self.unquoteStringValue(rawUpscaler)
      if ["none", "spatial", "temporal"].contains(unquoted) {
        overrides.upscaler = unquoted
      }
    }
    let rawHdr = values["cvars.gpu.hdr_edr"] ?? values["cvars.gpu.edr_enabled"]
    if let rawHdr, let parsed = Self.parseBoolValue(rawHdr) {
      overrides.hdrEdr = parsed ? "true" : "false"
    }
    if let rawProtect = values["cvars.memory.protect_zero"], let parsed = Self.parseBoolValue(rawProtect) {
      overrides.protectZero = parsed ? "true" : "false"
    }
    if let rawStereo = values["cvars.apu.force_stereo"], let parsed = Self.parseBoolValue(rawStereo) {
      overrides.forceStereo = parsed ? "true" : "false"
    }
    return overrides
  }

  /// Non-destructively merges Quick Override controls into an existing TOML document while
  /// preserving all unrelated sections (`[multi_disc]`, `[engine]`, `[cvars.*]`), comments, and
  /// custom keys, standardizing GPU keys onto canonical `upscaler` and `hdr_edr`.
  static func mergingQuickOverrides(
    _ overrides: ProfileQuickOverrides,
    into existingToml: String,
    titleName: String,
    titleIDHex: String,
    engineFamily: String = ""
  ) -> String {
    var lines = Self.seedBaseLines(
      from: existingToml,
      titleName: titleName,
      titleIDHex: titleIDHex,
      engineFamily: engineFamily
    )

    let updates: [KeyUpdate] = [
      KeyUpdate(
        section: "cvars.gpu",
        key: "edram_mode",
        legacyKeys: [],
        renderedValue: overrides.edramMode == "inherit" ? nil : "\"\(overrides.edramMode)\""
      ),
      KeyUpdate(
        section: "cvars.gpu",
        key: "upscaler",
        legacyKeys: ["metalfx_mode"],
        renderedValue: overrides.upscaler == "inherit" ? nil : "\"\(overrides.upscaler)\""
      ),
      KeyUpdate(
        section: "cvars.gpu",
        key: "hdr_edr",
        legacyKeys: ["edr_enabled"],
        renderedValue: Self.renderedTriStateBool(overrides.hdrEdr)
      ),
      KeyUpdate(
        section: "cvars.memory",
        key: "protect_zero",
        legacyKeys: [],
        renderedValue: Self.renderedTriStateBool(overrides.protectZero)
      ),
      KeyUpdate(
        section: "cvars.apu",
        key: "force_stereo",
        legacyKeys: [],
        renderedValue: Self.renderedTriStateBool(overrides.forceStereo)
      ),
    ]

    for update in updates {
      Self.applyKeyUpdate(update, to: &lines)
    }
    return lines.joined(separator: "\n")
  }

  static func validateSyntax(_ toml: String, expectedTitleID: UInt32) -> TomlValidationIssue? {
    let lines = toml.components(separatedBy: .newlines)
    var inMultilineString = false
    let expectedHex = String(format: "%08X", expectedTitleID)

    for (index, rawLine) in lines.enumerated() {
      let lineNumber = index + 1
      if let issue = validateLine(
        rawLine,
        lineNumber: lineNumber,
        expectedTitleID: expectedTitleID,
        expectedHex: expectedHex,
        inMultilineString: &inMultilineString
      ) {
        return issue
      }
    }

    if inMultilineString {
      return TomlValidationIssue(
        lineNumber: max(lines.count, 1),
        message: "Unterminated multi-line string literal (missing closing \"\"\")."
      )
    }
    return nil
  }

  private static func parseSingleLineOrStartNotes(
    line: String
  ) -> (finished: String?, initialChunk: String)? {
    let trimmed = line.trimmingCharacters(in: .whitespaces)
    guard trimmed.hasPrefix("notes"), trimmed.contains("=") else { return nil }
    if let startTriple = line.range(of: "\"\"\"") {
      let after = String(line[startTriple.upperBound...])
      if let endTriple = after.range(of: "\"\"\"") {
        let content = String(after[..<endTriple.lowerBound]).trimmingCharacters(
          in: .whitespacesAndNewlines
        )
        return (content, "")
      }
      return (nil, after)
    }
    guard let eqIndex = line.firstIndex(of: "=") else { return nil }
    let value = line[line.index(after: eqIndex)...]
      .trimmingCharacters(in: .whitespaces)
      .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
    return (value.isEmpty ? nil : value, "")
  }

  private static func validateLine(
    _ rawLine: String,
    lineNumber: Int,
    expectedTitleID: UInt32,
    expectedHex: String,
    inMultilineString: inout Bool
  ) -> TomlValidationIssue? {
    let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
    if inMultilineString {
      if trimmed.contains("\"\"\"") { inMultilineString = false }
      return nil
    }
    if trimmed.isEmpty || trimmed.hasPrefix("#") {
      return nil
    }
    if trimmed.hasPrefix("[") {
      let validHeader = trimmed.hasSuffix("]") && trimmed.count >= 3
      return validHeader
        ? nil
        : TomlValidationIssue(
          lineNumber: lineNumber,
          message: "Line \(lineNumber): Malformed TOML section header."
        )
    }
    return validateAssignment(
      trimmed,
      lineNumber: lineNumber,
      expectedTitleID: expectedTitleID,
      expectedHex: expectedHex,
      inMultilineString: &inMultilineString
    )
  }

  private static func validateAssignment(
    _ trimmed: String,
    lineNumber: Int,
    expectedTitleID: UInt32,
    expectedHex: String,
    inMultilineString: inout Bool
  ) -> TomlValidationIssue? {
    guard let eqIdx = trimmed.firstIndex(of: "=") else {
      return TomlValidationIssue(
        lineNumber: lineNumber,
        message: "Line \(lineNumber): Expected 'key = value' assignment."
      )
    }
    let key = trimmed[..<eqIdx].trimmingCharacters(in: .whitespaces)
    let val = trimmed[trimmed.index(after: eqIdx)...].trimmingCharacters(in: .whitespaces)
    if key.isEmpty || val.isEmpty {
      return TomlValidationIssue(
        lineNumber: lineNumber,
        message: "Line \(lineNumber): Key and value must both be non-empty."
      )
    }
    if val.hasPrefix("\"\"\"") {
      if !val.dropFirst(3).contains("\"\"\"") { inMultilineString = true }
      return nil
    }
    if val.hasPrefix("\"") && !Self.hasBalancedBasicString(val) {
      return TomlValidationIssue(
        lineNumber: lineNumber,
        message: "Line \(lineNumber): Unterminated quoted string."
      )
    }
    if key == "title_id", expectedTitleID != 0 {
      let unquoted = val.trimmingCharacters(in: CharacterSet(charactersIn: "\"")).uppercased()
      if unquoted != expectedHex {
        return TomlValidationIssue(
          lineNumber: lineNumber,
          message: "Line \(lineNumber): title_id '\(unquoted)' must match '\(expectedHex)'."
        )
      }
    }
    return nil
  }

  private static func hasBalancedBasicString(_ value: String) -> Bool {
    var escaped = false
    var quoteCount = 0
    for ch in value {
      if escaped {
        escaped = false
        continue
      }
      if ch == "\\" {
        escaped = true
        continue
      }
      if ch == "\"" {
        quoteCount += 1
        if quoteCount == 2 { return true }
      }
    }
    return false
  }
}

nonisolated extension ProfileTomlService {
  private static func seedBaseLines(
    from existingToml: String,
    titleName: String,
    titleIDHex: String,
    engineFamily: String
  ) -> [String] {
    let trimmed = existingToml.trimmingCharacters(in: .whitespacesAndNewlines)
    if !trimmed.isEmpty {
      return existingToml.components(separatedBy: .newlines)
    }
    let escapedName = Self.escapeBasicString(titleName)
    var lines = [
      "# Per-TitleID CVar overrides for \(titleIDHex)",
      "title_name = \"\(escapedName)\"",
      "title_id = \"\(titleIDHex)\"",
    ]
    if !engineFamily.isEmpty {
      lines.append("")
      lines.append("[engine]")
      lines.append("family = \"\(Self.escapeBasicString(engineFamily))\"")
    }
    return lines
  }

  private static func applyKeyUpdate(_ update: KeyUpdate, to lines: inout [String]) {
    var currentSection = ""
    var inMultiline = false
    var sectionLastContentIdx: Int?
    var matchingIndices: [Int] = []
    let matchKeys = Set([update.key] + update.legacyKeys)

    for (idx, rawLine) in lines.enumerated() {
      let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
      if inMultiline {
        Self.advanceMultilineState(trimmed: trimmed, inMultiline: &inMultiline)
        if currentSection == update.section { sectionLastContentIdx = idx }
        continue
      }
      if trimmed.isEmpty {
        continue
      }
      if let header = Self.parseSectionHeader(trimmed) {
        currentSection = header
        if currentSection == update.section { sectionLastContentIdx = idx }
        continue
      }
      if currentSection == update.section {
        sectionLastContentIdx = idx
      }
      if trimmed.hasPrefix("#") {
        continue
      }
      if let pair = Self.parseKeyValueAssignment(trimmed) {
        Self.checkMultilineStart(value: pair.value, inMultiline: &inMultiline)
        if currentSection == update.section, matchKeys.contains(pair.key) {
          matchingIndices.append(idx)
        }
      }
    }

    Self.commitKeyUpdate(
      update,
      matchingIndices: matchingIndices,
      sectionLastContentIdx: sectionLastContentIdx,
      to: &lines
    )
  }

  private static func commitKeyUpdate(
    _ update: KeyUpdate,
    matchingIndices: [Int],
    sectionLastContentIdx: Int?,
    to lines: inout [String]
  ) {
    guard let renderedValue = update.renderedValue else {
      for idx in matchingIndices.reversed() {
        lines.remove(at: idx)
      }
      return
    }
    let renderedLine = "\(update.key) = \(renderedValue)"
    if let firstIdx = matchingIndices.first {
      lines[firstIdx] = renderedLine
      for dupIdx in matchingIndices.dropFirst().reversed() {
        lines.remove(at: dupIdx)
      }
      return
    }
    if let insertAfter = sectionLastContentIdx {
      lines.insert(renderedLine, at: insertAfter + 1)
      return
    }
    if let last = lines.last, !last.trimmingCharacters(in: .whitespaces).isEmpty {
      lines.append("")
    }
    lines.append("[\(update.section)]")
    lines.append(renderedLine)
  }

  private static func parseSectionKeyValues(from toml: String) -> [String: String] {
    var result: [String: String] = [:]
    var currentSection = ""
    var inMultiline = false

    for rawLine in toml.components(separatedBy: .newlines) {
      let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
      if inMultiline {
        Self.advanceMultilineState(trimmed: trimmed, inMultiline: &inMultiline)
        continue
      }
      if trimmed.isEmpty || trimmed.hasPrefix("#") {
        continue
      }
      if let header = Self.parseSectionHeader(trimmed) {
        currentSection = header
        continue
      }
      if let pair = Self.parseKeyValueAssignment(trimmed) {
        Self.checkMultilineStart(value: pair.value, inMultiline: &inMultiline)
        let fullKey = currentSection.isEmpty ? pair.key : "\(currentSection).\(pair.key)"
        result[fullKey] = Self.stripInlineComment(from: pair.value)
      }
    }
    return result
  }

  private static func parseSectionHeader(_ trimmed: String) -> String? {
    guard trimmed.hasPrefix("[") else { return nil }
    let noComment = Self.stripInlineComment(from: trimmed)
    guard noComment.hasPrefix("["), noComment.hasSuffix("]"), noComment.count >= 3 else {
      return nil
    }
    if noComment.hasPrefix("[[") {
      return noComment
    }
    return String(noComment.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
  }

  private static func parseKeyValueAssignment(_ trimmed: String) -> (key: String, value: String)? {
    guard let eqIdx = trimmed.firstIndex(of: "=") else { return nil }
    let key = trimmed[..<eqIdx].trimmingCharacters(in: .whitespaces)
    let value = trimmed[trimmed.index(after: eqIdx)...].trimmingCharacters(in: .whitespaces)
    guard !key.isEmpty, !value.isEmpty else { return nil }
    return (key, value)
  }

  private static func checkMultilineStart(value: String, inMultiline: inout Bool) {
    if value.hasPrefix("\"\"\"") {
      if !value.dropFirst(3).contains("\"\"\"") {
        inMultiline = true
      }
    } else if value.hasPrefix("'''") {
      if !value.dropFirst(3).contains("'''") {
        inMultiline = true
      }
    }
  }

  private static func advanceMultilineState(trimmed: String, inMultiline: inout Bool) {
    if trimmed.contains("\"\"\"") || trimmed.contains("'''") {
      inMultiline = false
    }
  }

  private static func stripInlineComment(from raw: String) -> String {
    var inDoubleQuote = false
    var inSingleQuote = false
    var escaped = false
    var result = ""
    for ch in raw {
      if escaped {
        result.append(ch)
        escaped = false
        continue
      }
      if inDoubleQuote {
        result.append(ch)
        if ch == "\\" {
          escaped = true
        } else if ch == "\"" {
          inDoubleQuote = false
        }
        continue
      }
      if inSingleQuote {
        result.append(ch)
        if ch == "'" { inSingleQuote = false }
        continue
      }
      if ch == "\"" {
        inDoubleQuote = true
        result.append(ch)
      } else if ch == "'" {
        inSingleQuote = true
        result.append(ch)
      } else if ch == "#" {
        break
      } else {
        result.append(ch)
      }
    }
    return result.trimmingCharacters(in: .whitespaces)
  }

  private static func unquoteStringValue(_ value: String) -> String {
    let trimmed = value.trimmingCharacters(in: .whitespaces)
    let isDoubleQuoted = trimmed.hasPrefix("\"") && trimmed.hasSuffix("\"")
    let isSingleQuoted = trimmed.hasPrefix("'") && trimmed.hasSuffix("'")
    if trimmed.count >= 2, isDoubleQuoted || isSingleQuoted {
      return String(trimmed.dropFirst().dropLast())
    }
    return trimmed
  }

  private static func parseBoolValue(_ value: String) -> Bool? {
    switch value.trimmingCharacters(in: .whitespaces).lowercased() {
    case "true":
      return true
    case "false":
      return false
    default:
      return nil
    }
  }

  private static func renderedTriStateBool(_ value: String) -> String? {
    switch value.trimmingCharacters(in: .whitespaces).lowercased() {
    case "true":
      return "true"
    case "false":
      return "false"
    default:
      return nil
    }
  }

  private static func escapeBasicString(_ value: String) -> String {
    value
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
  }
}
