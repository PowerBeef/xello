// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

nonisolated struct TomlValidationIssue: Error, LocalizedError, Equatable, Sendable {
  let lineNumber: Int
  let message: String

  var errorDescription: String? {
    message
  }
}

/// Client-side line-numbered TOML validator & profile reader/writer for the Per-Game Inspector.
nonisolated enum ProfileTomlService {
  static func loadProfile(
    titleID: UInt32,
    userProfilesDir: String,
    bundledProfilesDir: String?
  ) -> (content: String, isUserOverride: Bool) {
    if let userContent = XMetalEngineHandle.readProfileToml(
      profilesDir: userProfilesDir,
      titleID: titleID
    ) {
      return (userContent, true)
    }
    if let bundledDir = bundledProfilesDir {
      if let bundled = XMetalEngineHandle.readProfileToml(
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

      [cvars.gpu]
      edram_mode = "auto"
      edr_enabled = true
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
    let ok = XMetalEngineHandle.writeProfileToml(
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
        message: "XMetalBridge TOML parser rejected this profile. Check key syntax and title_id."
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
