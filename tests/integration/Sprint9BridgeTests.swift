// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import XCTest
import XelloBridge

@testable import XelloApp

nonisolated private struct DiscSwapFixture {
  let root: URL
  let disc1Dir: URL
  let disc2Dir: URL
  let disc3ISO: URL
  let badFile: URL
}

nonisolated struct PeSectionSpec {
  let name: String
  let va: UInt32
  let size: UInt32
  let flags: UInt32
}

nonisolated struct KernelImportSpec {
  let ordinal: UInt32
  let iatRVA: Int
  let thunkRVA: Int
}

nonisolated enum SyntheticDiscFixtureBuilder {
  static let magicDSC1: UInt32 = 0x4453_4331  // "DSC1"
  static let magicDSC2: UInt32 = 0x4453_4332  // "DSC2"
  static let magicISO3: UInt32 = 0x4953_4F33  // "ISO3"

  static let imgBase: UInt32 = 0x8200_0000
  static let imgSize: UInt32 = 0x0000_6000
  static let mainRVA: UInt32 = 0x0000_1000
  static let helperRVA: UInt32 = 0x0000_1200
  static let mainVA: UInt32 = 0x8200_1000
  static let helperVA: UInt32 = 0x8200_1200
  static let dataVA: UInt32 = 0x8200_4000
  static let ppcBlr: UInt32 = 0x4E80_0020

  static let kernelImports: [KernelImportSpec] = [
    KernelImportSpec(ordinal: 0x00DF, iatRVA: 0x3000, thunkRVA: 0x2000),
    KernelImportSpec(ordinal: 0x00F0, iatRVA: 0x3004, thunkRVA: 0x2010),
    KernelImportSpec(ordinal: 0x00CF, iatRVA: 0x3008, thunkRVA: 0x2020),
    KernelImportSpec(ordinal: 0x025B, iatRVA: 0x300C, thunkRVA: 0x2030),
  ]

  static func storeLE16(_ bytes: inout [UInt8], at offset: Int, _ value: UInt16) {
    bytes[offset] = UInt8(truncatingIfNeeded: value)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
  }

  static func storeLE32(_ bytes: inout [UInt8], at offset: Int, _ value: UInt32) {
    bytes[offset] = UInt8(truncatingIfNeeded: value)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 2] = UInt8(truncatingIfNeeded: value >> 16)
    bytes[offset + 3] = UInt8(truncatingIfNeeded: value >> 24)
  }

  static func storeBE16(_ bytes: inout [UInt8], at offset: Int, _ value: UInt16) {
    bytes[offset] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value)
  }

  static func storeBE32(_ bytes: inout [UInt8], at offset: Int, _ value: UInt32) {
    bytes[offset] = UInt8(truncatingIfNeeded: value >> 24)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 16)
    bytes[offset + 2] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 3] = UInt8(truncatingIfNeeded: value)
  }

  static func alignUp(_ value: Int, to alignment: Int) -> Int {
    (value + alignment - 1) & ~(alignment - 1)
  }

  static func ppcAddi(_ rd: UInt32, _ ra: UInt32, _ simm: Int16) -> UInt32 {
    (14 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | UInt32(UInt16(bitPattern: simm))
  }

  static func ppcLis(_ rd: UInt32, _ uimm16: UInt16) -> UInt32 {
    (15 << 26) | ((rd & 31) << 21) | UInt32(uimm16)
  }

  static func ppcOri(_ ra: UInt32, _ rs: UInt32, _ uimm: UInt16) -> UInt32 {
    (24 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | UInt32(uimm)
  }

  static func ppcLwz(_ rd: UInt32, _ ra: UInt32, _ disp: Int16) -> UInt32 {
    (32 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | UInt32(UInt16(bitPattern: disp))
  }

  static func ppcStw(_ rs: UInt32, _ ra: UInt32, _ disp: Int16) -> UInt32 {
    (36 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | UInt32(UInt16(bitPattern: disp))
  }

  static func ppcStwu(_ rs: UInt32, _ ra: UInt32, _ disp: Int16) -> UInt32 {
    (37 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | UInt32(UInt16(bitPattern: disp))
  }

  static func ppcMflr(_ rd: UInt32) -> UInt32 {
    (31 << 26) | ((rd & 31) << 21) | (8 << 16) | (339 << 1)
  }

  static func ppcMtlr(_ rs: UInt32) -> UInt32 {
    (31 << 26) | ((rs & 31) << 21) | (8 << 16) | (467 << 1)
  }

  static func ppcBl(_ pc: UInt32, _ target: UInt32) -> UInt32 {
    (18 << 26) | ((target &- pc) & 0x03FF_FFFC) | 1
  }

  static func ppcCmpwi(_ ra: UInt32, _ simm: Int16) -> UInt32 {
    (11 << 26) | ((ra & 31) << 16) | UInt32(UInt16(bitPattern: simm))
  }

  static func ppcCmpw(_ ra: UInt32, _ rb: UInt32) -> UInt32 {
    (31 << 26) | ((ra & 31) << 16) | ((rb & 31) << 11)
  }

  static func ppcBeq(_ pc: UInt32, _ target: UInt32) -> UInt32 {
    (16 << 26) | (12 << 21) | (2 << 16) | ((target &- pc) & 0xFFFC)
  }

  static func ppcBne(_ pc: UInt32, _ target: UInt32) -> UInt32 {
    (16 << 26) | (4 << 21) | (2 << 16) | ((target &- pc) & 0xFFFC)
  }
}

nonisolated extension SyntheticDiscFixtureBuilder {
  private static func appendMarkerReadSequence(into words: inout [UInt32]) -> (Int, Int) {
    let ntOpenThunkVA = Self.imgBase + 0x2000
    let ntReadThunkVA = Self.imgBase + 0x2010
    let ntCloseThunkVA = Self.imgBase + 0x2020
    func curPC() -> UInt32 { Self.mainVA + UInt32(words.count * 4) }

    words.append(contentsOf: [
      Self.ppcAddi(3, 0, 0), Self.ppcStw(3, 21, 0x50),
      Self.ppcAddi(3, 21, 0x38), Self.ppcLis(4, 0x8010),
      Self.ppcAddi(5, 21, 0x28), Self.ppcAddi(6, 21, 0x40),
      Self.ppcAddi(7, 0, 1), Self.ppcAddi(8, 0, 0x60),
    ])
    words.append(Self.ppcBl(curPC(), ntOpenThunkVA))
    words.append(Self.ppcCmpwi(3, 0))
    let skipOpenIdx = words.count
    words.append(0)

    words.append(contentsOf: [
      Self.ppcLwz(23, 21, 0x38), Self.ppcOri(3, 23, 0),
      Self.ppcAddi(4, 0, 0), Self.ppcAddi(5, 0, 0), Self.ppcAddi(6, 0, 0),
      Self.ppcAddi(7, 21, 0x40), Self.ppcAddi(8, 21, 0x50),
      Self.ppcAddi(9, 0, 4), Self.ppcAddi(10, 0, 0),
    ])
    words.append(Self.ppcBl(curPC(), ntReadThunkVA))
    words.append(Self.ppcOri(24, 3, 0))
    words.append(Self.ppcOri(3, 23, 0))
    words.append(Self.ppcBl(curPC(), ntCloseThunkVA))
    words.append(Self.ppcCmpwi(24, 0))
    let skipReadIdx = words.count
    words.append(0)
    words.append(Self.ppcLwz(25, 21, 0x50))
    words.append(Self.ppcStw(25, 21, 0x58))
    return (skipOpenIdx, skipReadIdx)
  }

  private static func buildMainWords(exitOnMagic: UInt32) -> [UInt32] {
    let vdSwapThunkVA = Self.imgBase + 0x2030
    var words: [UInt32] = [
      Self.ppcMflr(20),
      Self.ppcStwu(1, 1, -0x80),
      Self.ppcLis(21, 0x8200),
      Self.ppcOri(21, 21, 0x4000),
      Self.ppcLis(22, UInt16(truncatingIfNeeded: exitOnMagic >> 16)),
      Self.ppcOri(22, 22, UInt16(truncatingIfNeeded: exitOnMagic)),
    ]
    func curPC() -> UInt32 { Self.mainVA + UInt32(words.count * 4) }

    let loopPC = curPC()
    let (skipOpenIdx, skipReadIdx) = Self.appendMarkerReadSequence(into: &words)
    let afterIOPC = curPC()
    words[skipOpenIdx] = Self.ppcBne(Self.mainVA + UInt32(skipOpenIdx * 4), afterIOPC)
    words[skipReadIdx] = Self.ppcBne(Self.mainVA + UInt32(skipReadIdx * 4), afterIOPC)

    words.append(contentsOf: [
      Self.ppcAddi(3, 0, 0), Self.ppcAddi(4, 0, 0),
      Self.ppcAddi(5, 0, 0), Self.ppcAddi(6, 0, 0),
    ])
    words.append(Self.ppcBl(curPC(), vdSwapThunkVA))
    words.append(Self.ppcBl(curPC(), Self.helperVA))
    words.append(Self.ppcCmpwi(22, 0))
    words.append(Self.ppcBeq(curPC(), loopPC))
    words.append(Self.ppcLwz(25, 21, 0x58))
    words.append(Self.ppcCmpw(25, 22))
    words.append(Self.ppcBne(curPC(), loopPC))
    words.append(contentsOf: [
      Self.ppcOri(3, 25, 0), Self.ppcAddi(1, 1, 0x80), Self.ppcMtlr(20), Self.ppcBlr,
    ])
    return words
  }

  private static func writePeHeaders(_ pe: inout [UInt8]) {
    let peOff = 0x80
    let optOff = peOff + 24
    Self.storeLE16(&pe, at: 0x00, 0x5A4D)
    Self.storeLE32(&pe, at: 0x3C, UInt32(peOff))
    Self.storeLE32(&pe, at: peOff, 0x0000_4550)
    Self.storeLE16(&pe, at: peOff + 4, 0x01F2)
    Self.storeLE16(&pe, at: peOff + 6, 4)
    Self.storeLE16(&pe, at: peOff + 20, 0x00E0)
    Self.storeLE16(&pe, at: peOff + 22, 0x0102)
    Self.storeLE16(&pe, at: optOff, 0x010B)
    Self.storeLE32(&pe, at: optOff + 16, Self.mainRVA)
    Self.storeLE32(&pe, at: optOff + 28, Self.imgBase)
    Self.storeLE32(&pe, at: optOff + 56, Self.imgSize)
    Self.storeLE32(&pe, at: optOff + 92, 16)
    Self.storeLE32(&pe, at: optOff + 96 + (3 * 8), 0x5000)
    Self.storeLE32(&pe, at: optOff + 96 + (3 * 8) + 4, 16)

    let sections = [
      PeSectionSpec(name: ".text", va: 0x1000, size: 0x2000, flags: 0x6000_0020),
      PeSectionSpec(name: ".rdata", va: 0x3000, size: 0x1000, flags: 0x4000_0040),
      PeSectionSpec(name: ".data", va: 0x4000, size: 0x1000, flags: 0xC000_0040),
      PeSectionSpec(name: ".pdata", va: 0x5000, size: 0x1000, flags: 0x4000_0040),
    ]
    for (idx, sec) in sections.enumerated() {
      let base = optOff + 0xE0 + (idx * 40)
      for (byteIdx, ch) in sec.name.utf8.prefix(8).enumerated() { pe[base + byteIdx] = ch }
      Self.storeLE32(&pe, at: base + 8, sec.size)
      Self.storeLE32(&pe, at: base + 12, sec.va)
      Self.storeLE32(&pe, at: base + 16, sec.size)
      Self.storeLE32(&pe, at: base + 20, sec.va)
      Self.storeLE32(&pe, at: base + 36, sec.flags)
    }
  }

  private static func buildPeImage(exitOnMagic: UInt32) -> [UInt8] {
    var pe = [UInt8](repeating: 0, count: Int(Self.imgSize))
    Self.writePeHeaders(&pe)

    let markerPath = Array("d:\\disc_marker.bin".utf8)
    for (idx, ch) in markerPath.enumerated() { pe[0x4000 + idx] = ch }
    Self.storeBE16(&pe, at: 0x4020, UInt16(markerPath.count))
    Self.storeBE16(&pe, at: 0x4022, UInt16(markerPath.count + 1))
    Self.storeBE32(&pe, at: 0x4024, Self.dataVA)
    Self.storeBE32(&pe, at: 0x402C, Self.dataVA + 0x20)
    Self.storeBE32(&pe, at: 0x4030, 0x0000_0040)

    let helperWords: [UInt32] = [
      Self.ppcAddi(9, 0, 1500), Self.ppcAddi(9, 9, -1),
      Self.ppcCmpwi(9, 0), Self.ppcBne(Self.helperVA + 12, Self.helperVA + 4), Self.ppcBlr,
    ]
    for (idx, word) in helperWords.enumerated() {
      Self.storeBE32(&pe, at: Int(Self.helperRVA) + (idx * 4), word)
    }
    let mainWords = Self.buildMainWords(exitOnMagic: exitOnMagic)
    for (idx, word) in mainWords.enumerated() {
      Self.storeBE32(&pe, at: Int(Self.mainRVA) + (idx * 4), word)
    }
    Self.storeBE32(&pe, at: 0x5000, Self.mainVA)
    Self.storeBE32(&pe, at: 0x5004, 1 | ((UInt32(mainWords.count) & 0x3F_FFFF) << 8) | (1 << 30))
    Self.storeBE32(&pe, at: 0x5008, Self.helperVA)
    Self.storeBE32(&pe, at: 0x500C, 1 | ((UInt32(helperWords.count) & 0x3F_FFFF) << 8) | (1 << 30))

    for imp in Self.kernelImports {
      Self.storeBE32(&pe, at: imp.iatRVA, imp.ordinal)
      Self.storeBE32(&pe, at: imp.thunkRVA, (0x01 << 24) | imp.ordinal)
    }
    return pe
  }

  private static func appendImportLibrariesHeader(_ hdr: inout [UInt8]) -> UInt32 {
    let pad = Self.alignUp(hdr.count, to: 4) - hdr.count
    if pad > 0 { hdr.append(contentsOf: repeatElement(0, count: pad)) }
    let libBytes = Array("xboxkrnl.exe".utf8)
    let strTblSize = Self.alignUp(libBytes.count + 1, to: 4)
    let recCount = UInt16(Self.kernelImports.count * 2)
    let entrySize = 0x28 + (Int(recCount) * 4)
    let impTotal = 12 + strTblSize + entrySize
    let impOff = hdr.count
    hdr.append(contentsOf: repeatElement(0, count: impTotal))

    Self.storeBE32(&hdr, at: impOff, UInt32(impTotal))
    Self.storeBE32(&hdr, at: impOff + 4, UInt32(strTblSize))
    Self.storeBE32(&hdr, at: impOff + 8, 1)
    for (idx, ch) in libBytes.enumerated() { hdr[impOff + 12 + idx] = ch }
    let libOff = impOff + 12 + strTblSize
    let verRaw: UInt32 = (2 << 28) | (17_559 << 8)
    Self.storeBE32(&hdr, at: libOff, UInt32(entrySize))
    Self.storeBE32(&hdr, at: libOff + 0x1C, verRaw)
    Self.storeBE32(&hdr, at: libOff + 0x20, verRaw)
    Self.storeBE16(&hdr, at: libOff + 0x26, recCount)
    for (idx, imp) in Self.kernelImports.enumerated() {
      Self.storeBE32(&hdr, at: libOff + 0x28 + (idx * 8), Self.imgBase + UInt32(imp.iatRVA))
      Self.storeBE32(&hdr, at: libOff + 0x28 + (idx * 8) + 4, Self.imgBase + UInt32(imp.thunkRVA))
    }
    return UInt32(impOff)
  }

  static func buildDiscPollingXex(exitOnMagic: UInt32, titleID: UInt32 = 0x584D_0099) -> Data {
    let pe = Self.buildPeImage(exitOnMagic: exitOnMagic)
    var hdr = [UInt8](repeating: 0, count: 24 + (7 * 8))
    func padHeader(to alignment: Int) {
      let target = Self.alignUp(hdr.count, to: alignment)
      if target > hdr.count { hdr.append(contentsOf: repeatElement(0, count: target - hdr.count)) }
    }
    func appendZeros(_ count: Int) -> Int {
      let offset = hdr.count
      hdr.append(contentsOf: repeatElement(0, count: count))
      return offset
    }

    padHeader(to: 4)
    let fmtOff = appendZeros(8)
    Self.storeBE32(&hdr, at: fmtOff, 8)
    let execOff = appendZeros(24)
    Self.storeBE32(&hdr, at: execOff, 0x0909_0909)
    Self.storeBE32(&hdr, at: execOff + 12, titleID)
    hdr[execOff + 18] = 1
    hdr[execOff + 19] = 2

    let peNameBytes = Array("disc_swap_probe.exe".utf8)
    let peNameSize = Self.alignUp(4 + peNameBytes.count + 1, to: 4)
    let peNameOff = appendZeros(peNameSize)
    Self.storeBE32(&hdr, at: peNameOff, UInt32(peNameSize))
    for (idx, ch) in peNameBytes.enumerated() { hdr[peNameOff + 4 + idx] = ch }
    let impOff = Self.appendImportLibrariesHeader(&hdr)

    padHeader(to: 16)
    let secOff = appendZeros(0x184)
    Self.storeBE32(&hdr, at: secOff, 0x184)
    Self.storeBE32(&hdr, at: secOff + 4, Self.imgSize)
    Self.storeBE32(&hdr, at: secOff + 0x110, Self.imgBase)
    Self.storeBE32(&hdr, at: secOff + 0x128, 1)
    padHeader(to: 16)

    let opts: [(UInt32, UInt32)] = [
      (0x0000_03FF, UInt32(fmtOff)), (0x0001_0100, Self.mainVA),
      (0x0001_0201, Self.imgBase), (0x0002_0200, 0x0001_0000),
      (0x0004_0006, UInt32(execOff)), (0x0001_83FF, UInt32(peNameOff)),
      (0x0001_03FF, impOff),
    ]
    Self.storeBE32(&hdr, at: 0, 0x5845_5832)
    Self.storeBE32(&hdr, at: 4, 1)
    Self.storeBE32(&hdr, at: 8, UInt32(hdr.count))
    Self.storeBE32(&hdr, at: 16, UInt32(secOff))
    Self.storeBE32(&hdr, at: 20, UInt32(opts.count))
    for (idx, opt) in opts.enumerated() {
      Self.storeBE32(&hdr, at: 24 + (idx * 8), opt.0)
      Self.storeBE32(&hdr, at: 24 + (idx * 8) + 4, opt.1)
    }
    return Data(hdr + pe)
  }

  static func buildMinimalSingleFileXiso(fileName: String, payload: String) -> Data {
    let sectorSize = 2048
    let rootSector = 34
    let fileSector = 35
    var image = [UInt8](repeating: 0, count: 38 * sectorSize)
    for (idx, ch) in "MICROSOFT*XBOX*MEDIA".utf8.enumerated() {
      image[0x10000 + idx] = ch
      image[0x10000 + 0x7EC + idx] = ch
    }
    Self.storeLE32(&image, at: 0x10000 + 20, UInt32(rootSector))
    Self.storeLE32(&image, at: 0x10000 + 24, UInt32(sectorSize))

    let rootBase = rootSector * sectorSize
    for idx in 0..<sectorSize { image[rootBase + idx] = 0xFF }
    let nameBytes = Array(fileName.utf8)
    let payloadBytes = Array(payload.utf8)
    Self.storeLE16(&image, at: rootBase, 0xFFFF)
    Self.storeLE16(&image, at: rootBase + 2, 0xFFFF)
    Self.storeLE32(&image, at: rootBase + 4, UInt32(fileSector))
    Self.storeLE32(&image, at: rootBase + 8, UInt32(payloadBytes.count))
    image[rootBase + 12] = 0x01
    image[rootBase + 13] = UInt8(nameBytes.count)
    for (idx, ch) in nameBytes.enumerated() { image[rootBase + 14 + idx] = ch }
    for (idx, ch) in payloadBytes.enumerated() { image[(fileSector * sectorSize) + idx] = ch }
    return Data(image)
  }

  static func writeLoopingDisc(to discDir: URL) throws {
    try FileManager.default.createDirectory(at: discDir, withIntermediateDirectories: true)
    let xexData = buildDiscPollingXex(exitOnMagic: magicISO3)
    try xexData.write(to: discDir.appendingPathComponent("default.xex"))
    try Data("DSC1".utf8).write(to: discDir.appendingPathComponent("disc_marker.bin"))
  }

  @MainActor
  static func waitForRunning(_ session: EmulatorSession) async throws {
    for _ in 0..<200 {
      session.refreshTelemetry()
      if session.sessionState == .running { return }
      try await Task.sleep(for: .milliseconds(15))
    }
  }

  @MainActor
  static func waitForStopped(_ session: EmulatorSession) async throws {
    for _ in 0..<200 {
      if !session.isStoppingSession && session.sessionState == .idle { return }
      try await Task.sleep(for: .milliseconds(15))
    }
  }
}

nonisolated final class Sprint9BridgeTests: XCTestCase {
  func testSprint9UmaTextureCacheBudgetScalingAndNullGuards() {
    let gib: UInt64 = 1024 * 1024 * 1024
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(8 * gib), 768)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(12 * gib), 768)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(16 * gib), 1536)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(23 * gib), 1536)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(24 * gib), 2048)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(31 * gib), 2048)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(32 * gib), 3072)
    XCTAssertEqual(xello_recommend_texture_cache_budget_mib(64 * gib), 3072)

    var host = XelloHostTelemetry()
    XCTAssertEqual(xello_query_host_telemetry(&host), 0)
    let liveBudget = xello_recommend_texture_cache_budget_mib(host.memory_size_bytes)
    if host.memory_size_bytes < 16 * gib {
      XCTAssertEqual(liveBudget, 768)
    } else if host.memory_size_bytes < 24 * gib {
      XCTAssertEqual(liveBudget, 1536)
    } else if host.memory_size_bytes < 32 * gib {
      XCTAssertEqual(liveBudget, 2048)
    } else {
      XCTAssertEqual(liveBudget, 3072)
    }

    XCTAssertLessThan(xello_engine_swap_disc(nil, "/tmp"), 0)
    XCTAssertEqual(xello_engine_get_disc_swap_generation(nil), 0)
  }

  private func createDiscSwapFixture(name: String) throws -> DiscSwapFixture {
    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-s9-\(name)-\(UUID().uuidString)", isDirectory: true)
    let disc1Dir = root.appendingPathComponent("Disc1", isDirectory: true)
    let disc2Dir = root.appendingPathComponent("Disc2", isDirectory: true)
    let disc3ISO = root.appendingPathComponent("Disc3.iso")
    let badFile = root.appendingPathComponent("not_a_disc.bin")
    try FileManager.default.createDirectory(at: disc1Dir, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: disc2Dir, withIntermediateDirectories: true)
    let xexData = SyntheticDiscFixtureBuilder.buildDiscPollingXex(
      exitOnMagic: SyntheticDiscFixtureBuilder.magicISO3
    )
    try xexData.write(to: disc1Dir.appendingPathComponent("default.xex"))
    try Data("DSC1".utf8).write(to: disc1Dir.appendingPathComponent("disc_marker.bin"))
    try Data("DSC2".utf8).write(to: disc2Dir.appendingPathComponent("disc_marker.bin"))
    let xisoData = SyntheticDiscFixtureBuilder.buildMinimalSingleFileXiso(
      fileName: "disc_marker.bin",
      payload: "ISO3"
    )
    try xisoData.write(to: disc3ISO)
    try Data("NOT_AN_XBOX360_CONTAINER".utf8).write(to: badFile)
    return DiscSwapFixture(
      root: root,
      disc1Dir: disc1Dir,
      disc2Dir: disc2Dir,
      disc3ISO: disc3ISO,
      badFile: badFile
    )
  }

  func testLiveEngineHandleDiscSwapWhileGuestPollingDDrive() throws {
    let fixture = try createDiscSwapFixture(name: "handle")
    defer { try? FileManager.default.removeItem(at: fixture.root) }

    guard let handle = XelloEngineHandle() else {
      XCTFail("Expected XelloEngineHandle() to initialize cleanly.")
      return
    }
    XCTAssertEqual(handle.discSwapGeneration, 0)
    XCTAssertThrowsError(try handle.swapDisc(path: ""))
    XCTAssertThrowsError(try handle.swapDisc(path: fixture.disc2Dir.path)) { error in
      XCTAssertEqual(
        error as? EngineBridgeError,
        .bridgeCallFailed(operation: "Swap Disc", message: "no_active_session")
      )
    }

    XCTAssertTrue(handle.launchTitleAsync(path: fixture.disc1Dir.path, profilesDir: nil, patchesDir: nil))
    let runDeadline = CFAbsoluteTimeGetCurrent() + 5.0
    while CFAbsoluteTimeGetCurrent() < runDeadline {
      if handle.sessionState == .running, (handle.runtimeSnapshot()?.frameCount ?? 0) >= 3 { break }
      Thread.sleep(forTimeInterval: 0.01)
    }
    XCTAssertEqual(handle.sessionState, .running)
    XCTAssertEqual(handle.discSwapGeneration, 0)

    XCTAssertThrowsError(try handle.swapDisc(path: fixture.badFile.path))
    XCTAssertEqual(handle.sessionState, .running)
    XCTAssertEqual(handle.discSwapGeneration, 0)

    try handle.swapDisc(path: fixture.disc2Dir.path)
    XCTAssertEqual(handle.discSwapGeneration, 1)
    XCTAssertEqual(handle.sessionState, .running)
    XCTAssertTrue(handle.runtimeSnapshot()?.lastError.isEmpty ?? false)

    try handle.swapDisc(path: fixture.disc3ISO.path)
    let idleDeadline = CFAbsoluteTimeGetCurrent() + 5.0
    while CFAbsoluteTimeGetCurrent() < idleDeadline, handle.sessionState != .idle {
      Thread.sleep(forTimeInterval: 0.01)
    }
    XCTAssertEqual(handle.sessionState, .idle)
    XCTAssertTrue(handle.runtimeSnapshot()?.lastError.isEmpty ?? false)
    _ = consume handle
  }

  @MainActor
  private func waitForSessionState(
    _ session: EmulatorSession,
    target: SessionState,
    minFrames: UInt64 = 0
  ) async throws {
    for _ in 0..<300 {
      session.refreshTelemetry()
      if session.sessionState == target, session.runtimeSnapshot.frameCount >= minFrames {
        return
      }
      try await Task.sleep(for: .milliseconds(15))
    }
  }

  @MainActor
  func testEmulatorSessionSwapDiscCommandsAndZeroGameplayGlass() async throws {
    let fixture = try createDiscSwapFixture(name: "session")
    defer { try? FileManager.default.removeItem(at: fixture.root) }

    let capabilities = try HardwareCheck.probe()
    let suite = "com.xello.tests.s9.\(UUID().uuidString)"
    let prefs = AppPreferences(defaults: UserDefaults(suiteName: suite) ?? .standard)
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      bundledProfilesDir: nil,
      userProfilesDir: fixture.root.path,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    let viewport = MetalViewportNSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
    _ = XelloCommands(session: session)

    session.swapDisc(url: fixture.disc2Dir)
    XCTAssertNotNil(session.errorBannerMessage)
    XCTAssertEqual(session.discSwapGeneration, 0)

    session.launchPackage(at: fixture.disc1Dir.path, titleID: 0x584D_0099, fallbackTitle: "Probe")
    try await waitForSessionState(session, target: .running, minFrames: 2)
    XCTAssertEqual(session.sessionState, .running)
    XCTAssertFalse(session.isPausedOverlayMounted)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)

    session.swapDisc(url: fixture.badFile)
    XCTAssertNotNil(session.errorBannerMessage)
    XCTAssertEqual(session.activeDiscPath, fixture.disc1Dir.standardizedFileURL.path)
    XCTAssertEqual(session.discSwapGeneration, 0)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)

    session.swapDisc(url: fixture.disc2Dir)
    XCTAssertNil(session.errorBannerMessage)
    XCTAssertEqual(session.activeDiscPath, fixture.disc2Dir.standardizedFileURL.path)
    XCTAssertEqual(session.discSwapGeneration, 1)
    XCTAssertFalse(session.isPausedOverlayMounted)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)

    session.swapDisc(url: fixture.disc3ISO)
    XCTAssertNil(session.errorBannerMessage)
    try await waitForSessionState(session, target: .idle)
    XCTAssertEqual(session.sessionState, .idle)
    XCTAssertTrue(session.runtimeSnapshot.lastError.isEmpty)
  }
}
