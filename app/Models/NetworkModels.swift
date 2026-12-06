// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

/// Live snapshot of Xbox 360 System Link / Bonjour networking telemetry from `XelloNetworkTelemetry`.
nonisolated struct NetworkTelemetrySnapshot: Equatable, Sendable {
  var mode: NetworkModeOption = .offline
  var initialized = false
  var bonjourActive = false
  var systemLinkPort: UInt16 = 3074
  var localVirtualIPv4: UInt32 = 0
  var discoveredPeerCount: UInt32 = 0
  var activeSocketCount: UInt32 = 0
  var localIPv4Text = "127.0.0.1"
  var serviceType = "_xello-syslink._udp"

  var formattedAddress: String {
    if !localIPv4Text.isEmpty {
      return localIPv4Text
    }
    return mode == .systemLink ? "Pending session" : "127.0.0.1"
  }

  var statusLabel: String {
    if mode == .offline {
      return "Offline"
    }
    if bonjourActive {
      return "Bonjour Active"
    }
    return initialized ? "LAN Ready" : "Standby (Idle)"
  }

  var peerCountLabel: String {
    discoveredPeerCount == 1 ? "1 Peer" : "\(discoveredPeerCount) Peers"
  }

  var compactSummary: String {
    if mode == .offline {
      return "Offline · \(formattedAddress)"
    }
    return "\(statusLabel) · \(formattedAddress):\(systemLinkPort) · \(peerCountLabel)"
  }
}
