// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// AppKit lifecycle delegate ensuring cooperative C++23 engine shutdown on `⌘Q` (HIGH-3).
final class XelloAppDelegate: NSObject, NSApplicationDelegate {
  var onWillTerminate: (() -> Void)?

  func applicationWillTerminate(_ notification: Notification) {
    onWillTerminate?()
  }
}

@main
struct XelloApp: App {
  @NSApplicationDelegateAdaptor(XelloAppDelegate.self) private var appDelegate
  @State private var session: EmulatorSession

  init() {
    // BUG-16: Cold launch stays lightweight on @MainActor (<5 ms, 0 MiB guest UMA).
    // xello_engine_create() defers 512 MiB UMA + Metal 4.1 + AUHAL initialization until
    // background title launch; initial telemetry refresh runs asynchronously after window mount.
    let probeResult: Result<HardwareCapabilities, HardwareFloorError>
    do {
      probeResult = .success(try HardwareCheck.probe())
    } catch let error as HardwareFloorError {
      probeResult = .failure(error)
    } catch {
      probeResult = .failure(.shaderLibraryLoadFailed(description: error.localizedDescription))
    }
    _session = State(initialValue: EmulatorSession(probeResult: probeResult))
  }

  var body: some Scene {
    WindowGroup("Xello") {
      XelloRootSceneView(session: session)
        .frame(minWidth: 760, minHeight: 520)
        .onAppear {
          let targetSession = session
          appDelegate.onWillTerminate = { [weak targetSession] in
            targetSession?.shutdownSynchronously()
          }
        }
        .onOpenURL { url in
          session.handleOpenURL(url)
        }
        .task {
          session.handleCommandLineArguments()
        }
    }
    .defaultSize(width: 1120, height: 720)
    .commands {
      XelloCommands(session: session)
    }

    Settings {
      if session.isHardwareSupported {
        SettingsRootView(session: session)
      } else if let error = session.hardwareFloorError {
        UnsupportedHardwareView(error: error)
      }
    }
  }
}

/// Root scene router enforcing strict mutual exclusion between `Operate` (Library)
/// and `Experience` (edge-to-edge Metal 4.1 viewport) surfaces.
struct XelloRootSceneView: View {
  @Bindable var session: EmulatorSession

  var body: some View {
    Group {
      if let error = session.hardwareFloorError {
        UnsupportedHardwareView(error: error)
      } else if session.isInExperienceMode {
        EmulationViewportContainer(session: session)
      } else {
        GameLibraryView(session: session)
      }
    }
    .sheet(isPresented: $session.isDiagnosticsPresented) {
      if let caps = session.hardwareCapabilities {
        HardwareDiagnosticsView(
          capabilities: caps,
          performanceTelemetry: session.performanceTelemetry
        ) {
          session.isDiagnosticsPresented = false
        }
      }
    }
  }
}
