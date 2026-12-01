// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

@main
struct XMetalApp: App {
  @State private var session: EmulatorSession

  init() {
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
    WindowGroup("X-Metal") {
      XMetalRootSceneView(session: session)
        .frame(minWidth: 760, minHeight: 520)
        .onOpenURL { url in
          session.handleOpenURL(url)
        }
        .task {
          session.handleCommandLineArguments()
        }
    }
    .defaultSize(width: 1120, height: 720)
    .commands {
      XMetalCommands(session: session)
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
struct XMetalRootSceneView: View {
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
