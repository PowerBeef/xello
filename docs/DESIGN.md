---
name: Xello
description: Native macOS 27 Liquid Glass design system for Apple Silicon Xbox 360 emulation, enforcing strict Operate vs. Experience separation and zero gameplay glass GPU overhead.
colors:
  accent-primary: "#107C10"
  accent-primary-dark: "#34B34C"
  accent-tint-glass: "#196C2E"
  surface-window-light: "#F5F5F7"
  surface-window-dark: "#16171A"
  surface-sidebar-light: "#EBECEF"
  surface-sidebar-dark: "#1D1F24"
  surface-elevated-light: "#FFFFFF"
  surface-elevated-dark: "#24272E"
  surface-viewport: "#000000"
  text-primary-light: "#14161A"
  text-primary-dark: "#F2F4F8"
  text-secondary-light: "#4B5160"
  text-secondary-dark: "#A6AEBE"
  border-subtle-light: "#D5D9E2"
  border-subtle-dark: "#323743"
  status-success: "#147A31"
  status-warning: "#945600"
  status-error: "#C41E2A"
  status-info: "#085EC4"
typography:
  headline:
    fontFamily: "SF Pro, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "20px"
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: "-0.02em"
  title:
    fontFamily: "SF Pro, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.33
    letterSpacing: "-0.01em"
  body:
    fontFamily: "SF Pro, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0em"
  label:
    fontFamily: "SF Pro, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "11px"
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: "0.01em"
  mono-telemetry:
    fontFamily: "SF Mono, ui-monospace, Menlo, monospace"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: "0em"
rounded:
  xs: "6px"
  sm: "10px"
  md: "14px"
  lg: "18px"
  pill: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  xxl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.accent-primary}"
    textColor: "#FFFFFF"
    typography: "{typography.body}"
    rounded: "{rounded.pill}"
    padding: "8px 16px"
  button-secondary:
    backgroundColor: "{colors.surface-elevated-dark}"
    textColor: "{colors.text-primary-dark}"
    typography: "{typography.body}"
    rounded: "{rounded.pill}"
    padding: "8px 14px"
  library-tile:
    backgroundColor: "{colors.surface-elevated-dark}"
    textColor: "{colors.text-primary-dark}"
    typography: "{typography.title}"
    rounded: "{rounded.md}"
    padding: "10px"
  hud-panel:
    backgroundColor: "{colors.surface-sidebar-dark}"
    textColor: "{colors.text-primary-dark}"
    typography: "{typography.body}"
    rounded: "{rounded.lg}"
    padding: "20px"
  telemetry-pill:
    backgroundColor: "{colors.surface-sidebar-dark}"
    textColor: "{colors.text-primary-dark}"
    typography: "{typography.mono-telemetry}"
    rounded: "{rounded.pill}"
    padding: "6px 12px"
---

# Design System: Xello

> **Normative Contract for Phase 9 (`XelloApp` & `tests/ui/`):**  
> This document defines the visual language, verified macOS 27 Liquid Glass API usage, `Operate` vs. `Experience` surface separation, accessibility/contrast rules, and the **exact Menu-Bar + `accessibilityIdentifier` contract** shared between Wave 9B (`app/`) and Wave 9C (`tests/ui/` `cua-driver` automated GUI QA). Every Apple API symbol below is verified directly against **`MacOSX27.2.sdk`** (`SwiftUI.swiftinterface`, `SwiftUICore.swiftinterface`, `AppKit/NSGlassEffectView.h`, `GameController/GCControllerHomeButtonSettingsManager.h`) and Xcode 27.2's bundled Liquid Glass documentation.

---

## Overview

**Creative North Star: "The Precision Console Instrument"**

Xello looks and behaves like a machined Apple Silicon hardware instrument built by engineers who revere Xbox 360 preservation. It rejects both extremes of emulator UI design: it is neither a cluttered cross-platform developer dump of unaligned checkboxes nor a neon-drenched "gamer" skin full of glowing halos and decorative glass. Every surface obeys strict functional restraint in `Operate` mode — native macOS 27 `NavigationSplitView`, Liquid Glass sidebar and toolbar chrome, quiet semantic neutrals, crisp SF Pro typography, and rock-steady tabular telemetry — and steps completely out of the frame in `Experience` mode so the Xbox 360 title's Metal 4.1 framebuffer commands 100% of the display and GPU budget.

When the user pauses or presses the Xbox Guide button, Liquid Glass serves its authentic architectural purpose: a compact, tactile optical lens floating cleanly above the frozen game frame, grouped inside a single glass container so controls refract the artwork underneath without cluttering the viewport, and immediately **unmounted from the view hierarchy** the millisecond gameplay resumes.

**Key Characteristics:**
- **Strict Dual-Mode Discipline:** `Operate` mode (Library, Per-Game Inspector, Settings, Hardware Diagnostics) prioritizes scanability, native macOS affordances, and density; `Experience` mode (Active Emulation Viewport) delivers an edge-to-edge black-backed `CAMetalLayer` with zero visible chrome and zero mounted glass layers during active play.
- **Restrained Signal Palette:** System semantic neutrals carry 90%+ of every `Operate` view; a single heritage console-green accent (`#107C10` Light / `#34B34C` Dark) signals primary Play/Resume actions and active selection — never decorative washes.
- **Zero-Jitter Technical Readouts:** Every FPS counter, frametime millisecond, TitleID hex (`4D530919`), cache size MiB, and audio latency value uses `.monospacedDigit()` or `SF Mono` so live telemetry never twitches horizontally.
- **Verified macOS 27 Liquid Glass Craft:** Uses only `MacOSX27.2.sdk`-verified SwiftUI and AppKit Liquid Glass APIs with full automatic fallbacks for Reduce Transparency, Reduce Motion, and Increased Contrast.

---

## Colors

Xello adopts macOS 27 adaptive semantic materials and neutrals as its foundation, anchored by a restrained Xbox-heritage emerald accent and unambiguous status tokens that exceed WCAG AA (`>= 4.5:1`) in Light, Dark, and Increased Contrast modes.

### Primary
- **Console Emerald — Light** (`#107C10` · contrast `5.37:1` with `#FFFFFF`, `4.54:1` on Light Sidebar): Primary action tint for Play buttons, active Resume controls, selected library badges, and focused confirmation states in Light appearance.
- **Console Emerald — Dark** (`#34B34C` · contrast `6.57:1` on Dark Window, `5.48:1` on Dark Elevated; pair filled primary buttons with `#FFFFFF` label on `#196C2E` at `6.51:1`): Primary accent in Dark appearance, calibrated to remain vibrant without neon glare against dark macOS surfaces.
- **Liquid Glass Interactive Tint** (`#196C2E` applied via `.tint(_:)` on `.buttonStyle(.glassProminent)` or `NSGlassEffectView.tintColor`, `6.51:1` with `#FFFFFF` label): Reserved strictly for the single highest-priority CTA inside a glass cluster (e.g., **Resume** in Quick Pause or **Launch** in the toolbar).

### Semantic Status
- **Verified / Active (`status-success`, `#147A31` Light [`4.61:1` on Sidebar / `5.00:1` on Window] · `#3FB950` Dark [`5.89:1` on Elevated]):** Hardware floor pass (`Apple9 + Metal 4`), controller connected, `Guide Button: Defer to App`, warm AOT/shader cache hit, AUHAL workgroup joined.
- **Advisory / Escalated (`status-warning`, `#945600` Light [`4.95:1` on Sidebar / `5.37:1` on Window] · `#D29922` Dark [`5.92:1` on Elevated]):** Guide button intercepted by macOS (`System Default`), eDRAM Tier-B ROV escalation active, opt-in `Frame Interpolation` caveat, missing optional cover art.
- **Error / Blocked (`status-error`, `#C41E2A` Light [`4.98:1` on Sidebar] · `#FF6B63` Dark [`5.36:1` on Elevated]):** Unsupported hardware (`< Apple9` or missing Metal 4), missing `XelloShaders.metallib`, unreadable/corrupt container, failed settings launch.
- **Informational (`status-info`, `#085EC4` Light [`5.22:1` on Sidebar] · `#58A6FF` Dark [`5.92:1` on Elevated]):** Background `@concurrent` library scan in progress, background Tier-2 AOT / `MTL4Compiler` Efficiency-core activity, `Apple10`/`Apple11` Neural Accelerator availability.

### Neutral
- **Window Canvas (`surface-window-light` / `surface-window-dark`):** Native macOS window background (`Color(nsColor: .windowBackgroundColor)`) providing the quiet base layer for the Library grid and Settings forms.
- **Secondary Chrome Layer (`surface-sidebar-light` / `surface-sidebar-dark`):** Native macOS sidebar, inspector, and grouped form surface (`Color(nsColor: .controlBackgroundColor)` / `.underPageBackgroundColor`), cleanly separating navigation and metadata from the primary content canvas.
- **Elevated Tile & Input Surface (`surface-elevated-light` / `surface-elevated-dark`):** Subtle tonal lift for library cover-art frames, TOML editor wells, and controller slot tiles.
- **Viewport Canvas (`surface-viewport`, `#000000`):** Pure black backing behind the `CAMetalLayer` viewport so 16:9 letterbox/pillarbox bars vanish completely on Mini-LED XDR and OLED displays.
- **Primary & Secondary Ink (`text-primary-*` / `text-secondary-*`):** Native `.primary` and `.secondary` semantic text colors guaranteeing `>= 7:1` primary and `>= 4.5:1` secondary contrast; when Increased Contrast (`colorSchemeContrast == .increased`) is active, step secondary labels and control borders up to high-contrast semantic equivalents.

### Named Rules
- **The Ten-Percent Accent Rule.** Console Emerald appears on at most 10% of any `Operate` screen — strictly primary actions, active selections, and positive status dots. Never flood headers, cards, or inactive badges with saturated green.
- **The Zero-Gray-on-Tint Rule.** On tinted glass or colored status pills, secondary text derives from the pill's foreground ink (at accessible contrast `>= 4.5:1`), never neutral mid-gray.
- **The System-Adaptive Contrast Rule.** Never hardcode dark-only or light-only text colors inside `Operate` views; bind semantic SwiftUI `Color` / `NSColor` roles and verify `>= 4.5:1` across Light, Dark, and Increased Contrast modes.

---

## Typography

**Primary UI Font:** `SF Pro` (Apple system sans — `.system(...)` / standard macOS SwiftUI semantic text styles).  
**Technical Telemetry & Code Font:** `SF Mono` (`.system(..., design: .monospaced)`) + `.monospacedDigit()` on all dynamic numeric text.

**Character:** One authoritative native sans family carries every heading, label, button, sidebar item, and form row with crisp macOS familiarity (`Operate` mode principle: zero display-font costumes). `SF Mono` and tabular digits appear strictly where technical data, hex identifiers, TOML keys, or live measurements earn fixed-width alignment.

### Hierarchy (Fixed Native Scale — Never Fluid Clamp)
- **Window / Empty-State Headline** (`SF Pro Semibold`, `20pt`, line-height `25pt`, tracking `-0.02em` — SwiftUI `.title2.weight(.semibold)`): Primary screen headings, Quick Pause game title, and empty/error state titles.
- **Section / Card Title** (`SF Pro Semibold`, `15pt`, line-height `20pt`, tracking `-0.01em` — SwiftUI `.headline`): Library tile titles, inspector title header, Settings group headers.
- **Body & Controls** (`SF Pro Regular / Medium`, `13pt`, line-height `19pt` — SwiftUI `.body` / `.callout`): Native macOS body copy, form labels, picker options, buttons, and menu items. Prose descriptions (such as compatibility profile notes and error recovery explanations) stay within `65–75ch` max measure.
- **Metadata & Supporting Labels** (`SF Pro Medium`, `11pt`, line-height `15pt` — SwiftUI `.caption` / `.subheadline`): Disc format tags (`XGD3`, `XISO`, `ZAR`, `STFS`), helper text under toggles, keyboard shortcut hints.
- **Telemetry & Identifiers** (`SF Mono Medium`, `11–12pt`, tabular figures — `.font(.system(.caption, design: .monospaced)).monospacedDigit()`): TitleID hex (`4D530919`), FPS (`60.0 fps`), frametime (`16.67 ms`), eDRAM mode/tier (`Tier-A` / `Tier-B`), RSS (`2.14 GiB`), audio latency (`5.33 ms`), CVar keys (`gpu.edram_mode`), and TOML override source.

### Named Rules
- **The No-Eyebrow Rule.** Never place an uppercase kicker or eyebrow label above a heading. Let the heading carry its own hierarchy directly.
- **The Tabular Numerals Rule.** Every live counter, metric, percentage, latency value, memory size, and hexadecimal identifier MUST apply `.monospacedDigit()` (or `.monospaced()` for hex/TOML) so live telemetry never causes horizontal layout jitter.
- **The Earned Monospace Rule.** Use `SF Mono` exclusively for real code, TOML keys, TitleIDs, hex addresses, and telemetry — never as decorative styling on prose headings or standard buttons.

---

## Layout

### Dual-Mode Surface Architecture (`Operate` vs. `Experience`)

Xello partitions every window and view into exactly one of two mutually exclusive modes:

| Surface | Mode | Window / Container | Liquid Glass Policy |
| :--- | :--- | :--- | :--- |
| **Game Library & Sidebar** | `Operate` | Single-instance `Window("Xello", id: "main")` (`NavigationSplitView`, default `1120 × 720`, min `760 × 520`; closing the main window immediately invokes `session.stop()` so zero zombie audio/GPU remains) | Standard macOS 27 sidebar + toolbar glass via `NavigationSplitView` + `.backgroundExtensionEffect()` + `.scrollEdgeEffectStyle(.soft, for: .top)`. Zero glass on grid cards or form rows. |
| **Per-Game Inspector & TOML Editor** | `Operate` | Trailing `.inspector(isPresented:)` column (`minWidth: 280`, `idealWidth: 320`, `maxWidth: 400`) inside the Library window | Standard native inspector chrome; solid grouped controls, Save Data (`content/<XUID>/<TitleID>/00000001/`) + STFS DLC/TU sections, and inline TOML code well. |
| **Settings Window (`⌘,`)** | `Operate` | Native macOS `Settings` scene (`TabView`, `560 × 540` adaptive height per tab) | Standard macOS 27 Settings toolbar tabs + `.formStyle(.grouped)`. Zero decorative custom glass inside form rows. |
| **Hardware Diagnostics (`⌥⌘D`)** | `Operate` | Native sheet (`diagnostics.sheet`, `560 × 540`) or dedicated utility view | Native sheet chrome + `.formStyle(.grouped)` matching existing `HardwareStatusView` structure. |
| **Active Gameplay Viewport** | `Experience` | Edge-to-edge Metal 4.1 `CAMetalLayer` hosted via `NSViewRepresentable` (in main window or dedicated full-screen Space) | **ZERO mounted Liquid Glass views.** All `.glassEffect()` overlays MUST be completely unmounted (`if isPausedOverlayMounted`) while unpaused. |
| **Quick Pause / Xbox Guide Overlay** | `Experience` (Paused Overlay) | Centered floating glass surface over the paused `CAMetalLayer` frame, wrapped in `GlassEffectContainer(spacing: 8)` with distinct `Glass.regular` capsules (no `.glassEffectUnion` merge; zero AppKit glass badge) | Mounted **only** while paused/summoned. Unmounted immediately on Resume or Stop. |
| **Performance HUD Pill** | `Experience` (Opt-In Overlay) | Top-trailing compact floating capsule (`telemetry-pill`), opt-in via `Emulation > Toggle Performance HUD` (`⌥⌘H`) | Off by default (`telemetry.hud_enabled = false`). Uses non-glass `DesignTokens.opaqueOverlaySurface` so **0% Liquid Glass GPU compositing** runs during active gameplay even when enabled. |

### Spatial Grid, Spacing Rhythm & Responsive Breakpoints
- **Base Grid:** `4pt` micro-unit (`4 / 8 / 12 / 16 / 24 / 32pt` scale). Tight internal grouping (`6–8pt`), generous inter-section separation (`20–24pt`), and always more vertical space above a section heading than below it (`20pt` top / `8pt` bottom).
- **Library Cover-Art Grid (`library.grid`):** Responsive `LazyVGrid` with `GridItem(.adaptive(minimum: 168, maximum: 210), spacing: 16)` and `20pt` outer padding. Preserves Xbox 360 box-art aspect ratio (`2:2.82`, approximately `1:1.41`) inside clipped `14pt` frames with crisp title + monospace TitleID + container format footer directly beneath.
- **Structural Responsiveness:**
  - **Compact Width (`760–960pt`):** Sidebar auto-collapses or overlays cleanly via `NavigationSplitView`; Inspector opens on demand without crushing grid columns below 2 across.
  - **Standard Width (`961–1360pt`):** Sidebar (`220pt`) + 3–4 column Library grid + optional `320pt` trailing Inspector.
  - **Wide / Studio Display (`> 1360pt`):** 4–6 column Library grid with generous breathing room; Settings and Diagnostics remain comfortably bounded (`560pt` max form measure) rather than stretching controls edge-to-edge.

---

## Elevation & Depth

Xello combines **flat tonal layering** inside `Operate` mode with **authentic optical Liquid Glass** strictly for floating navigation chrome and summonable `Experience` overlays.

- **Layer 0 — Ground (`Operate` Canvas / `Experience` `#000000` Viewport):** Flat, zero drop shadows.
- **Layer 1 — Contained Surfaces (`Operate` Tiles, Grouped Form Sections, Code Wells):** Separated by subtle tonal delta + crisp `1px` hairline border (`border-subtle-*`, `0.5pt` on Retina), not heavy drop shadows. Hovering a library tile lifts cleanly via subtle scale (`1.015`, `150 ms` ease-out — disabled under Reduce Motion) and a soft directional shadow (`y: 6pt, blur: 16pt, black @ 18%`).
- **Layer 2 — Floating Navigation Chrome (`Operate` Sidebar & Toolbar):** Native macOS 27 Liquid Glass managed automatically by `NavigationSplitView`, `.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle(_:for:)`, and `ToolbarSpacer`.
- **Layer 3 — Summonable Floating Overlays (`Experience` Quick Pause & Opt-In Performance HUD):** Optical Liquid Glass rendered strictly via `GlassEffectContainer(spacing:)` (SwiftUI) and `NSGlassEffectContainerView` + `NSGlassEffectView` (AppKit) so WindowServer batches all glass siblings in a single compositing pass.

### Named Rules
- **The Zero-Gameplay-Glass Rule (Hard Hardware Budget Invariant).** Per Apple's `AppKit-Implementing-Liquid-Glass-Design.md` (*"Liquid Glass effects require significant GPU resources"*), **zero** `NSGlassEffectView` or `.glassEffect()` views may remain mounted in the view hierarchy during active unpaused gameplay. Never "hide" an overlay with `.opacity(0)` or `alphaValue = 0` alone — conditionally remove the SwiftUI subtree (`if session.isPauseOverlayVisible`) and call `removeFromSuperview()` on AppKit glass containers so `MTL4CommandQueue` experiences **0% Liquid Glass GPU compositing overhead**.
- **The Single-Container Batching Rule.** Whenever two or more Liquid Glass controls appear together (Quick Pause action bar + status strip), wrap them inside a single `GlassEffectContainer(spacing:)` (SwiftUI) or `NSGlassEffectContainerView` (AppKit) to minimize GPU rendering passes and enable smooth shape morphing.
- **The No-Nested-Glass Rule.** Never stack a `.glassEffect()` view inside another `.glassEffect()` container surface, and never nest cards inside cards.

---

## Shapes

- **Concentric Geometry:** Corner radii nest concentrically (`outerRadius = innerRadius + insetPadding`).
  - `18pt` (`rounded.lg`) — Quick Pause floating glass panel (`in: .rect(cornerRadius: 18)` / `glassView.cornerRadius = 18.0`).
  - `14pt` (`rounded.md`) — Library cover-art frame containers and inspector preview artwork.
  - `10pt` (`rounded.sm`) — Grouped TOML editor wells, controller slot tiles, and inner glass badges (`18pt - 8pt`).
  - `6pt` (`rounded.xs`) — Format chips (`XGD3`, `ZAR`, `STFS`), TitleID tags, and keyboard keycaps.
  - `Capsule` (`rounded.pill`) — Liquid Glass action buttons (`.buttonStyle(.glass)` / `.buttonStyle(.glassProminent)`), search bar, and floating Performance HUD pill.
- **Iconography:** Exclusively **SF Symbols** rendered at a uniform weight (`.medium` in toolbars/HUD, `.regular` in form rows and empty states). Zero Unicode characters or emoji standing in for icons.

---

## Verified macOS 27 Liquid Glass API Contract

> **SDK Ground-Truth Check (`MacOSX27.2.sdk` vs. Xcode 27.2 AdditionalDocumentation):**  
> Before implementing Wave 9B (`app/`), engineers MUST use the exact verified symbols below. Two symbols referenced in early beta prose of `SwiftUI-Implementing-Liquid-Glass-Design.md` — **`.scrollExtensionMode(.underSidebar)`** and **`glassEffect(_:in:isEnabled:)`** — **do NOT exist in `MacOSX27.2.sdk`** and will fail compilation if used. Use the verified `MacOSX27.2.sdk` replacements listed in the table below.

| Capability | Verified `MacOSX27.2.sdk` API Signature | Approved Usage in `XelloApp` |
| :--- | :--- | :--- |
| **SwiftUI Glass Surface** | `View.glassEffect(_ glass: Glass = .regular, in shape: some Shape = DefaultGlassEffectShape()) -> some View` (`SwiftUICore.swiftinterface:3085`) | Quick Pause HUD container (`in: .rect(cornerRadius: 18)`), Performance HUD capsule (`in: .capsule`), interactive glass pills via `Glass.regular.interactive()` / `.tint(_:)`. Use `Glass.identity` or conditional view removal instead of non-existent `isEnabled:`. |
| **SwiftUI Glass Value Type** | `Glass.regular`, `Glass.clear`, `Glass.identity`, `.tint(_ color: Color?)`, `.interactive(_ isEnabled: Bool = true)` (`SwiftUICore.swiftinterface:7422-7435`) | `.regular.interactive()` on interactive HUD clusters; `.regular.tint(...)` for primary Resume prominence; `.identity` when Reduce Transparency requires solid fallback. |
| **SwiftUI Glass Batch Container** | `GlassEffectContainer(spacing: CGFloat? = nil) { ... }` (`SwiftUICore.swiftinterface:11708-11716`) | Wraps Quick Pause HUD action buttons and expandable Performance HUD pill (`spacing: 16`) for single-pass compositing and smooth morphing. |
| **SwiftUI Glass Morph & Union** | `@Namespace` + `View.glassEffectID(_ id:, in:)` (`:22766`) + `View.glassEffectUnion(id:namespace:)` (`:12829`) + `View.glassEffectTransition(.matchedGeometry \| .materialize \| .identity)` (`:3530-3545`) | Smooth morph between compact Pause bar and expanded HUD / Settings quick actions; switches to `.glassEffectTransition(.identity)` under `accessibilityReduceMotion`. |
| **SwiftUI Glass Buttons** | `.buttonStyle(.glass)` (`GlassButtonStyle`, `SwiftUI.swiftinterface:1758`) · `.buttonStyle(.glassProminent)` (`GlassProminentButtonStyle`, `:4706`) | Quick Pause secondary actions (`Reset`, `Settings`, `Stop`) use `.buttonStyle(.glass)`; primary `Resume` action uses `.buttonStyle(.glassProminent)`. |
| **Sidebar Background Extension** | `View.backgroundExtensionEffect()` / `View.backgroundExtensionEffect(isEnabled: Bool)` (`SwiftUI.swiftinterface:16025-16028`) | Applied to Library detail background inside `NavigationSplitView` so subtle backdrop/hero artwork extends seamlessly under the floating macOS 27 Liquid Glass sidebar (replaces absent `.scrollExtensionMode(.underSidebar)`). |
| **Scroll Edge Blending** | `View.scrollEdgeEffectStyle(_ style: ScrollEdgeEffectStyle?, for edges: Edge.Set)` — `.automatic`, `.hard`, `.soft` (`SwiftUI.swiftinterface:16100-16119`) | Applied to Library `ScrollView` (`scrollEdgeEffectStyle(.soft, for: .top)`) so cover-art tiles dissolve cleanly beneath the macOS 27 floating glass toolbar. |
| **Toolbar Cluster Spacing** | `ToolbarSpacer` (`SwiftUI.swiftinterface:29653`) | Separates Add Folder / Open Game controls from Search and Diagnostics actions into distinct macOS 27 glass toolbar capsules. |
| **AppKit Glass View** | `NSGlassEffectView` (`NSGlassEffectView.h:24-47`): `contentView`, `cornerRadius`, `tintColor`, `style` (`.regular` / `.clear`), **`effectIsInteractive: Bool`** *(new in `macos(27.0)`!)* | AppKit-hosted overlay over the `NSViewRepresentable` `CAMetalLayer` host when rendering native AppKit pause/guide chrome. **Only place content inside `contentView`** (never arbitrary subviews). Set `effectIsInteractive = true` for interactive HUD containers. |
| **AppKit Glass Batch Container** | `NSGlassEffectContainerView` (`NSGlassEffectView.h:53-66`): `contentView`, `spacing` | Hosts sibling `NSGlassEffectView` panels over the `CAMetalLayer` NSView; completely removed via `removeFromSuperview()` whenever gameplay is active and unpaused. |
| **macOS 27 Guide Button Settings** | `GCControllerHomeButtonSettingsManager` (`GCControllerHomeButtonSettingsManager.h:117-153`), bridged cleanly via `xello_engine_query_guide_button_action` & `xello_engine_open_guide_button_settings` | Live status readout + one-click `"Open Controller Settings"` button in Settings > Input (`GCControllerHomeButtonSettingsCustomizeInAppActionActivity`). Note SDK constraint (`:113-114`): operations require a connected controller. |

---

## Components

Every interactive component specifies **all seven states** (`default`, `hover`, `focus`, `active`, `disabled`, `loading`, `error`) and respects macOS keyboard focus rings, VoiceOver labels, and system accessibility overrides.

### 1. Game Library (`Operate` Mode — `app/Views/Library/`)
- **Structure:** `NavigationSplitView` with:
  - **Sidebar:** Smart collections (`All Games`, `Recently Played`, `Multi-Disc`, `Custom Overrides`), configured read-only Library folders with reveal-in-Finder context action, and a footer hardware-tier status badge (`Apple11 · Metal 4.1`).
  - **Toolbar:** Leading sidebar toggle + `Add Games Folder` (`library.addFolderButton`, `⇧⌘O`), `ToolbarSpacer`, searchable field (`library.search`, `⌘F`), Inspector toggle, and `Show Hardware Diagnostics` button (`⌥⌘D`).
  - **Content Canvas (`library.grid`):** Responsive cover-art grid using `.backgroundExtensionEffect()` on its detail container and `.scrollEdgeEffectStyle(.soft, for: .top)` on the `ScrollView`. Each tile displays box art (or a clean geometric typographic fallback monogram with disc format badge when a title has no embedded artwork — never broken image boxes), title (2-line clamp), monospace TitleID (`4D530919`), format tag (`XGD3`, `XISO`, `ZAR`, `STFS`, `GOD`), and a hover/selected quick-launch control (`library.launchButton`).
- **Required States:**
  - **Empty (`library.emptyState`):** Native `ContentUnavailableView` with custom action group — headline `"No Xbox 360 Titles Yet"`, clear explanation that folders are mounted strictly read-only, supported container list (`.iso`, `.zar`, STFS, GOD, `default.xex`), primary `"Add Games Folder…"` button (`library.addFolderButton`), and secondary `"Open Game…"` button.
  - **Loading / Scanning:** Structured **skeleton placeholder tiles** matching exact box-art geometry (subtle opacity pulse disabled under Reduce Motion) plus a non-blocking status bar progress indicator — never a centered blocking spinner over empty white space.
  - **Search No-Match:** `ContentUnavailableView.search(text: searchQuery)` with a one-click `"Clear Search"` action.
  - **Corrupt / Unreadable Title Error:** Non-blocking inline banner naming the exact file and parser failure (e.g., `"Invalid GDFX volume descriptor in disc.iso — verify dump integrity or choose another image"`) with a dismiss action.

### 2. Per-Game Inspector & TOML Override Editor (`Operate` Mode — `app/Views/Library/`)
- **Character:** Dense, calm, scannable metadata and override workbench anchored in a native trailing `.inspector` pane (`library.inspector`) — avoiding modal interruption for routine per-game inspection.
- **Sections:**
  1. **Title Header:** Artwork thumbnail, title name, monospace TitleID (`4D530919`), detected container format & partition offset (e.g., `Redump XGD3 · 0x02080000`), disc count/pairing info, and primary **Play** button (`library.launchButton`).
  2. **Compatibility Profile:** Displays bundled `profiles/<TitleID>.toml` engine notes (e.g., Blam! 7e3 HDR / eDRAM aliasing / 2-disc layout) and active CVar precedence indicator (`Profile Override` vs. `Global Default`).
  3. **Quick Overrides:** Scoped per-TitleID pickers for `gpu.edram_mode` (`Inherit Global`, `Auto`, `Tier-A`, `Tier-B`), `gpu.upscaler`, `gpu.hdr_edr`, `memory.protect_zero`, and `apu.force_stereo`, backed by an expandable `SF Mono` TOML editor with live parse validation (inline error highlight with exact line number on syntax error; `"Reset to Default Profile"` recovery button).

### 3. Settings Window (`Operate` Mode — `app/Views/Settings/`)
Native macOS `Settings` scene (`⌘,`) with four concise, icon-labeled `TabView` panes using `.formStyle(.grouped)`:

| Tab | Accessibility ID | Controls & Live `XelloBridge` / CVar Bindings |
| :--- | :--- | :--- |
| **Graphics** | `settings.tab.graphics` | - **MetalFX 4.1 Upscaler** (`settings.upscalerPicker`): Segmented/menu picker (`Off`, `Spatial (Recommended)`, `Temporal`) -> `xello_engine_set_upscaler_mode` (`XelloUpscalerMode`) / `gpu.upscaler`.<br>- **MetalFX Frame Interpolation** (`settings.frameInterpToggle`): Opt-in toggle with honest 1-line helper note about HUD/fast-motion ghosting -> `xello_engine_set_frame_interpolation`.<br>- **Neural Optical Flow (Apple M5/M6)** (`settings.neuralOpticalFlowToggle`): Picker (`Auto`, `Off`, `MXFP8`, `MXFP4`) driving inline GPU MXFP8/MXFP4 `MTLTensor` motion vectors + reactive mask for `MTL4FXFrameInterpolator` (zero-cost bypass on M3/M4 `Apple9`) -> `xello_engine_set_neural_optical_flow` / `gpu.neural_optical_flow`.<br>- **Native EDR / HDR Output** (`settings.hdrToggle`): Toggle + live `max_edr_headroom` readout (e.g., `3.19× XDR`) -> `xello_engine_set_hdr_edr` / `gpu.hdr_edr`.<br>- **Target Frame Rate (ProMotion VRR)** (`settings.targetFpsPicker`): `30 Hz`, `60 Hz`, `120 Hz`, `Uncapped` -> `xello_engine_set_target_fps` / `gpu.target_fps`.<br>- **10 MiB eDRAM Mode** (`settings.edramModePicker`): `Auto (TBDR + ROV Escalation)`, `Tier-A (Native TBDR)`, `Tier-B (Bit-Exact ROV)` -> `gpu.edram_mode`.<br>- **Internal Resolution Scale** (`settings.resolutionScalePicker`): `1× (720p)`, `2× (1440p)`, `3× (2160p)` -> `gpu.resolution_scale`. |
| **Audio** | `settings.tab.audio` | - **AUHAL Real-Time Output Status:** Live tabular readouts from `xello_engine_get_audio_telemetry` (`latency_ms`, `hardware_buffer_frames` @ 48 kHz, `workgroup_joined`, `work_interval_active`, `xma_contexts_active`, `underruns`).<br>- **Force Stereo Downmix (5.1 -> 2.0 via `vDSP`)** (`settings.audioForceStereoToggle`) -> `xello_engine_set_audio_force_stereo` / `apu.force_stereo`.<br>- **Mute Audio** (`settings.audioMuteToggle`) -> `xello_engine_set_audio_muted` / `apu.mute`. |
| **Input** | `settings.tab.input` | - **4-Player Controller Grid:** Heap-free `InlineArray<4, ControllerSlot>` displaying live `xello_engine_get_controller_info(0..3)` — vendor/category, connection state, battery percentage (`.monospacedDigit()`), dual-handle `GCDeviceHaptics` / Impulse / Adaptive trigger capability chips, and Keyboard Fallback badge.<br>- **Dual-Motor Rumble Toggle & Test** (`settings.rumbleToggle` -> `hid.rumble`, plus **`"Test Rumble"`** button `settings.testRumbleButton` -> `xello_engine_test_controller_rumble`).<br>- **Anti-Drift Deadzones (Optional, `0%–25%`):** Default **`0%`** (raw 1:1 hardware passthrough so games apply native deadzones) with optional per-axis sliders for **Left Stick** (`settings.leftDeadzoneSlider` -> `hid.left_deadzone`), **Right Stick** (`settings.rightDeadzoneSlider` -> `hid.right_deadzone`), and **Triggers** (`settings.triggerThresholdSlider` -> `hid.trigger_threshold`).<br>- **macOS 27 Xbox Guide Button Section:** Displays live `xello_engine_query_guide_button_action` state (`Defer to App` [green], `System Default` [amber warning], `Disabled` [neutral], `Unavailable / No Controller` [neutral]) alongside a one-click **`"Open Controller Settings"`** button (`settings.guideButtonSettings`) invoking `xello_engine_open_guide_button_settings`. If no controller is connected, clearly states the macOS 27 prerequisite (*"Connect a game controller to customize Guide button routing in System Settings"*); if opening returns an error, displays the exact localized recovery message inline. |
| **System & Caches** | `settings.tab.system` | - **Tier-2 AOT Cache (`.xlaot`):** Toggle (`cpu.tier2_aot`), warm-load timing (`aot_warm_load_ms`), cached function count (`aot_active_functions`), gameplay W^X toggle counter (`aot_gameplay_wx_toggles`), disk size, and **`"Clear AOT Cache"`** button (`settings.clearAotCacheButton`) with confirmation.<br>- **Metal 4.1 Shader Archive (`MTL4Archive`):** Toggle (`gpu.shader_cache`), archive load timing (`shader_archive_load_ms`), on-disk size (`shader_archive_bytes_on_disk`), and **`"Clear Shader Cache"`** button (`settings.clearShaderCacheButton`) with confirmation.<br>- **System Link LAN Status (`settings.systemLinkStatus`):** Mode picker (`net.mode`) + live Bonjour `_xello-syslink._udp` LAN virtual IP / peer count readout (`xello_engine_get_network_telemetry`).<br>- **Privacy & Zero-Firmware Status:** Read-only confirmation showing zero proprietary firmware loaded, canonical `content/<XUID>/<TitleID>/00000001/` save path, and standard Application Support / Caches paths with `"Reveal in Finder"`. |

### 4. Hardware Diagnostics Sheet (`Operate` Mode — `app/Views/Diagnostics/`)
- **Accessibility ID:** `diagnostics.sheet` (summoned via `View > Show Hardware Diagnostics`, `⌥⌘D`, or sidebar hardware badge).
- **Content:** Native `.formStyle(.grouped)` sheet upgrading `HardwareStatusView` with:
  1. **Xello Runtime & Bridge:** Version, build config, 16 core C++23 modules (including `xello-net`), `MAP_JIT` W^X verified badge.
  2. **Metal 4.1 & GPU Tier:** GPU device name, detected tier (`Apple9` / `Apple10` / `Apple11`), Neural Accelerators FP8/FP4 availability, `XelloShaders.metallib` function verification, hardware BC1–BC7 support, and live `MTL4FX` / `EDR` headroom.
  3. **Apple Silicon Host Telemetry:** CPU brand, core topology (`3-tier Super + Performance + Efficiency` vs. `2-tier`), physical core count, unified memory GiB, `16384 B` page / `128 B` cache line geometry, and active ARM64 ISA chips (`LSE`, `LSE2`, `CRC32`, `FRINTTS`, `AFP`, `CSSC`, `FEAT_RPRES`).
  4. **Unsupported Hardware Blocking State (`hardware.unsupportedView`):** If `HardwareCheck.probe()` fails (`missingMetalDevice`, `unsupportedHardwareFloor`, `shaderLibraryNotFound`, `shaderLibraryLoadFailed`, `telemetryQueryFailed`), renders a clear `ContentUnavailableView` explaining the exact macOS 27 + Apple Silicon M3+ (`MTLGPUFamilyApple9` + `MTLGPUFamilyMetal4`) floor, reporting the detected device values verbatim, and offering a `"Quit Xello"` action.

### 5. Emulation Viewport & Summonable Liquid Glass Overlays (`Experience` Mode — `app/Views/Viewport/`, `app/Views/Overlay/`)
- **Metal 4.1 Host (`viewport.metalHost`):**
  - `NSViewRepresentable` hosting an `NSView` whose layer is a configured `CAMetalLayer` attached via `xello_engine_attach_metal_layer` and detached deterministically on teardown (`xello_engine_detach_metal_layer`).
  - Backed by pure `#000000` (`surface-viewport`). Zero SwiftUI chrome, zero status bars, zero glass subviews mounted while unpaused.
- **Summonable Quick Pause / Xbox Guide Overlay (`viewport.pauseHud`):**
  - **Lifecycle Contract:** Rendered strictly inside an explicit SwiftUI conditional branch (`if session.isPausedOverlayMounted`) with zero AppKit `NSGlassEffectView` subviews attached to `MetalViewportNSView`. `MetalViewportNSView` tracks `isSessionPaused` so `acceptsFirstResponder` returns `false` and `didBecomeKeyNotification` never steals keyboard focus from `QuickPauseOverlay` buttons.
  - **Composition:** Centered `GlassEffectContainer(spacing: 8)` using `Glass.regular` with distinct capsule buttons (never merging unrelated actions with `.glassEffectUnion`):
    - **Header Row:** Active game title + monospace TitleID + paused timestamp badge + System Link LAN peer pill when active.
    - **Compact Live Telemetry Strip (4 tabular readouts max — never a wall of metrics):** FPS (`60.0 fps`), Frametime (`16.67 ms`), eDRAM (`Tier-A` / `Tier-B`), and Audio (`5.3 ms · 0 drops`).
    - **Primary Action Row (distinct interactive glass capsules with `@Namespace` + `.glassEffectID(_:in:)`):**
      - **`Resume`** (`hud.resumeButton`) — `.buttonStyle(.glassProminent)` tinted with Console Emerald, default focus (`Return` / `Esc` / controller `A` or `Guide`).
      - **`Swap Disc…`** (`hud.swapDiscButton`) — `.buttonStyle(.glass)` shown on multi-disc titles while paused.
      - **`Reset`** (`hud.resetButton`) — `.buttonStyle(.glass)` (`⌘R`).
      - **`Settings…`** (`hud.settingsButton`) — `.buttonStyle(.glass)` (`⌘,`).
      - **`Stop`** (`hud.stopButton`) — `.buttonStyle(.glass)` with subtle destructive semantic label on confirmation (`⌘.`).
  - **Motion:** Appears/dismisses in `180 ms` spring/ease-out via `.glassEffectTransition(.matchedGeometry)`. When `@Environment(\.accessibilityReduceMotion)` is `true`, switches strictly to `.glassEffectTransition(.identity)` with an instant `100 ms` crossfade.
  - **Reduce Transparency Fallback:** When `@Environment(\.accessibilityReduceTransparency)` is `true` (or `NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency == true`), replaces translucent glass with an opaque high-contrast semantic surface (`surface-sidebar-*` at 98% opacity + `1pt` `border-subtle-*` stroke, `Glass.identity`), preserving `>= 4.5:1` legibility over any paused game frame.
- **Opt-In Floating Performance HUD (`viewport.perfHud`):**
  - Hidden and **unmounted** by default (`telemetry.hud_enabled = false`).
  - Toggled explicitly via `Emulation > Toggle Performance HUD` (`⌥⌘H`). Renders a single compact top-trailing capsule (`telemetry-pill`, `SF Mono` tabular digits: `60.0 FPS · 16.6 ms · Tier-A · MetalFX Spatial · 2.1 GiB`) with `.allowsHitTesting(false)` so it never steals clicks or pointer focus during testing, and unmounts completely the moment it is toggled off.

---

## Exact Menu-Bar & Accessibility Identifier Contract

> **Shared Machine Contract for Wave 9B (`liquid-glass-ui-eng`) and Wave 9C (`tests/ui/` `cua-driver`):**  
> Every menu path, keyboard shortcut, and `accessibilityIdentifier` string below is **normative and case-sensitive**. Wave 9B MUST attach every Required identifier verbatim; Wave 9C MUST query these exact identifiers and menu paths without brittle coordinate math.

### Normative macOS Menu-Bar Contract (`Commands`)

| Menu Path (Exact `invoke_menu` Array) | Shortcut | Availability / State Rule | Action |
| :--- | :--- | :--- | :--- |
| `["File", "Open Game..."]` | `⌘O` | Always enabled (in `Operate` and paused/running states) | Opens `NSOpenPanel` filtered to `.iso`, `.zar`, `.xex`, STFS/GOD folders; boots selected title. |
| `["File", "Add Games Folder..."]` | `⇧⌘O` | Always enabled | Opens folder picker; appends read-only directory to Library scanner and starts `@concurrent` scan. |
| `["Emulation", "Pause / Resume"]` | `⌘P` | Enabled when a title is loaded; disabled in idle Library | Toggles emulation pause state; mounts `viewport.pauseHud` on pause and unmounts it on resume. *(Menu title stays literally `"Pause / Resume"` so `cua-driver` `invoke_menu(["Emulation", "Pause / Resume"])` is 100% deterministic regardless of state!)* |
| `["Emulation", "Reset"]` | `⌘R` | Enabled when a title is loaded; disabled in idle Library | Performs clean warm reset of the active guest session without leaking engine resources. |
| `["Emulation", "Stop"]` | `⌘.` | Enabled when a title is loaded; disabled in idle Library | Cleanly stops emulation, detaches `CAMetalLayer`, unmounts all overlays, tears down guest session, and returns to `Operate` Library. |
| `["Emulation", "Toggle Performance HUD"]` | `⌥⌘H` | Enabled when a title is loaded; disabled in idle Library | Mounts or completely unmounts `viewport.perfHud` (`telemetry.hud_enabled`). |
| `["View", "Show Hardware Diagnostics"]` | `⌥⌘D` | Always enabled | Presents `diagnostics.sheet` displaying live Metal 4.1 / Apple Silicon / Bridge diagnostics. |
| `["Xello", "Settings..."]` | `⌘,` | Always enabled (standard macOS `Settings` scene) | Opens or focuses the native macOS Settings window. |

### Normative `accessibilityIdentifier` Contract

#### Required Core Identifiers (20 Mandatory IDs — 100% Parity Between Wave 9B & Wave 9C)

| `accessibilityIdentifier` | Surface / Mode | Control Role | Expected State & Behavior |
| :--- | :--- | :--- | :--- |
| `library.search` | Library (`Operate`) | Search text field (`.searchable`) | Filters Library by title name or TitleID hex; clears cleanly via `Esc` or clear button. |
| `library.addFolderButton` | Library (`Operate`) | Toolbar & empty-state button | Triggers `File > Add Games Folder...` read-only folder picker. |
| `library.grid` | Library (`Operate`) | Cover-art `ScrollView` / `LazyVGrid` | Present when `>= 1` title is indexed; exposes child tiles for keyboard/AX navigation. |
| `library.emptyState` | Library (`Operate`) | `ContentUnavailableView` | Present **only** when zero titles are indexed and no scan is in progress; absent once populated. |
| `library.launchButton` | Library / Inspector (`Operate`) | Primary Play button | Enabled when a valid title is selected; transitions window into `Experience` mode (`viewport.metalHost`). |
| `viewport.metalHost` | Viewport (`Experience`) | `CAMetalLayer` `NSViewRepresentable` | Mounted while a game session is active; unmounted after `Emulation > Stop`. |
| `viewport.pauseHud` | Overlay (`Experience` Paused) | Liquid Glass Quick Pause container | **Mounted ONLY when paused/Guide-summoned; COMPLETELY UNMOUNTED (absent from AX tree & view hierarchy) during active unpaused gameplay!** |
| `hud.resumeButton` | Quick Pause (`Experience`) | `.buttonStyle(.glassProminent)` CTA | Resumes emulation and immediately unmounts `viewport.pauseHud`. |
| `hud.resetButton` | Quick Pause (`Experience`) | `.buttonStyle(.glass)` button | Resets the active game session cleanly and resumes play. |
| `hud.stopButton` | Quick Pause (`Experience`) | `.buttonStyle(.glass)` button | Stops emulation cleanly, unmounts viewport & HUD, returns to Library. |
| `hud.settingsButton` | Quick Pause (`Experience`) | `.buttonStyle(.glass)` button | Opens/focuses Settings window while keeping emulation safely paused. |
| `settings.tab.graphics` | Settings (`Operate`) | Tab item — Graphics | Selects MetalFX 4.1, Frame Interpolation, EDR/HDR, Target FPS, eDRAM, Resolution Scale pane. |
| `settings.tab.audio` | Settings (`Operate`) | Tab item — Audio | Selects AUHAL telemetry, Force Stereo, and Mute pane. |
| `settings.tab.input` | Settings (`Operate`) | Tab item — Input | Selects 4-player `GameController` grid, Rumble, and Guide Button pane. |
| `settings.tab.system` | Settings (`Operate`) | Tab item — System & Caches | Selects Tier-2 AOT `.xlaot` and `MTL4Archive` shader cache controls. |
| `settings.guideButtonSettings` | Settings > Input (`Operate`) | Button (`"Open Controller Settings"`) | Invokes `xello_engine_open_guide_button_settings` (`GCControllerHomeButtonSettingsCustomizeInAppActionActivity`). |
| `settings.upscalerPicker` | Settings > Graphics (`Operate`) | Picker (`Off` / `Spatial` / `Temporal`) | Updates `xello_engine_set_upscaler_mode` and persists `gpu.upscaler`. |
| `settings.edramModePicker` | Settings > Graphics (`Operate`) | Picker (`Auto` / `Tier-A` / `Tier-B`) | Updates per-session / global `gpu.edram_mode`. |
| `settings.hdrToggle` | Settings > Graphics (`Operate`) | Toggle (`Native EDR / HDR`) | Updates `xello_engine_set_hdr_edr` and persists `gpu.hdr_edr`. |
| `diagnostics.sheet` | Diagnostics (`Operate`) | Sheet / diagnostics form root | Mounted when `View > Show Hardware Diagnostics` (`⌥⌘D`) is open; dismissible via `Esc` or Close button. |

#### Extended Recommended & Sprint #12/#13 Identifiers (Consistent Namespace for Auxiliary Controls)
- `library.item.<TITLE_ID>` (e.g., `library.item.4D530919`) — Individual cover-art tile in `library.grid`.
- `library.compatBadge` — Non-truncating WCAG AA/AAA compatibility status badge in the Library cover top-left and Inspector header (Sprint #12).
- `library.inspector` — Trailing Per-Game Inspector & TOML override pane.
- `library.tomlEditor` — Inline per-TitleID TOML override editor text view.
- `inspector.saveDataSection` — Canonical XAM Save Data (`content/<XUID>/<TitleID>/00000001/`) summary, Reveal in Finder, and Backup Export section (Sprint #12).
- `inspector.dlcUpdatesSection` — Read-only-safe STFS DLC (`00000002`) & Title Update (`000B0000`) inspection and installation section (Sprint #12).
- `hud.swapDiscButton` — Paused Quick Pause overlay multi-disc swap action (Sprint #12).
- `viewport.perfHud` — Opt-in floating Performance HUD capsule using opaque non-glass styling (absent when `telemetry.hud_enabled == false`).
- `settings.frameInterpToggle`, `settings.neuralOpticalFlowToggle` (Sprint #12), `settings.targetFpsPicker`, `settings.resolutionScalePicker` — Remaining Graphics controls.
- `settings.audioForceStereoToggle`, `settings.audioMuteToggle` — Audio controls.
- `settings.rumbleToggle`, `settings.testRumbleButton` (Sprint #12), `settings.leftDeadzoneSlider`, `settings.rightDeadzoneSlider`, `settings.triggerThresholdSlider` (Sprint #13), `settings.controllerSlot.<0..3>` — Input controls.
- `settings.aotCacheToggle`, `settings.clearAotCacheButton`, `settings.shaderCacheToggle`, `settings.clearShaderCacheButton`, `settings.systemLinkStatus` (Sprint #12) — System & networking controls.
- `diagnostics.closeButton` — Explicit close button on `diagnostics.sheet`.
- `hardware.unsupportedView` — Blocking unsupported-hardware screen when `HardwareCheck.probe()` fails.

---

## Do's and Don'ts

### Do:
- **Do** unmount `viewport.pauseHud` and `viewport.perfHud` completely from the SwiftUI and AppKit view hierarchies (`if isPausedOverlayMounted` + `removeFromSuperview()`) whenever active unpaused gameplay is running, guaranteeing **0% Liquid Glass GPU compositing overhead**.
- **Do** batch sibling Liquid Glass controls inside `GlassEffectContainer(spacing:)` (SwiftUI) or `NSGlassEffectContainerView` (AppKit), and place AppKit glass contents strictly in `glassView.contentView`.
- **Do** use only `MacOSX27.2.sdk`-verified APIs: `.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle(_:for:)`, `.glassEffect(_:in:)`, `.glassEffectID(_:in:)`, `.glassEffectUnion(id:namespace:)`, `.glassEffectTransition(_:)`, `.buttonStyle(.glass)`, `.buttonStyle(.glassProminent)`, `NSGlassEffectView.effectIsInteractive`, and `GCControllerHomeButtonSettingsManager`.
- **Do** apply `.monospacedDigit()` (or `SF Mono`) to every FPS, frametime ms, TitleID hex, memory MiB, audio latency, and shader/AOT counter readout.
- **Do** honor `@Environment(\.accessibilityReduceTransparency)`, `@Environment(\.accessibilityReduceMotion)`, and `@Environment(\.colorSchemeContrast)` across every surface, maintaining `>= 4.5:1` WCAG AA contrast in Light, Dark, and Increased Contrast modes.
- **Do** ship complete states for every surface — default, hover, keyboard focus, active, disabled, skeleton loading, instructive empty state, actionable error recovery, and unsupported hardware.
- **Do** keep the exact 20 required `accessibilityIdentifier` strings and 7 menu-bar paths verbatim across `app/` and `tests/ui/`.

### Don't:
- **Don't** leave any `NSGlassEffectView` or `.glassEffect()` mounted (even with `.opacity(0)` or `isHidden = true`) over the `CAMetalLayer` during active unpaused gameplay.
- **Don't** call non-existent beta symbols `.scrollExtensionMode(.underSidebar)` or `glassEffect(_:in:isEnabled:)` — neither exists in `MacOSX27.2.sdk`.
- **Don't** apply Liquid Glass decoration to `Operate`-mode form rows, library grid cards, or inspector tables — reserve Liquid Glass for native navigation chrome and summonable `Experience` overlays.
- **Don't** use eyebrows/kickers above headings, nested cards, gradient text, one-sided colored accent bars on rounded boxes, custom display fonts in UI labels, centered loading spinners in place of skeletons, or Unicode/emoji icons in place of SF Symbols.
- **Don't** write into, rename, or mutate files inside any user-selected game folder, or require proprietary Xbox 360 firmware/BIOS/NAND dumps anywhere in onboarding or Settings.
- **Don't** import or execute `swift-mlx` anywhere on `XelloApp`'s emulation path, and never invoke Swift or Objective-C from real-time audio threads.
