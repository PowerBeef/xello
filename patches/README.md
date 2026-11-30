# X-Metal Declarative Load-Time Binary Patches (`patches/*.patch.toml`)

X-Metal's load-time patcher (`xmetal::runtime::Patcher`, defined in
[`include/xmetal/runtime/patcher.h`](../include/xmetal/runtime/patcher.h)) loads declarative
`*.patch.toml` files and applies opt-in memory patches atomically after an XEX2 module is mapped
into guest RAM and before guest execution begins.

Core emulator code remains **100% title-agnostic** and clean-room BSD-3-Clause; all game-specific
tuning lives strictly in declarative `profiles/<TitleID>.toml` CVar profiles and user-enabled
`patches/*.patch.toml` files.

---

## File Naming & Discovery

- Place patch files in `patches/` using the `.patch.toml` suffix (case-insensitive), for example:
  `patches/<TITLE_ID_HEX> - <Title Name>.patch.toml` or `patches/example_homebrew.patch.toml`.
- `Patcher::LoadDirectory("patches")` scans all `*.patch.toml` files in sorted order.
- A patch file is eligible for a loaded title when `title_id` matches AND either `hash` is omitted /
  empty or one of its entries matches the loaded XEX2 module hash (case-insensitive, optional `0x`
  prefix stripped).

---

## Top-Level Schema

```toml
title_name = "Example Clean-Room Homebrew Title"
title_id = "584D0001"        # Required: 8-digit hex string (with or without 0x) or uint32
media_id = "00000000"        # Optional informational metadata (Media ID from XEX2 execution info)
hash = ["0123456789ABCDEF"]  # Optional: string or array of uppercase/lowercase hex module hashes
```

| Field | Required | Type | Semantics |
| :--- | :---: | :--- | :--- |
| `title_name` | Optional | `string` | Human-readable title label for UI and logs. |
| `title_id` | **Yes** | `string` (hex) or `int` | 32-bit Xbox 360 Title ID matched against the loaded XEX2 header. |
| `media_id` | Optional | `string` (hex) | Informational XEX2 Media ID metadata for authoring/triage. |
| `hash` | Optional | `string` or `string[]` | Expected XEX2 module hash(es). Empty or omitted matches any build of `title_id`. |

---

## `[[patch]]` Entry Schema

Each file may declare one or more `[[patch]]` tables. Patches are **disabled by default** unless
`is_enabled = true`.

```toml
[[patch]]
name = "Example 60 FPS Frame Interval"
desc = "Clean-room example demonstrating typed big-endian patch tables (disabled by default)."
author = "X-Metal Contributors"
is_enabled = false

be32 = [
  # PowerPC 'nop' (ori r0, r0, 0) is encoded as big-endian 0x60000000.
  { address = 0x82001000, value = 0x60000000 },
]
be16 = [
  { address = 0x82001010, value = 0x003C },
]
be8 = [
  { address = 0x82001014, value = 0x01 },
]
f32 = [
  { address = 0x82001020, value = 60.0 },
]
```

### Supported Value Arrays

Every entry inside a typed value array is an inline table `{ address = <uint32>, value = <val> }`
where `address` is a 32-bit guest virtual address (integer or hex string) and values are written in
Xbox 360 **big-endian** byte order:

| Key | Width | Accepted `value` Types | Notes |
| :--- | :--- | :--- | :--- |
| `be8` | 1 byte | integer or hex string | Single byte write (`uint8_t`). |
| `be16` | 2 bytes | integer or hex string | Big-endian 16-bit integer. |
| `be32` | 4 bytes | integer or hex string | Big-endian 32-bit word. Encode PowerPC `nop` as `0x60000000` and `blr` as `0x4E800020`. |
| `be64` | 8 bytes | integer or hex string | Big-endian 64-bit integer. |
| `f32` | 4 bytes | float or integer | Big-endian IEEE-754 single-precision float. |
| `f64` | 8 bytes | float or integer | Big-endian IEEE-754 double-precision float. |
| `string` | `len(value)` bytes | UTF-8 string | Raw ASCII/UTF-8 bytes copied verbatim without implicit NUL terminator. |

### Safety & Atomicity Guarantees

1. **Atomic per-`[[patch]]` bounds validation:** Before writing a single byte, `Patcher` verifies
   that every address range in the `[[patch]]` lies inside an allocated, non-guarded guest heap page
   (never MMIO, never unmapped, never crossing heap boundaries). If any entry fails validation, the
   entire `[[patch]]` is rejected cleanly without partial writes.
2. **Read-only `.text` permission handling:** For virtual heaps (e.g. `0x82000000` XEX2 `.text`),
   `Patcher` temporarily elevates write permissions on the targeted 4 KiB shadow pages and restores
   exact original permissions immediately after writing. Physical mirrors (`>= 0xA0000000`) remain
   permanently `PROT_READ | PROT_WRITE` (never calling `mprotect` on zero-copy UMA backing RAM).
3. **Clean-room hygiene:** Never commit copyrighted retail game bytes, console keys, or private
   disassemblies into `patches/`.
