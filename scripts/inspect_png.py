#!/usr/bin/env python3
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-dependency PNG pixel, black-pedestal, letterbox & ROI inspector for Xello.

Uses only Python 3 standard-library modules (`zlib`, `struct`, `json`, `argparse`)
so it runs identically inside offline sandboxes without Pillow/numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgba8(path: Path) -> tuple[int, int, bytearray]:
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != PNG_SIG:
        raise ValueError(f"{path}: invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = -1
    idat_parts: list[bytes] = []

    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(raw):
            raise ValueError(f"{path}: truncated PNG chunk {ctype!r}")
        payload = raw[pos : pos + length]
        pos += length + 4  # skip CRC

        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload[:13]
            )
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(f"{path}: unsupported compression/filter/interlace mode")
            if bit_depth != 8 or color_type not in (0, 2, 4, 6):
                raise ValueError(
                    f"{path}: only 8-bit color types 0/2/4/6 supported (got depth={bit_depth}, type={color_type})"
                )
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: missing IHDR")

    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    stride = width * channels
    decompressed = zlib.decompress(b"".join(idat_parts))
    expected = height * (1 + stride)
    if len(decompressed) < expected:
        raise ValueError(f"{path}: decompressed IDAT too short ({len(decompressed)} < {expected})")

    prev_row = bytearray(stride)
    cur_row = bytearray(stride)
    rgba = bytearray(width * height * 4)
    src_off = 0
    dst_off = 0

    for _y in range(height):
        ftype = decompressed[src_off]
        src_off += 1
        row_bytes = decompressed[src_off : src_off + stride]
        src_off += stride

        if ftype == 0:
            cur_row[:] = row_bytes
        elif ftype == 1:
            for i in range(stride):
                left = cur_row[i - channels] if i >= channels else 0
                cur_row[i] = (row_bytes[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur_row[i] = (row_bytes[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = cur_row[i - channels] if i >= channels else 0
                cur_row[i] = (row_bytes[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = cur_row[i - channels] if i >= channels else 0
                up = prev_row[i]
                up_left = prev_row[i - channels] if i >= channels else 0
                cur_row[i] = (row_bytes[i] + paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"{path}: invalid PNG scanline filter {ftype}")

        if color_type == 6:
            rgba[dst_off : dst_off + width * 4] = cur_row
            dst_off += width * 4
        elif color_type == 2:
            for px in range(0, stride, 3):
                rgba[dst_off] = cur_row[px]
                rgba[dst_off + 1] = cur_row[px + 1]
                rgba[dst_off + 2] = cur_row[px + 2]
                rgba[dst_off + 3] = 255
                dst_off += 4
        elif color_type == 0:
            for px in range(stride):
                g = cur_row[px]
                rgba[dst_off : dst_off + 4] = bytes((g, g, g, 255))
                dst_off += 4
        elif color_type == 4:
            for px in range(0, stride, 2):
                g = cur_row[px]
                rgba[dst_off : dst_off + 4] = bytes((g, g, g, cur_row[px + 1]))
                dst_off += 4

        prev_row, cur_row = cur_row, prev_row

    return width, height, rgba


def compute_region_metrics(
    width: int, height: int, rgba: bytearray, x0: int, y0: int, x1: int, y1: int
) -> dict[str, object]:
    rw = max(1, x1 - x0)
    rh = max(1, y1 - y0)
    total = rw * rh
    non_black = 0
    exact_zero = 0
    shadow_toe_1_12 = 0
    pedestal_13_16 = 0
    r_sum = g_sum = b_sum = luma_sum = luma_sq_sum = 0.0
    r_max = g_max = b_max = 0
    edge_sum = 0.0
    edge_cnt = 0
    colors_5bit: set[int] = set()

    for y in range(y0, y1):
        row_base = y * width * 4
        for x in range(x0, x1):
            off = row_base + x * 4
            r = rgba[off]
            g = rgba[off + 1]
            b = rgba[off + 2]
            mx = max(r, g, b)
            if mx == 0:
                exact_zero += 1
            else:
                if mx > 2:
                    non_black += 1
                if 1 <= mx <= 12:
                    shadow_toe_1_12 += 1
                elif 13 <= mx <= 16:
                    pedestal_13_16 += 1
            r_sum += r
            g_sum += g
            b_sum += b
            if r > r_max:
                r_max = r
            if g > g_max:
                g_max = g
            if b > b_max:
                b_max = b
            luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            luma_sum += luma
            luma_sq_sum += luma * luma
            colors_5bit.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3))
            if x + 1 < x1:
                nr, ng, nb = rgba[off + 4], rgba[off + 5], rgba[off + 6]
                nluma = (0.2126 * nr + 0.7152 * ng + 0.0722 * nb) / 255.0
                edge_sum += abs(luma - nluma)
                edge_cnt += 1
            if y + 1 < y1:
                dn_off = off + width * 4
                dr, dg, db = rgba[dn_off], rgba[dn_off + 1], rgba[dn_off + 2]
                dluma = (0.2126 * dr + 0.7152 * dg + 0.0722 * db) / 255.0
                edge_sum += abs(luma - dluma)
                edge_cnt += 1

    mean_luma = luma_sum / total
    var_luma = max(0.0, (luma_sq_sum / total) - mean_luma * mean_luma)
    return {
        "bounds_px": [x0, y0, x1, y1],
        "size_px": [rw, rh],
        "non_black_ratio": round(non_black / total, 6),
        "exact_zero_rgb_ratio": round(exact_zero / total, 6),
        "srgb_1_12_shadow_toe_ratio": round(shadow_toe_1_12 / total, 6),
        "srgb_13_16_pedestal_ratio": round(pedestal_13_16 / total, 6),
        "mean_luma": round(mean_luma, 6),
        "luma_stddev": round(math.sqrt(var_luma), 6),
        "rgb_mean": [round(r_sum / total, 2), round(g_sum / total, 2), round(b_sum / total, 2)],
        "rgb_max": [r_max, g_max, b_max],
        "unique_colors_5bit": len(colors_5bit),
        "edge_energy": round(edge_sum / max(1, edge_cnt), 6),
    }


def parse_roi_spec(spec: str, width: int, height: int) -> tuple[str, int, int, int, int]:
    if ":" in spec:
        name, coords = spec.split(":", 1)
    else:
        name, coords = "roi", spec
    parts = [float(p) for p in coords.split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI '{spec}' must have 4 comma-separated floats x0,y0,x1,y1 in [0,1]")
    nx0, ny0, nx1, ny1 = parts
    if not (0.0 <= nx0 < nx1 <= 1.0 and 0.0 <= ny0 < ny1 <= 1.0):
        raise ValueError(f"ROI '{spec}' coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    x0 = min(width - 1, max(0, int(round(nx0 * width))))
    y0 = min(height - 1, max(0, int(round(ny0 * height))))
    x1 = min(width, max(x0 + 1, int(round(nx1 * width))))
    y1 = min(height, max(y0 + 1, int(round(ny1 * height))))
    return name, x0, y0, x1, y1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PNG pixel statistics, sRGB 0..12 black-pedestal distribution, letterbox bars, and normalized ROIs."
    )
    parser.add_argument("png_files", nargs="+", help="PNG file path(s) to inspect")
    parser.add_argument(
        "--roi",
        action="append",
        default=[],
        metavar="NAME:X0,Y0,X1,Y1",
        help="Normalized [0..1] region of interest (repeatable, e.g. --roi prompt:0.30,0.80,0.70,0.92)",
    )
    parser.add_argument(
        "--assert-letterbox-pure-black",
        type=float,
        default=0.0,
        metavar="BAR_HEIGHT_RATIO",
        help="Assert top and bottom horizontal letterbox bars of height ratio (e.g. 0.08) are >= 99.5%% RGB(0,0,0)",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args()

    reports: list[dict[str, object]] = []
    exit_code = 0

    for raw_path in args.png_files:
        p = Path(raw_path)
        width, height, rgba = decode_png_rgba8(p)
        full = compute_region_metrics(width, height, rgba, 0, 0, width, height)
        rois_out: dict[str, object] = {}
        for rspec in args.roi:
            rname, rx0, ry0, rx1, ry1 = parse_roi_spec(rspec, width, height)
            rois_out[rname] = compute_region_metrics(width, height, rgba, rx0, ry0, rx1, ry1)

        letterbox_ok = True
        if args.assert_letterbox_pure_black > 0.0:
            bh = max(1, int(round(args.assert_letterbox_pure_black * height)))
            top_m = compute_region_metrics(width, height, rgba, 0, 0, width, bh)
            bot_m = compute_region_metrics(width, height, rgba, 0, height - bh, width, height)
            rois_out["letterbox_top"] = top_m
            rois_out["letterbox_bottom"] = bot_m
            if (
                float(top_m["exact_zero_rgb_ratio"]) < 0.995
                or float(bot_m["exact_zero_rgb_ratio"]) < 0.995
            ):
                letterbox_ok = False
                exit_code = 1

        entry: dict[str, object] = {
            "file": p.as_posix(),
            "width": width,
            "height": height,
            "full_frame": full,
            "rois": rois_out,
            "letterbox_ok": letterbox_ok,
        }
        reports.append(entry)

    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    else:
        for rep in reports:
            f = rep["full_frame"]
            assert isinstance(f, dict)
            print(
                f"{rep['file']} ({rep['width']}x{rep['height']}): "
                f"non_black={f['non_black_ratio']:.4f} zero_rgb={f['exact_zero_rgb_ratio']:.4f} "
                f"toe_1_12={f['srgb_1_12_shadow_toe_ratio']:.4f} ped_13_16={f['srgb_13_16_pedestal_ratio']:.4f} "
                f"luma={f['mean_luma']:.4f} edge={f['edge_energy']:.4f} "
                f"rgb_max={f['rgb_max']} colors5b={f['unique_colors_5bit']}"
            )
            rois_dict = rep["rois"]
            assert isinstance(rois_dict, dict)
            for rname, rm in rois_dict.items():
                assert isinstance(rm, dict)
                print(
                    f"  [roi:{rname} {rm['bounds_px']}] "
                    f"non_black={rm['non_black_ratio']:.4f} zero_rgb={rm['exact_zero_rgb_ratio']:.4f} "
                    f"luma={rm['mean_luma']:.4f} edge={rm['edge_energy']:.4f} "
                    f"rgb_max={rm['rgb_max']} colors5b={rm['unique_colors_5bit']}"
                )
            if not rep["letterbox_ok"]:
                print(f"  [FAIL] Letterbox pure-black assertion failed on {rep['file']}", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
