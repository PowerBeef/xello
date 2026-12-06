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


def detect_flat_occlusion_band(
    width: int,
    height: int,
    luma: list[float],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    unique_colors_5bit: int = 256,
    non_black_ratio: float = 1.0,
) -> dict[str, object]:
    """Detect abrupt straight horizontal/vertical step edges bordering flat/low-detail occlusion bands.

    Excludes symmetric pure-black cinematic letterbox/pillarbox bars and sparse/monochrome logo
    canvases (`unique_colors_5bit < 48`, `non_black_ratio < 0.35`, or pure-white >= 0.96 backdrop).
    Title- and engine-agnostic.
    """
    rw = max(1, x1 - x0)
    rh = max(1, y1 - y0)
    if rw < 32 or rh < 32 or unique_colors_5bit < 48 or non_black_ratio < 0.35:
        return {
            "flat_occlusion_band_ratio": 0.0,
            "max_abrupt_edge_run_ratio": 0.0,
            "band_orientation": "none",
            "band_bounds_norm": [0.0, 0.0, 0.0, 0.0],
        }

    def luma_at(rx: int, ry: int) -> float:
        return luma[ry * rw + rx]

    def is_pure_black_strip(sx0: int, sy0: int, sx1: int, sy1: int) -> bool:
        cnt = max(1, (sx1 - sx0) * (sy1 - sy0))
        s = 0.0
        sq = 0.0
        for yy in range(sy0, sy1, max(1, (sy1 - sy0) // 16)):
            for xx in range(sx0, sx1, max(1, (sx1 - sx0) // 32)):
                v = luma_at(xx, yy)
                s += v
                sq += v * v
        n = max(
            1,
            len(range(sy0, sy1, max(1, (sy1 - sy0) // 16)))
            * len(range(sx0, sx1, max(1, (sx1 - sx0) // 32))),
        )
        mean = s / n
        var = max(0.0, sq / n - mean * mean)
        return mean < 0.015 and math.sqrt(var) < 0.015 and cnt > 0

    best_ratio = 0.0
    best_run_ratio = 0.0
    best_orient = "none"
    best_bounds = [0.0, 0.0, 0.0, 0.0]

    min_h_run = max(16, int(0.35 * rw))
    min_h_band = max(12, int(0.12 * rh))
    step_thresh = 0.075

    # Horizontal edge scan (catches bottom/top hard-cut occlusion bands & scissor height cuts).
    # Require both near (±2px) and wide (±4px) steps to share sign so 1-2px UI hairline frames
    # (e.g., Safe Area white outlines) do not trigger false positives.
    for ry in range(4, rh - 4):
        for sign in (-1, 1):
            # sign == -1: bright above -> darker below (evaluate band below ry)
            # sign == +1: darker above -> brighter below (evaluate band above ry)
            best_len = 0
            best_sx = 0
            cur_len = 0
            cur_sx = 0
            gap = 0
            for rx in range(rw):
                d_near = luma_at(rx, min(rh - 1, ry + 2)) - luma_at(rx, max(0, ry - 2))
                d_wide = luma_at(rx, min(rh - 1, ry + 4)) - luma_at(rx, max(0, ry - 4))
                ok = (
                    (d_near <= -step_thresh and d_wide <= -step_thresh)
                    if sign < 0
                    else (d_near >= step_thresh and d_wide >= step_thresh)
                )
                if ok:
                    if cur_len == 0:
                        cur_sx = rx
                    cur_len += 1 + gap
                    gap = 0
                    if cur_len > best_len:
                        best_len = cur_len
                        best_sx = cur_sx
                else:
                    if cur_len > 0 and gap < 4:
                        gap += 1
                    else:
                        cur_len = 0
                        gap = 0
            if best_len < min_h_run:
                continue
            bx0 = best_sx
            bx1 = min(rw, best_sx + best_len)
            if sign < 0:
                by0, by1 = min(rh - 1, ry + 3), rh
            else:
                by0, by1 = 0, max(1, ry - 2)
            bh = by1 - by0
            if bh < min_h_band:
                continue
            # Exclude symmetric pure-black cinematic letterbox bars.
            if (bx1 - bx0) >= int(0.85 * rw):
                if sign < 0 and is_pure_black_strip(0, 0, rw, min(rh, bh)) and is_pure_black_strip(bx0, by0, bx1, by1):
                    continue
                if sign > 0 and is_pure_black_strip(0, max(0, rh - bh), rw, rh) and is_pure_black_strip(bx0, by0, bx1, by1):
                    continue
            # Measure band flatness (low local gradient & low luma variance inside band).
            step_x = max(1, (bx1 - bx0) // 64)
            step_y = max(1, bh // 32)
            lsum = lsq = 0.0
            smooth_cnt = sample_cnt = 0
            for yy in range(by0, by1 - 1, step_y):
                for xx in range(bx0, bx1 - 1, step_x):
                    v = luma_at(xx, yy)
                    lsum += v
                    lsq += v * v
                    g = abs(luma_at(xx + 1, yy) - v) + abs(luma_at(xx, yy + 1) - v)
                    if g < 0.025:
                        smooth_cnt += 1
                    sample_cnt += 1
            if sample_cnt == 0:
                continue
            b_mean = lsum / sample_cnt
            b_std = math.sqrt(max(0.0, lsq / sample_cnt - b_mean * b_mean))
            smooth_ratio = smooth_cnt / sample_cnt
            if smooth_ratio >= 0.80 and b_std <= 0.085 and b_mean < 0.96:
                area_ratio = ((bx1 - bx0) * bh) / float(rw * rh)
                run_ratio = (bx1 - bx0) / float(rw)
                if area_ratio <= 0.75 and area_ratio > best_ratio:
                    best_ratio = area_ratio
                    best_run_ratio = run_ratio
                    best_orient = "horizontal"
                    best_bounds = [
                        round(bx0 / rw, 4),
                        round(by0 / rh, 4),
                        round(bx1 / rw, 4),
                        round(by1 / rh, 4),
                    ]

    # Vertical edge scan (catches left/right hard-cut occlusion bands & scissor width cuts).
    min_v_run = max(16, int(0.35 * rh))
    min_v_band = max(12, int(0.12 * rw))
    for rx in range(4, rw - 4):
        for sign in (-1, 1):
            best_len = 0
            best_sy = 0
            cur_len = 0
            cur_sy = 0
            gap = 0
            for ry in range(rh):
                d_near = luma_at(min(rw - 1, rx + 2), ry) - luma_at(max(0, rx - 2), ry)
                d_wide = luma_at(min(rw - 1, rx + 4), ry) - luma_at(max(0, rx - 4), ry)
                ok = (
                    (d_near <= -step_thresh and d_wide <= -step_thresh)
                    if sign < 0
                    else (d_near >= step_thresh and d_wide >= step_thresh)
                )
                if ok:
                    if cur_len == 0:
                        cur_sy = ry
                    cur_len += 1 + gap
                    gap = 0
                    if cur_len > best_len:
                        best_len = cur_len
                        best_sy = cur_sy
                else:
                    if cur_len > 0 and gap < 4:
                        gap += 1
                    else:
                        cur_len = 0
                        gap = 0
            if best_len < min_v_run:
                continue
            by0 = best_sy
            by1 = min(rh, best_sy + best_len)
            if sign < 0:
                bx0, bx1 = min(rw - 1, rx + 3), rw
            else:
                bx0, bx1 = 0, max(1, rx - 2)
            bw = bx1 - bx0
            if bw < min_v_band:
                continue
            # Exclude symmetric pure-black 4:3 pillarbox bars.
            if (by1 - by0) >= int(0.85 * rh):
                if sign < 0 and is_pure_black_strip(0, 0, min(rw, bw), rh) and is_pure_black_strip(bx0, by0, bx1, by1):
                    continue
                if sign > 0 and is_pure_black_strip(max(0, rw - bw), 0, rw, rh) and is_pure_black_strip(bx0, by0, bx1, by1):
                    continue
            step_x = max(1, bw // 32)
            step_y = max(1, (by1 - by0) // 64)
            lsum = lsq = 0.0
            smooth_cnt = sample_cnt = 0
            for yy in range(by0, by1 - 1, step_y):
                for xx in range(bx0, bx1 - 1, step_x):
                    v = luma_at(xx, yy)
                    lsum += v
                    lsq += v * v
                    g = abs(luma_at(xx + 1, yy) - v) + abs(luma_at(xx, yy + 1) - v)
                    if g < 0.025:
                        smooth_cnt += 1
                    sample_cnt += 1
            if sample_cnt == 0:
                continue
            b_mean = lsum / sample_cnt
            b_std = math.sqrt(max(0.0, lsq / sample_cnt - b_mean * b_mean))
            smooth_ratio = smooth_cnt / sample_cnt
            if smooth_ratio >= 0.80 and b_std <= 0.085 and b_mean < 0.96:
                area_ratio = (bw * (by1 - by0)) / float(rw * rh)
                run_ratio = (by1 - by0) / float(rh)
                if area_ratio <= 0.75 and area_ratio > best_ratio:
                    best_ratio = area_ratio
                    best_run_ratio = run_ratio
                    best_orient = "vertical"
                    best_bounds = [
                        round(bx0 / rw, 4),
                        round(by0 / rh, 4),
                        round(bx1 / rw, 4),
                        round(by1 / rh, 4),
                    ]

    return {
        "flat_occlusion_band_ratio": round(best_ratio, 6),
        "max_abrupt_edge_run_ratio": round(best_run_ratio, 6),
        "band_orientation": best_orient,
        "band_bounds_norm": best_bounds,
    }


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
    r_sum = g_sum = b_sum = luma_sum = luma_sq_sum = sat_sum = 0.0
    r_max = g_max = b_max = 0
    edge_sum = 0.0
    edge_cnt = 0
    colors_5bit: set[int] = set()
    luma_grid = [0.0] * total

    # Spatial UI layout & positioning accumulators.
    luma_wx = luma_wy = luma_wsum = 0.0
    edge_wx = edge_wy = edge_wsum = 0.0
    bbox_x0, bbox_y0, bbox_x1, bbox_y1 = rw, rh, -1, -1
    border_top = border_bot = border_left = border_right = 0

    for ry in range(rh):
        y = y0 + ry
        row_base = y * width * 4
        grid_row = ry * rw
        for rx in range(rw):
            x = x0 + rx
            off = row_base + x * 4
            r = rgba[off]
            g = rgba[off + 1]
            b = rgba[off + 2]
            mx = max(r, g, b)
            mn = min(r, g, b)
            if mx == 0:
                exact_zero += 1
            else:
                sat_sum += (mx - mn) / float(mx)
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
            luma_grid[grid_row + rx] = luma
            luma_sum += luma
            luma_sq_sum += luma * luma
            nx = (rx + 0.5) / rw
            ny = (ry + 0.5) / rh
            luma_wx += nx * luma
            luma_wy += ny * luma
            luma_wsum += luma
            if luma > 0.04:
                if rx < bbox_x0:
                    bbox_x0 = rx
                if ry < bbox_y0:
                    bbox_y0 = ry
                if rx > bbox_x1:
                    bbox_x1 = rx
                if ry > bbox_y1:
                    bbox_y1 = ry
                if ry == 0:
                    border_top += 1
                if ry == rh - 1:
                    border_bot += 1
                if rx == 0:
                    border_left += 1
                if rx == rw - 1:
                    border_right += 1
            colors_5bit.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3))
            local_grad = 0.0
            if rx + 1 < rw:
                nr, ng, nb = rgba[off + 4], rgba[off + 5], rgba[off + 6]
                nluma = (0.2126 * nr + 0.7152 * ng + 0.0722 * nb) / 255.0
                dx_g = abs(luma - nluma)
                edge_sum += dx_g
                local_grad += dx_g
                edge_cnt += 1
            if ry + 1 < rh:
                dn_off = off + width * 4
                dr, dg, db = rgba[dn_off], rgba[dn_off + 1], rgba[dn_off + 2]
                dluma = (0.2126 * dr + 0.7152 * dg + 0.0722 * db) / 255.0
                dy_g = abs(luma - dluma)
                edge_sum += dy_g
                local_grad += dy_g
                edge_cnt += 1
            if local_grad > 0.0:
                edge_wx += nx * local_grad
                edge_wy += ny * local_grad
                edge_wsum += local_grad

    # Horizontal asymmetry (0.0 = symmetric centered widget/menu; higher = off-center/shifted).
    asym_sum = 0.0
    half_w = rw // 2
    if half_w > 0:
        for ry in range(rh):
            row_off = ry * rw
            for rx in range(half_w):
                asym_sum += abs(luma_grid[row_off + rx] - luma_grid[row_off + (rw - 1 - rx)])
        horiz_asym = asym_sum / float(half_w * rh)
    else:
        horiz_asym = 0.0

    r_mean = r_sum / total
    g_mean = g_sum / total
    b_mean = b_sum / total
    ch_means = [("red", r_mean), ("green", g_mean), ("blue", b_mean)]
    ch_means.sort(key=lambda item: item[1], reverse=True)
    dom_ch_name = ch_means[0][0] if ch_means[0][1] > max(4.0, ch_means[1][1] * 1.15) else "neutral"
    dom_ch_ratio = ch_means[0][1] / max(1.0, ch_means[1][1])

    luma_cx = (luma_wx / luma_wsum) if luma_wsum > 1e-6 else 0.5
    luma_cy = (luma_wy / luma_wsum) if luma_wsum > 1e-6 else 0.5
    edge_cx = (edge_wx / edge_wsum) if edge_wsum > 1e-6 else 0.5
    edge_cy = (edge_wy / edge_wsum) if edge_wsum > 1e-6 else 0.5
    if bbox_x1 >= bbox_x0 and bbox_y1 >= bbox_y0:
        active_bbox = [
            round(bbox_x0 / rw, 4),
            round(bbox_y0 / rh, 4),
            round((bbox_x1 + 1) / rw, 4),
            round((bbox_y1 + 1) / rh, 4),
        ]
    else:
        active_bbox = [0.0, 0.0, 0.0, 0.0]

    band_info = detect_flat_occlusion_band(
        width, height, luma_grid, x0, y0, x1, y1, len(colors_5bit), non_black / total
    )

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
        "mean_saturation": round(sat_sum / total, 6),
        "rgb_mean": [round(r_mean, 2), round(g_mean, 2), round(b_mean, 2)],
        "rgb_max": [r_max, g_max, b_max],
        "dominant_channel": dom_ch_name,
        "channel_dominance_ratio": round(dom_ch_ratio, 4),
        "unique_colors_5bit": len(colors_5bit),
        "edge_energy": round(edge_sum / max(1, edge_cnt), 6),
        "luma_centroid_norm": [round(luma_cx, 4), round(luma_cy, 4)],
        "edge_centroid_norm": [round(edge_cx, 4), round(edge_cy, 4)],
        "active_bbox_norm": active_bbox,
        "border_clip_ratios": [
            round(border_top / rw, 4),
            round(border_bot / rw, 4),
            round(border_left / rh, 4),
            round(border_right / rh, 4),
        ],
        "horizontal_asymmetry": round(horiz_asym, 6),
        "flat_occlusion_band_ratio": band_info["flat_occlusion_band_ratio"],
        "max_abrupt_edge_run_ratio": band_info["max_abrupt_edge_run_ratio"],
        "band_orientation": band_info["band_orientation"],
        "band_bounds_norm": band_info["band_bounds_norm"],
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
    parser.add_argument(
        "--assert-max-flat-band",
        type=float,
        default=None,
        metavar="RATIO",
        help="Assert full-frame flat_occlusion_band_ratio <= RATIO (e.g. 0.08 to catch hard-cut dark/scissor bands)",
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

        flat_band_ok = True
        if args.assert_max_flat_band is not None:
            if float(full["flat_occlusion_band_ratio"]) > args.assert_max_flat_band:
                flat_band_ok = False
                exit_code = 1

        entry: dict[str, object] = {
            "file": p.as_posix(),
            "width": width,
            "height": height,
            "full_frame": full,
            "rois": rois_out,
            "letterbox_ok": letterbox_ok,
            "flat_band_ok": flat_band_ok,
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
                f"luma={f['mean_luma']:.4f} sat={f['mean_saturation']:.3f} edge={f['edge_energy']:.4f} "
                f"dom={f['dominant_channel']}({f['channel_dominance_ratio']:.2f}x) "
                f"ctr={f['edge_centroid_norm']} asym={f['horizontal_asymmetry']:.4f} "
                f"flat_band={f['flat_occlusion_band_ratio']:.4f}({f['band_orientation']}) "
                f"rgb_max={f['rgb_max']} colors5b={f['unique_colors_5bit']}"
            )
            rois_dict = rep["rois"]
            assert isinstance(rois_dict, dict)
            for rname, rm in rois_dict.items():
                assert isinstance(rm, dict)
                print(
                    f"  [roi:{rname} {rm['bounds_px']}] "
                    f"non_black={rm['non_black_ratio']:.4f} luma={rm['mean_luma']:.4f} "
                    f"sat={rm['mean_saturation']:.3f} edge={rm['edge_energy']:.4f} "
                    f"dom={rm['dominant_channel']}({rm['channel_dominance_ratio']:.2f}x) "
                    f"ctr={rm['edge_centroid_norm']} bbox={rm['active_bbox_norm']} "
                    f"clip={rm['border_clip_ratios']} asym={rm['horizontal_asymmetry']:.4f} "
                    f"rgb_mean={rm['rgb_mean']} rgb_max={rm['rgb_max']} colors5b={rm['unique_colors_5bit']}"
                )
            if not rep["letterbox_ok"]:
                print(f"  [FAIL] Letterbox pure-black assertion failed on {rep['file']}", file=sys.stderr)
            if not rep["flat_band_ok"]:
                print(
                    f"  [FAIL] Flat occlusion band ratio {f['flat_occlusion_band_ratio']:.4f} "
                    f"({f['band_orientation']} {f['band_bounds_norm']}) exceeded {args.assert_max_flat_band:.4f}",
                    file=sys.stderr,
                )

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
