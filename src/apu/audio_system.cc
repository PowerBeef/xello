// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"

#include "xello/memory/module_info.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
}

namespace xello::apu {

std::string_view ModuleName() noexcept {
  (void)xello::memory::ModuleName();
  (void)AvcodecLibraryVersion();
  (void)AvutilLibraryVersion();
  return "xello-apu";
}

unsigned AvcodecLibraryVersion() noexcept {
  return avcodec_version();
}

unsigned AvutilLibraryVersion() noexcept {
  return avutil_version();
}

bool HasXma2Decoder() noexcept {
  return avcodec_find_decoder(AV_CODEC_ID_XMA1) != nullptr &&
         avcodec_find_decoder(AV_CODEC_ID_XMA2) != nullptr &&
         avcodec_find_decoder(AV_CODEC_ID_WMAPRO) != nullptr;
}

}  // namespace xello::apu
