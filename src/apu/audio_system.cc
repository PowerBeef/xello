// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"

#include "xmetal/memory/module_info.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
}

namespace xmetal::apu {

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  (void)AvcodecLibraryVersion();
  (void)AvutilLibraryVersion();
  return "xmetal-apu";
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

}  // namespace xmetal::apu
