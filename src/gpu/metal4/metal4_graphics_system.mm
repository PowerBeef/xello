// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/metal4_graphics_system.h"

#include "xmetal/gpu/ucode/module_info.h"
#include "xmetal/memory/module_info.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>

namespace xmetal::gpu::metal4 {

std::string_view Metal4GraphicsSystem::BackendName() const noexcept { return "metal4"; }

Metal4HardwareCapabilities ProbeMetal4Capabilities() noexcept {
  Metal4HardwareCapabilities caps{};
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device != nil) {
      caps.has_device = true;
      caps.supports_apple9 = [device supportsFamily:MTLGPUFamilyApple9] == YES;
      caps.supports_apple10 = [device supportsFamily:MTLGPUFamilyApple10] == YES;
      caps.supports_apple11 = [device supportsFamily:MTLGPUFamilyApple11] == YES;
      caps.supports_metal4 = [device supportsFamily:MTLGPUFamilyMetal4] == YES;
      caps.supports_metalfx4 = [MTLFXSpatialScalerDescriptor supportsMetal4FX:device] == YES;
      const char* utf8_name = [[device name] UTF8String];
      if (utf8_name != nullptr) {
        caps.device_name = utf8_name;
      }
#if !__has_feature(objc_arc)
      [device release];
#endif
    }
  }
  return caps;
}

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  (void)xmetal::gpu::ucode::ModuleName();
  return "xmetal-gpu-metal4";
}

}  // namespace xmetal::gpu::metal4
