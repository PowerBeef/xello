# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_executable(xmetal-cli
  SOURCES
    main.cc
    playtest_runner.cc
    playtest_runner.h
  DEPS
    xmetal::runtime
)
