# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_executable(xello-cli
  SOURCES
    main.cc
    playtest_runner.cc
    playtest_runner.h
  DEPS
    xello::runtime
)
