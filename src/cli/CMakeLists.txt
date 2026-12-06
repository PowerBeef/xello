# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_executable(xello-cli
  SOURCES
    cli_aot_bench.cc
    cli_args.cc
    cli_corpus_smoke.cc
    cli_gpu_audio_stages.cc
    cli_internal.h
    main.cc
    playtest_runner.cc
    playtest_runner.h
  DEPS
    xello::runtime
)
