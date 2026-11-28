/*******************************************************************************
 * Copyright 2026 Khalid Daoud. All rights reserved.
 * Author: Khalid Daoud
 *******************************************************************************/

#ifndef CPMML_CORE_LOAD_SECTION_H
#define CPMML_CORE_LOAD_SECTION_H

// Code layout (docs/design/typed-core.md §6.4). The library's scoring code is
// one translation unit (src/api/model.cc), whose code the linker lays out in
// the order the compiler emits it, load code and scoring code interleaved:
// load code added among it moves the scoring code that follows and can fail
// the bench gate though no scoring instruction changed (P6.38's segment
// steps, ensemblemodel/segment_scope.h; P6.53's PredictorTerm warning,
// bind/binder.h). A load-only function marked CPMML_LOAD_SECTION is out of
// line in a text section of its own, which the linker places after the
// scoring code; it should call only functions the library already has out of
// line, so that the scoring code keeps its layout.
#if defined(__APPLE__) && defined(__MACH__)
#define CPMML_LOAD_SECTION [[gnu::noinline, gnu::cold, gnu::section("__TEXT,__text_load,regular,pure_instructions")]]
#elif defined(__GNUC__)
// Elsewhere cold functions go to the compilers' own section for cold code
// (.text.unlikely on ELF); only the Apple build is measured by the gate.
#define CPMML_LOAD_SECTION [[gnu::noinline, gnu::cold]]
#else
#define CPMML_LOAD_SECTION
#endif

#endif  // CPMML_CORE_LOAD_SECTION_H
