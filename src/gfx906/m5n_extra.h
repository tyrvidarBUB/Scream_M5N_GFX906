// m5n_extra.h (port-local, 25 Dec 2026): the few spellings engine-m5n's sources use that the shared scream-mi50
// gfx906_compat.h (written for engine/ + engine-q4e) does not carry. Force-included after gfx906_compat.h.
// engine-m5n is a sibling codebase (Megla123/Scream-P100 engine-m5n @ dcf333f, CUDA sm_60): it writes CUDA's
// `half` / `half2` type names beside __half/__half2, which HIP spells only with the underscores.
// (Same two lines as the engine-mg port's mg_extra.h — §5.22.)
#pragma once
#include <hip/hip_fp16.h>

using half  = __half;
using half2 = __half2;