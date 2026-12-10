---
paths:
  - "NN Engine/**/*.{cpp,h,pyx}"
---

# C++ and Cython code in `NN Engine/` (loads with those files; moved from NN Engine/CLAUDE.md)

## Code style

- **Reuse, don't redefine.** Call the existing eval / move-gen / cache / hashing helpers. Define logic once.
- Functions `camelCase` (some eval functions are `snake_case` — follow the neighbouring code); locals,
  globals and struct members `snake_case`; constants `UPPER_SNAKE_CASE`; types `PascalCase`. **Tabs** for
  indentation. `uint64_t` for bitboards; explicit types over `auto`; `constexpr` for compile-time constants.
  `/* ... */` header comments on non-trivial functions; keep the `@author: Ranuja Pinnaduwage` banner.
- **Comments explain *what* and *why*, never *that it was added*.** No `// Phase 7 fix`, `// NEW:`, or
  AI-dialogue comments. Good: `// Skip pinned defenders when scoring captures`.
- **No magic numbers** for eval or search thresholds — use (or add to) the named constants in
  `cpp_bitboard.h` / `search_engine.h`. **In persistent docs cite STABLE symbols**, not line numbers.
- **Hot code.** Eval and move generation run millions of times per search: no heap allocations or logging in
  hot loops; use the existing caches rather than recomputing.
- **New experiment knobs default OFF and byte-identical**, with the rationale and the measured result in the
  comment beside them.

## Every diagnostic print goes behind the existing flag guard FIRST, `getenv` second

Use `if (g_capture_eval_breakdown && std::getenv("X"))` — the flag is false in the search path and
short-circuits the `getenv` away. An unguarded `getenv` in the capture loop cost **7.5% peak NPS** and
inflated run-to-run spread from 0.8% to 6.7%. ☠️ **Byte-identity cannot see this** — node counts were
identical throughout.
