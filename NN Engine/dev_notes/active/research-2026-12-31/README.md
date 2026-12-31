# How other engines grew: the reading brief (2026-12-30)

One reader per engine (two for Stockfish), one report each, all in the format below, so a later reader can lay them side by side.

**The question.** How did this engine actually get stronger: what came in which order, what it was worth, what was taken out again and why, and
what only worked once something else was there? We want ideas and warnings, **not a copy**. Our engine (AlphaUX) has a hand-written evaluation, is
about 2870 on the CCRL 40/15 list by our own estimate, and aims at 3300 with a hand-written evaluation before it trains its own network.
It should stay distinctive: what suits an engine with unusual evaluation parts is worth more to us than one more standard constant.

## Material
- Histories: `E:\chess_data\engines\histories\<engine>\` with `logs\<release>.txt` (every commit since the release before it: `=== hash date author`, message,
  size of the change), `src\<release>\` (the source tree of each release) and `repo\` (the clone). Newest commits: `logs\zz_after_last_tag.txt`.
- Stockfish also has `filtered\eval_sf_*.txt` and `filtered\search_sf_*.txt`: only commits that touch those files, commits without a functional change left out.
- What we already know, not to be repeated: `../../reference/` (start with `sf-evolution-fact-sheets-2026-07-05.md`, `sf-source-evolution-bank-2026-07-06.md`,
  `sf-pruning-schedules-comparison.md`, and the `*-giants-*` and `ethereal-*` / `reckless-*` files for your engine).
- Our engine, for the last section only: `../../current/SEARCH-V2.md`, `../../current/EVAL-V2-CURRENT-CONFIG.md` (§0 and §1a), `../../current/OPTIMIZATION_LOG.md` (the headlines).

## Rules
- Read the log **and** the code. A commit message says what the author believed; check in the source of the release what the thing really was.
- Every claim carries its source: commit hash, or release + file + function. No source means it is your inference: write "(inference)".
- Quote gains as the commit gives them (Elo with error bars, or the test bounds and the number of games). A passed test with bounds [0, 5] is not "+5 Elo";
  write "passed [0, 5]". Most commits before 2013 carry no test: say "no number".
- **Selection:** the log holds what was committed. Ideas that failed are mostly missing, so "nobody tried X" does not follow from the log. Say so where it matters.
- Do not tell a story the evidence does not carry. "Unclear" is a good answer. If something contradicts the pattern you are describing, report it.
- Read only. No builds, no engine runs, no WSL, no edits outside your own report. The machine is playing timed games: no wide `git log -S` / `git blame` sweeps,
  no recursive searches over the histories root or over the AlphaUX tree; use the prepared text files, and single `git show <hash>` calls where a diff matters.
- Write your report as you go, section by section, so that nothing is lost if you run out of room. About 350 to 600 lines.

## Report format (the same headings, in this order)
1. **The short version**: at most 12 bullets, the most useful first.
2. **Timeline**: a table, one row per release: date · what was added · what was removed · measured gain of the biggest items · rating jump if the log states one.
3. **What came in, by subsystem**: for each lasting part: first version, how it changed, what it was worth at each step, its form in the last release.
4. **Taken out, undone or simplified**: what, when, how long it had been in, the stated reason, and whether it ever came back in another form.
5. **Worked only after something else**: pairs or chains (B failed or was small until A was in), with the evidence. This section matters most to us.
6. **Tried more than once**: ideas with several attempts, and what differed in the one that stayed.
7. **How they worked**: test method, tuning method, when they retuned, what they did in quiet stretches, changes of method and what followed.
8. **Unusual**: what this engine did that the others you know did not.
9. **Against our engine**: at most 15 items. For each: what they had, what we have (name the section of our document), and one of: we have it / we have it in
   another form / we tried it (result) / we do not have it. Do not rank or recommend here.
10. **What you could not settle**, and what you did not read.
