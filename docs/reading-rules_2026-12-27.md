# Two measurements for the merged SAE-span paper: how they are read (written 27 December 2026, before either was run)

## A. Larger radius on Gemma-2-2B with a larger gain
The stored run with gain rho/1.5 failed the check that the routed edit exceeds the calibrated cap (3 of 5 seeds).
Everything of that run is kept except the gain, which becomes k * rho/1.5.
- Levels k = 2, 4, 8, in that order. A level counts only if every check of the stored control holds, the edit-size
  check on all five seeds included. The level is chosen by the checks alone; the accuracy of a level that fails a
  check is neither read nor reported. The first level at which all checks hold is read, and no later level is run.
- It is read by the rule of the stored control, unchanged: lifted / lifted by less than one point / not lifted /
  undecided for the current-task accuracy against the unedited model, and the two clauses of P4-H1 (below 40% on every
  seed; mean above 55%). The registered verdict on P4-H1 does not change.
- If no level up to 8 holds the checks, the control gives no result on Gemma-2-2B.
- The run is not registered and was decided after the failed check was known.

## B. Static steering that is not told the skill (experiment 7 of the plan of 21 December)
The design, primary test and decision rule are those of docs/hypotheses_2026-12-21_protocols.md, section 7.
Choices that the plan leaves open, fixed now:
- The single CAA vector (arm b) is the one with the highest lift on the validation split at strength rho_cal.
- Strengths 2^-8 to 4 in factors of two; if an arm's curve does not reach down to the graft's lift, the strength is
  halved further (down to 2^-12), as in the stored protocol.
- Reading at a lift: log-log interpolation on the lower envelope of an arm's (lift, KL) points. If the graft's lift lies
  above every point of an arm, the KL at the highest point is used as a lower bound on that arm's KL; a seed read in
  this way can count toward "refuted" or "undecided" but not toward "supported". If the arm has no value, the primary
  test is not computed.
- Primary: ln of the ratio of arm (a)'s KL at the graft's lift to the graft's KL; 95% t interval over the ten grafts
  and the exact two-sided sign-flip test of ln(ratio) - ln 5. "Supported" (label-free steering costs less than five
  times the graft) if the upper limit of the ratio is below 5; "refuted" if the lower limit is above 5; else undecided.
- Second: the interval per model; the same at half the graft's lift; arms (b) and (c) under Holm; the registered
  clause (ratio below 5 on two of five seeds) per model.
- The bootstrap over calibration prompts that the plan mentions as a description is not run.
- Checks before the result is read: the labeled CAA sweep on Gemma-2-2B returns the stored float32 KL of 0.006396 at
  strength 1 and 0.0003914 at 0.25 (within 1%); the part of each graft's edit outside its span is below 1e-6 of its norm.
