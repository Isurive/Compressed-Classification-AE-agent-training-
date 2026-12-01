> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-12-01):** the reviewer returned this re-check note as text; saved verbatim in a separate file so the submitted `report.md` keeps its recorded hash. The verdict is recorded in the ledger (WRITE-003, accept).

**REVIEW-029 addendum: re-check of WRITE-003 revision 1** (reviewer-20261201-n, 2026-12-01)

**Verdict: accept.**

I read the whole of `backbone_report.md`. Its sha256 is 88335eed…, which matches the ledger.

**Blocking items, all fixed:**
- **B1 (section 5.3, item 4):** it now matches LIT-001. Maudgalya 2021 was inspected and covers JPEG- and learned-codec-compressed training. Wei et al. is listed as unresolved and was seen only as a third-party abstract. A dedicated search is named as needed.
- **B2 (section 3, level-90 bullet):** this has been fixed.
  - It gives both unadjusted CIs: linear −0.25 [−0.47, −0.03] and dense −0.58 [−0.82, −0.33]. So level 90 is somewhat cheaper on ResNet-50 for both heads.
  - It says only the dense difference survives Holm (p 0.0045, against 0.10 for linear). I confirmed this matches REVIEW-021 §6 and O-5.
  - It keeps the width caveat and says no ResNet-34 difference is detected at L090.
- **B3:** section 7 item 1 now says "holds on average" and gives each backbone's pre-declared headline. ResNet-18 is labeled *post hoc* in both section 7 item 1 and section 3.
- **B4:** sections 5.2 and 7.4 now say "no detected accuracy benefit from top-k sparsity (M 2048)". They give +0.09 [+0.002, +0.17] as not robust after Holm, and the validation match within 0.06 pp is labeled descriptive.

**Optional points:** O-1 to O-9 are applied correctly. O-8 is covered through B2.

**Numbers:** no number changed. I spot-checked the revised text against `recompute_out.txt`: the 3.6–7.6 pp gap, the same-type 8.4–8.9 pp, and the L090 differences.

**Non-blocking nits:**
- The first open item in section 8 is out of date. REVIEW-026 has been cross-reviewed and accepted, and this draft has been reviewed.
- In section 7 item 2, "8.4–8.9 pp" could also say "same head type", as section 2 now does.
