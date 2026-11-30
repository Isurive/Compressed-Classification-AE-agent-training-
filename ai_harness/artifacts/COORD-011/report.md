# COORD-011: wording fixes after REVIEW-023

Coordinator: `claude-orient-20261122-a`. Date: 2026-11-30.

REVIEW-023 accepted COORD-010 with no blocking points. This task applies its optional points O-1 to O-7. They are wording only, with one addition: the ResNet-50 retention figures 98.8% and 99.1%, from R50-001 `analysis.md` (98.76 and 99.09).

| Point | File and place | Change |
| --- | --- | --- |
| O-1 | draft §7.7, tuning caveats | "features are about 4 times smaller per element" becomes "features have about 4 times smaller per-element variance" |
| O-2 | draft §9, absolute accuracy | the 98.3–98.9% retention is labelled ResNet-18, and ResNet-50's 98.8% / 99.1% is added |
| O-3 | draft §8, closing sentence | "0.73 pp (linear, narrowly) and 0.54 pp (dense)" |
| O-4 | draft §5 | "152 head-training runs (150 on ResNet-50 plus 2 ResNet-18 checks)" |
| O-5 | DECISIONS, dense-vs-linear row | "the change from ResNet-18's +0.19 pp (not detected) is untested" |
| O-6 | DECISIONS, step-4 row | V1 described as the plan's recommendation, chosen by the user after the trade-off was explained |
| O-7 | status E2e, capacity row | says R50-001 gives 25.0 M against 2.0 M but not the ResNet-18 ratio |

Revision-log entries were added: status.md revision 8, draft revision 9, and a DECISIONS change-log line. O-8 applies to `WORK_SUMMARY.md`, which is outside the ledger, and was applied there. No number changed apart from the addition noted above.
