# Deprecated adaptation results

**Do not cite these tables as evidence of an online improvement.** The tables and candidate pools in this directory predate both the chronological ordering fix and the exclusion of later same-day training blocks. The ordering audit found 226 reversed pairs on days 39–44 and 649/713 validation trials shifted across the full cohort.

The [chronology-corrected summary](../wer2_adapt_v2_fixed/unsup_adapt_summary.md) reports 62 baseline C top-1 edits versus 62–75 across causal adaptation arms on days 39–44. The [JSON ledger](../wer2_adapt_v2_fixed/unsup_adapt_summary.json) reports 39 LM-rescored MBR edits for `mm_causal_a0.25` versus 40 for the baseline.

Those figures are historical. The corrected-order run still used same-day training pools, bidirectional candidates and incomplete LM lookups. It does not establish performance under the stricter block cutoff, causal-only search and complete LM coverage.
