//! Fuse the two searches in text space. Preserve one real token path for
//! each surface form, so missing scores and ILME never use retokenized text.
use super::{require, Result, SirloinBackend, TurnCandidate, TurnRescorer};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct RevisionInput<'a> {
    /// Empty when the encoder retains the causal frontend for Pass 2.
    pub spikes: &'a [f32],
    pub bins: u32,
    pub day: i32,
}

fn checked_scores(paths: &[Vec<i32>], scores: Vec<f64>) -> Result<Vec<f64>> {
    require(
        paths.len() == scores.len() && scores.iter().all(|s| s.is_finite()),
        "Incomplete or invalid acoustic teacher scores",
    )?;
    Ok(scores)
}

impl TurnRescorer {
    pub(super) fn union(
        &self,
        whisper: &mut dyn SirloinBackend,
        input: RevisionInput<'_>,
        causal: &mut Vec<TurnCandidate>,
    ) -> Result<()> {
        require(
            input.bins > 0 && input.bins <= whisper.manifest().pass2_max_bins,
            "Pass-2 union requires a dual-mode pack and an arrived prefix",
        )?;
        let revision = Self::deduplicate_with_digits(
            &whisper.turn_nbest_revision(
                input.spikes,
                input.bins,
                input.day,
                self.extras.pass2_union_beam,
                48,
            )?,
            self.preserve_digits,
        )?;

        // Keep causal order for ties. A shared text may use different
        // segmentations on each side, with independent alias log-sums.
        let mut indices: HashMap<_, _> = causal
            .iter()
            .enumerate()
            .map(|(i, p)| (p.text.as_str(), i))
            .collect();
        let mut pass2 = vec![None; causal.len()];
        let mut new = Vec::new();
        for p in revision {
            if let Some(i) = indices.remove(p.text.as_str()) {
                pass2[i] = Some(p.raw_logprob);
            } else {
                new.push(p);
            }
        }
        let missing: Vec<_> = causal
            .iter()
            .zip(&pass2)
            .filter_map(|(p, score)| score.is_none().then_some(&p.tokens))
            .cloned()
            .collect();
        let mut teacher = if missing.is_empty() {
            Vec::new()
        } else {
            checked_scores(&missing, whisper.score_revision_paths(&missing)?)?
        }
        .into_iter();

        let w = self.extras.pass2_weight;
        for (candidate, score) in causal.iter_mut().zip(pass2) {
            let revised = score.unwrap_or_else(|| teacher.next().expect("validated teacher count"));
            candidate.raw_logprob = (1. - w) * candidate.raw_logprob + w * revised;
        }
        if !new.is_empty() {
            let paths: Vec<_> = new.iter().map(|p| p.tokens.clone()).collect();
            let live = checked_scores(&paths, whisper.score_live_paths(&paths)?)?;
            for (mut candidate, score) in new.into_iter().zip(live) {
                candidate.raw_logprob = (1. - w) * score + w * candidate.raw_logprob;
                causal.push(candidate);
            }
        }
        Ok(())
    }
}
