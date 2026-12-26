use super::*;

#[test]
fn stable_beam_three_ties_keep_both_stop_types_and_separate_the_budget_winner() -> Result<()> {
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "sirloin")?;
    let pack = crate::support::speech(2);
    let meta = std::fs::read(pack.0.join("tokenizer_meta.json"))?;
    let tokenizer = WhisperTokenizer::parse(&meta, None, 32, true)?;
    let beam = Beam::new(&ctx.gpu, 32, 3, 4, 3)?;
    let mask = ctx.gpu.upload(&tokenizer.mask)?;
    let mut search = Live::new(&ctx.gpu, beam, &tokenizer, &mask, 3)?;
    let committed = [7, 8];
    // Supply exact post-normalization LPs. This separates the tie-breaking
    // rule from any floating-point variation in the full-vocabulary softmax.
    let mut step = |search: &Live, stops: &[f32], capture: bool| -> Result<()> {
        let mut rows = vec![-100f32; 3 * LIVE_ROW as usize];
        for (i, &stop) in stops.iter().enumerate() {
            let at = i * LIVE_ROW as usize;
            rows[at] = stop;
            rows[at + 1] = if i == 0 {
                tokenizer.wait
            } else {
                tokenizer.eos
            } as f32;
            for j in 0..3 {
                rows[at + 2 + j] = f32::from_bits(9 + j as u32);
                rows[at + 18 + j] = if stops.len() == 1 {
                    -0.125 * (j + 1) as f32
                } else {
                    -10.
                };
            }
        }
        search.rows.write(&rows, 0)?;
        let mut batch = ctx.record()?;
        search.advance(&mut batch, None, capture)?;
        batch.submit()?;
        Ok(())
    };
    step(&search, &[-1.5], true)?;
    step(&search, &[-0.375, -0.25, -3.], true)?;
    let candidates = search.candidates(&committed)?;
    assert_eq!(search.beam.steps()?, 2);
    assert_eq!(candidates.len(), 3);
    assert_eq!(search.result(&committed)?.token_ids, [7, 8, 9]);
    for (i, stop) in [StopReason::Wait, StopReason::Eos].into_iter().enumerate() {
        let h = &candidates[i].hypothesis;
        assert_eq!(h.token_ids, [7, 8, 9 + i as i32]);
        assert_eq!(h.token_logprobs, [0., 0., -0.125 * (i + 1) as f32]);
        assert_eq!(h.mean_logprob, h.token_logprobs[2]);
        assert_eq!(h.stop, Some(stop));
        assert_eq!(candidates[i].acoustic_tail_sum, -0.5);
    }
    assert_eq!(candidates[2].hypothesis.token_ids, committed);
    assert_eq!(candidates[2].acoustic_tail_sum, -1.5);
    search.beam.restart(1, 4)?;
    step(&search, &[-5.], true)?;
    let candidates = search.candidates(&committed)?;
    assert_eq!(search.result(&committed)?.stop, Some(StopReason::Budget));
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].hypothesis.stop, Some(StopReason::Wait));
    search.beam.restart(1, 4)?;
    step(&search, &[-5.], false)?;
    assert!(search.candidates(&committed)?.is_empty());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
