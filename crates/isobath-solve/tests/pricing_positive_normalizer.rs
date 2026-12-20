use isobath_graph::{EdgeKind, Path, Segment, SpliceGraph};
use isobath_likelihood::EndModel;
use isobath_reads::ReadClass;
use isobath_solve::pricing::{price_k_result, PriceConfig, PricingCtx};

fn merging_sources() -> isobath_graph::GraphExport {
    let mut g = SpliceGraph::new(vec![
        Segment { id: 0, start: 0, end: 1 },
        Segment { id: 1, start: 2, end: 3 },
    ]);
    g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
    g.add_source(0, true);
    g.add_source(1, true);
    g.add_sink(1, true);
    g.export()
}

#[test]
fn zero_normalizer_source_cannot_prune_valid_longer_path() {
    let g = merging_sources();
    for (t5, t3) in [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0)] {
        let em = EndModel { t5, t3, ..EndModel::default() };
        assert!(em.validate_joint().is_ok());
        assert_eq!(em.joint_normalizer(1.0), 0.0);
        assert!(em.joint_normalizer(2.0) > 0.0);
        // Exercise an empty objective and a declared class with zero or positive weight.
        // Its one-base cell has zero mass in all these atom/atom-free models.
        for classes in [vec![], vec![ReadClass {
            chain: vec![0], gstart_q: 0, gend_q: 0, polya: false,
            count: 1.0, n_reads: 1, alts: vec![], err_alts: vec![],
            junction_error: 0.0, at_start: false, at_end: false,
            start_off: 10, end_off: 10, termini: vec![],
        }]] {
            let ctx = PricingCtx::new(&g, &classes, &em);
            for observation_weight in [0.0, 1.0] {
            let weights = vec![observation_weight; classes.len()];
            for dominance in [false, true] {
                let got = price_k_result(&ctx, &weights, PriceConfig { dominance, lambda_j: 0.0, ..PriceConfig::default() }, 8);
                assert!(!got.truncated);
                assert_eq!(got.candidates.len(), 1, "t5={t5}, t3={t3}, dominance={dominance}");
                assert_eq!(got.candidates[0].path, Path(vec![0, 1]));
                assert_eq!(got.candidates[0].value, 0.0);
                assert_eq!(got.states, 3);
            }
            }
        }
    }
}

#[test]
fn zero_normalizer_boundary_keeps_budget_diagnostics() {
    let g = merging_sources();
    let em = EndModel { t5: 1.0, t3: 1.0, ..EndModel::default() };
    let ctx = PricingCtx::new(&g, &[], &em);
    for dominance in [false, true] {
        for state_budget in 0..=3 {
            let got = price_k_result(&ctx, &[], PriceConfig { dominance, lambda_j: 0.0, state_budget }, 8);
            assert_eq!(got.states, state_budget);
            assert_eq!(got.truncated, state_budget < 3);
            assert_eq!(got.candidates.len(), usize::from(state_budget == 3));
            if let Some(c) = got.candidates.first() {
                assert_eq!(c.path, Path(vec![0, 1]));
                assert_eq!(c.truncated, got.truncated);
                assert_eq!(c.states, got.states);
            }
        }
    }
}
