# C++ Implementation Status & Roadmap

## Ongoing C++ Maintenance & UX

### Solver & Post-Processing Enhancements
- [ ] Support non-bitvector quantified theories (unbounded integers, arrays) if required by future domains.
- [ ] Associative sharing generator: re-associate chains of one operator so that sub-terms are shared between
      different chains (common-pair extraction, as in XOR-network minimization). This is the one kind of rewrite
      that neither single-gate replacement nor rooted resynthesis windows can reach.
- [ ] Observability don't-cares for resynthesis windows with several visible instructions (they are currently
      reproduced exactly; compatible don't-cares would have to be computed jointly).
- [ ] Cheaper refutations for large resynthesis windows (6+ instructions): stronger gate-count lower bounds and
      cache keys that are canonical under input permutation.
- [ ] A portfolio driver for post-processing: results still vary by an instruction or two with `--seed`,
      `--post-process-beam-width` and the patience options, so run several configurations and keep the best.
