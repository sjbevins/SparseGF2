# The digest fixtures (documentation; the suite does not run this)

`next_fixture/` and `old_fixture/` are the data folders of two tiny synthetic studies, made by the two original
framework copies (not public), read-only, with SparseGF2 at the engine of commit c2d5fd4 (the engine files are
unchanged since). Their configs sit beside them (`next_fixture_config.json`, `old_fixture_config.json`): n = 16 and
24, beta = 0 and 1, rates 0.05, 0.15 and 0.3, depth 30, six graphs per (n, beta), one circuit each: 72 trajectories
per study, 12 conditions. NEXT recorded k, d_cont and N_log; OLD its default records (k and d_cont).

`theta_fixture/` and `mixture_fixture/` were made the same way by the NEXT copy (SparseGF2 at b320608, the same
engine id, 72158e58866babfb), for the strata the first two do not reach (`theta_fixture_config.json`,
`mixture_fixture_config.json`):

- `theta_fixture`: direct sampling of two irrational angles of a theta grid (`{"count": 7, "indices": [1, 5]}`, t =
  1/6 and 5/6), n = 16, rates 0.1 and 0.3, depth 24, three graphs per angle: 12 trajectories in 4 conditions, k,
  d_cont and N_log recorded.
- `mixture_fixture`: a mixture design on a theta grid of 5 anchors (beta 0, 1/2 and 1, and t = 1/4 and 3/4), n = 8,
  `ess_target` 4, anchor share 0.5, 201 check points, rate 0.2, depth 16: 11 anchor graphs and 17 graphs in 12 fixed-m
  strata, 28 trajectories in 17 conditions, k and d_cont recorded. Its `resolved/mixture.json` holds the design NEXT
  worked out (allocation, quotas, anchor and fixed-m graph counts).

Made with, from each framework folder, with `location.data` set to a scratch folder and the data copied here (minus
`.lock`) with `"location": {"data": "data"}` in the stored configs:

    python survey.py run CONFIG

`tests/study/test_digest.py` runs each config with `sparsegf2.study` and compares digests with these folders
(`sparsegf2 study digest tests/study/data/next_fixture` prints them), and copies the NEXT and OLD folders to verify
(--adopt), digest and grow them. `golden_digests.json` pins the digests of all four (conditions, folders and graphs).
`next_strata.json` (made by `make_next_strata.py`) pins more reference values of these strata: trajectory seeds,
quotas, allocations and whole designs of one size.
