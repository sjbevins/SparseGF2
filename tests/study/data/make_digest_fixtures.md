# The digest fixtures (documentation; the suite does not run this)

`next_fixture/` and `old_fixture/` are the data folders of two tiny synthetic studies, made by the two original
framework copies of the SmallWorldMIPT project, read-only, with SparseGF2 at the engine of commit c2d5fd4 (the engine
files are unchanged since). Their configs sit beside them (`next_fixture_config.json`, `old_fixture_config.json`):
n = 16 and 24, beta = 0 and 1, rates 0.05, 0.15 and 0.3, depth 30, six graphs per (n, beta), one circuit each: 72
trajectories per study, 12 conditions. NEXT recorded k, d_cont and N_log; OLD its default records (k and d_cont).

Made with, from each framework folder, with `location.data` set to a scratch folder and the data copied here
(minus `.lock`) with `"location": {"data": "data"}` in the stored configs:

    python survey.py run CONFIG        # NEXT: studies/2026-10-28-ws-survey-next, OLD: studies/2026-10-22-ws-survey

`tests/study/test_digest.py` runs the NEXT config with `sparsegf2.study` and compares digests with these folders
(`sparsegf2 study digest tests/study/data/next_fixture` prints them), and copies each folder to verify (--adopt),
digest and grow it.
