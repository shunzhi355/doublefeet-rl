The failed84 transfer verifier checked the completed `.tar.gz.download` before
its verified rename to `.tar.gz`. Its original source and output preserve that
transfer context. It checks archive inventory, all564 committed source blobs,
empty raw physics arrays and exact preflight-loaded actor/critic/optimizer.

The failure occurred before physical integration and before PPO; it is not a
trained policy result. See `../../real-force84-preflight-failure-review.json`.

The successful84r2 integrity and semantic reviewers additionally check all706
archive entries,564 committed source blobs,336 raw gate rows,8 continuous force
traces, terminal weights/Adam,23 initial pairings against the preserved68/76/83
archives and512 auxiliary reported-metric gates. Native CUDA preflight evidence
is preserved; its CUDA arithmetic replay is not rerun on the local CPU environment.
