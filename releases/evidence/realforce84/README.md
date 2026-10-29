The failed84 transfer verifier checked the completed `.tar.gz.download` before
its verified rename to `.tar.gz`. Its original source and output preserve that
transfer context. It checks archive inventory, all564 committed source blobs,
empty raw physics arrays and exact preflight-loaded actor/critic/optimizer.

The failure occurred before physical integration and before PPO; it is not a
trained policy result. See `../../real-force84-preflight-failure-review.json`.
