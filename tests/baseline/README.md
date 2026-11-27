# Source integrity checks

`frozen_core_sha256.txt` records the SHA-256 digest of each file under `multistate_design/` at source revision `9a4f99090d621c09d64fd1a5bd03debf65f2beaa`. This revision is the source-comparison baseline, rather than an identification of the revision installed for the study’s production calculations.

`replacement_core_sha256.txt` records the earlier replacement digests. `repair_active_registry.txt` records the subsequent additions and replacements, taking precedence where a path occurs in both registers. `test_repo_integrity.py` checks each registered file against its current digest and all other files against the original reference manifest. The historical reference and earlier register are retained unchanged.

When deliberately updating the implementation, update the affected replacement digest in the same commit and document the change. The integrity checks distinguish those updates from unintended source changes.
