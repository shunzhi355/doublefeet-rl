import hashlib

import pytest
from tools.trace_motion54_observational import JOBS, PROOFS, verify_receipt


def test_fixed_six_jobs_preserve_all_model_case_pairs():
    assert len(JOBS) == 6
    assert JOBS[:2] == (("54", "feedback_q1_qd1"), ("51", "feedback_q1_qd1"))
    assert all([v for v, n in JOBS if n == name] == ["54", "51"]
               for name in ("feedback_q1_qd1", "mixed_line_1", "mixed_line_7"))


@pytest.mark.parametrize("missing", [None, *PROOFS])
def test_each_same_run_integrity_proof_required(tmp_path, missing):
    path = tmp_path / "trace.npz"
    path.write_bytes(b"fixture")
    receipt = dict(path=str(path), sha256=hashlib.sha256(b"fixture").hexdigest(),
                   bytes=7, step_dt_s=0.02, **dict.fromkeys(PROOFS, True))
    if missing is None:
        verify_receipt(receipt, path)
    else:
        receipt[missing] = False
        with pytest.raises(ValueError, match="nonmutation"):
            verify_receipt(receipt, path)
