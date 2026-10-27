"""Describe every historical/current failure across all2048 exposed auxiliary pairs."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


p = Path(sys.argv[1])
expected = sys.argv[2]
assert sha(p.read_bytes()) == expected
run = "aux61_three_seed_controls_20261027"
out = []
with tarfile.open(p, "r:gz") as tar:

    def read(n):
        return tar.extractfile(run + "/" + n).read()

    mb = read("manifest.json")
    m = json.loads(mb)
    assert sha(mb) == "d93a6f9a3e315acbaac9c1cb985a2ea419491be7df73c6c38730f5fe94d247df"
    assert (
        m["candidate_sha256"] == "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872"
    )
    cb = read("comparison.json")
    assert (
        sha(cb)
        == m["comparison_sha256"]
        == "68f62096aa61841427db3427e20dc8fdc1c0ee0593ca94eebb963aaa469bf637"
    )
    comparisons = json.loads(cb)
    assert [c["seed"] for c in comparisons] == [217, 216, 215, 214]
    for c in comparisons:
        seed = c["seed"]
        name = "reference61_seed217" if seed == 217 else f"candidate61_seed{seed}"
        b = read(name + ".json")
        h = (
            m["reference_file_sha256"][name + ".json"]
            if seed == 217
            else next(v["report_sha256"] for v in m["results"] if v["name"] == name)
        )
        assert sha(b) == h
        r = json.loads(b)
        d = r["initial_domain"]
        assert len(c["pairs"]) == 512 and [v["env"] for v in c["pairs"]] == list(range(512))
        rows = []
        for pair in c["pairs"]:
            i = pair["env"]
            assert pair["policy61"] == r["per_environment"][i]
            if not any(pair[f"policy{k}"]["stage_failures"] for k in (57, 58, 59, 60, 61)):
                continue
            rows.append(
                dict(
                    env=i,
                    mu=d["contact_mu"][i],
                    mass=d["base_mass_kg"][i],
                    action_delay=d["action_delay_steps"][i],
                    measurement_delays={k: v[i] for k, v in d["measurement_delay_steps"].items()},
                    policies={
                        str(k): dict(
                            failures=pair[f"policy{k}"]["stage_failures"],
                            yaw_rmse=pair[f"policy{k}"]["yaw_rate_rmse_rad_s"],
                            mean_yaw_error=pair[f"policy{k}"]["mean_yaw_rate_rad_s"]
                            - pair[f"policy{k}"]["mean_command_yaw_rate_rad_s"],
                            clearance=[
                                f["swing_clear_fraction"] for f in pair[f"policy{k}"]["feet_phase"]
                            ],
                            stance=[
                                f["stance_loaded_fraction"]
                                for f in pair[f"policy{k}"]["feet_phase"]
                            ],
                        )
                        for k in (57, 58, 59, 60, 61)
                    },
                )
            )
        out.append(
            dict(
                seed=seed,
                all512_checked=True,
                passed=c["passed"],
                survivors=c["survivors"],
                failed_in_any_of_five_policies=rows,
            )
        )
print(
    json.dumps(
        dict(
            archive_sha256=expected,
            manifest_sha256=sha(mb),
            comparison_sha256=sha(cb),
            all2048_checked=True,
            records=out,
            source_sha256=sha(Path(__file__).read_bytes()),
        scope=(
            "Descriptive recorded initial domains only; not causal attribution, "
            "independent qualification or exact future RNG pairing."
        ),
            accepted=False,
            hardware_qualified=False,
        ),
        allow_nan=False,
    )
)
