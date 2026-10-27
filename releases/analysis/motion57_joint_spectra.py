"""Read-only all32 joint target/actual spectra; no simulation or causal claim."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
import numpy as np
digest=lambda b:hashlib.sha256(b).hexdigest()
JOINTS=("j1","j11","j111","j1111","j2","j21","j211","j2111","j3","j4")
BANDS=(("gait_0p8_1p2",.8,1.2),("high_4_10",4,10),("upper_10_25",10,25.000001),("nine_8p5_9p5",8.5,9.5))
def spectra(a):
    a=np.asarray(a,dtype=np.float64)
    assert a.ndim==1 and len(a)>10 and np.isfinite(a).all()
    n=len(a);w=np.hanning(n);f=np.fft.rfftfreq(n,.02)
    fft=np.fft.rfft((a-a.mean())*w)
    mul=np.full(len(f),2.);mul[0]=1.
    if n%2==0:mul[-1]=1.
    power=mul*np.abs(fft)**2/(n*np.sum(w*w))
    subset=(f>=.1)&(f<=10)
    peak=float(f[np.flatnonzero(subset)[np.argmax(power[subset])]]) if power[subset].sum()>1e-20 else None
    return dict(std=float(a.std()),mean=float(a.mean()),peak_0p1_10Hz=peak,
        band_rms={name:float(np.sqrt(power[(f>=lo)&(f<hi)].sum())) for name,lo,hi in BANDS})
t=np.arange(2500)*.02
test=spectra(.1*np.sin(2*np.pi*9*t)+.3)
assert test["peak_0p1_10Hz"]==9. and abs(test["band_rms"]["nine_8p5_9p5"]-.1/np.sqrt(2))<1e-6
assert all(v==0 for v in spectra(np.zeros_like(t))["band_rms"].values())
archive=Path(sys.argv[1]);assert digest(archive.read_bytes())=="c7a4ff06d7724d57c9da90f164e21b57a5c50228a8a1900d715b4aed0bd9d891"
run="motion57_line_support_diagnostic_20261027"
rows=[]
with tarfile.open(archive,"r:gz") as tar:
    def read(name): return tar.extractfile(run+"/"+name).read()
    mb=read("manifest.json");assert digest(mb)=="6af11cfaa063d6a54e8303cdd89fad1302a4ca2360251f7682f62e6cf46117d6"
    m=json.loads(mb);assert len(m["results"])==4
    for job in m["results"]:
        rb=read(job["name"]+".json");nb=read(job["name"]+".npz")
        assert digest(rb)==job["report_sha256"] and digest(nb)==job["trace"]["sha256"]
        report=json.loads(rb);assert list(report["joints"])==list(JOINTS)
        with np.load(io.BytesIO(nb),allow_pickle=False) as z:
            metadata=json.loads(z["metadata_utf8"].tobytes().decode())
            assert metadata["step_dt_s"]==.02 and metadata["actual_joint_order"]=="model action joint order"
            q=z["q"].astype(np.float64);target=z["target"].astype(np.float64)
            qd=z["qdot"].astype(np.float64);raw=z["raw"].astype(np.float64)
            mask=z["quality_mask"];assert q.shape==target.shape==qd.shape==raw.shape
            assert q.shape[:2]==mask.shape and q.shape[-1]==10 and mask.shape[1]==8
            for env in range(8):
                idx=np.flatnonzero(mask[:,env]);assert len(idx)==7450 and np.all(np.diff(idx)==1)
                joints={}
                for j,name in enumerate(JOINTS):
                    qa=q[idx,env,j];ta=target[idx,env,j]
                    joints[name]=dict(actual_angle_rad=spectra(qa),target_angle_rad=spectra(ta),
                        tracking_residual_rad=spectra(qa-ta),actual_velocity_rad_s=spectra(qd[idx,env,j]),
                        raw_request_dimensionless=spectra(raw[idx,env,j]),
                        tracking_rms_rad=float(np.sqrt(np.mean((qa-ta)**2))))
                rows.append(dict(job=job["name"],env=env,report_sha256=job["report_sha256"],
                    trace_sha256=job["trace"]["sha256"],joints=joints))
assert len(rows)==32
print(json.dumps(dict(starts=32,records=rows,archive_sha256=digest(archive.read_bytes()),
    source_sha256=digest(Path(__file__).read_bytes()),synthetic_checks_passed=True,
    scope="All32 existing50Hz traces; actual q/qdot and processed target in action joint order. Hann one-sided AC band RMS; raw is dimensionless, q/target in rad and qdot in rad/s. This is not a causal actuator/contact/controller isolation, a59 replay, a500Hz audit or a new gate. Spectral amplitudes alone cannot establish forcing direction or alias-free mechanical resonance.",
    simulation_rerun=False,accepted=False,hardware_qualified=False),allow_nan=False))
