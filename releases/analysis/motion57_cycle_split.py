"""All32 archived yaw traces: fixed1Hz gait-cycle template, descriptive only."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
import numpy as np
sha=lambda b:hashlib.sha256(b).hexdigest()
def band_rms(x,lo=4.,hi=10.):
    x=np.asarray(x,dtype=np.float64);n=len(x);w=np.hanning(n)
    f=np.fft.rfftfreq(n,.02);v=np.fft.rfft((x-x.mean())*w)
    mul=np.full(len(f),2.);mul[0]=1.
    if n%2==0:mul[-1]=1.
    p=mul*abs(v)**2/(n*np.sum(w*w))
    return float(np.sqrt(p[(f>=lo)&(f<hi)].sum()))
def cycle_split(x):
    x=np.asarray(x,dtype=np.float64);assert x.ndim==1 and len(x)%50==0
    cycles=x.reshape(-1,50);means=cycles.mean(axis=1,keepdims=True)
    centered=cycles-means;template=centered.mean(axis=0)
    residual=centered-template
    assert abs(np.mean(centered**2)-np.mean(template**2)-np.mean(residual**2))<1e-12
    expanded=np.tile(template,len(cycles));flat=residual.reshape(-1)
    total=float(np.mean(centered**2))
    return dict(cycles=len(cycles),within_cycle_rms=float(np.sqrt(total)),
        repeatable_phase_template_rms=float(np.sqrt(np.mean(template**2))),
        residual_rms=float(np.sqrt(np.mean(residual**2))),
        repeatable_phase_energy_fraction=float(np.mean(template**2)/total) if total>1e-20 else None,
        original_4_10_rms=band_rms(x),template_4_10_rms=band_rms(expanded),
        residual_4_10_rms=band_rms(flat),
        original_8p5_9p5_rms=band_rms(x,8.5,9.5),template_8p5_9p5_rms=band_rms(expanded,8.5,9.5),
        residual_8p5_9p5_rms=band_rms(flat,8.5,9.5),phase_template=template.tolist())
tt=np.arange(5000)*.02
a=cycle_split(.1*np.sin(2*np.pi*9*tt)+np.repeat(np.arange(100)*.001,50))
assert abs(a["repeatable_phase_energy_fraction"]-1)<1e-12 and a["residual_rms"]<1e-12
path=Path(sys.argv[1]);assert sha(path.read_bytes())=="c7a4ff06d7724d57c9da90f164e21b57a5c50228a8a1900d715b4aed0bd9d891"
run="motion57_line_support_diagnostic_20261027";rows=[]
with tarfile.open(path,"r:gz") as tar:
    def read(n):return tar.extractfile(run+"/"+n).read()
    mb=read("manifest.json");assert sha(mb)=="6af11cfaa063d6a54e8303cdd89fad1302a4ca2360251f7682f62e6cf46117d6"
    m=json.loads(mb)
    for job in m["results"]:
        rb=read(job["name"]+".json");nb=read(job["name"]+".npz")
        assert sha(rb)==job["report_sha256"] and sha(nb)==job["trace"]["sha256"]
        r=json.loads(rb)
        with np.load(io.BytesIO(nb),allow_pickle=False) as z:
            mask=z["quality_mask"];d=z["desired_contact"].astype(np.float64)
            assert mask.shape==(7500,8) and d.shape==(7500,8,2)
            periodic_error=float(abs(d[50:]-d[:-50]).max());assert periodic_error<.001
            for env in range(8):
                idx=np.flatnonzero(mask[:,env]);assert np.array_equal(idx,np.arange(50,7500))
                y=z["yaw_rate"][idx,env].astype(np.float64);e=z["yaw_error"][idx,env].astype(np.float64)
                assert abs(np.sqrt(np.mean(e*e))-r["per_environment"][env]["yaw_rate_rmse_rad_s"])<1.1e-6
                rows.append(dict(job=job["name"],env=env,trace_sha256=job["trace"]["sha256"],
                    desired_contact_period_error=periodic_error,error=cycle_split(e),
                    actual=cycle_split(y),command=cycle_split(y-e)))
assert len(rows)==32
print(json.dumps(dict(starts=32,records=rows,source_sha256=sha(Path(__file__).read_bytes()),
    archive_sha256=sha(path.read_bytes()),synthetic_checks_passed=True,simulation_rerun=False,
    scope="All32existing50Hz150s traces. Exactly149complete1Hz cycles after1s; desiredcontact periodicity checked. Remove eachcycle mean then fit50phasebin means overallcycles. Unwindowed within-cycle energy orthogonal decomposition exact; Hann bandpowers need not add because cross terms. Repeatability is not causality,resonance,independentvalidation or permissiontochangegates. Includesgait harmonics; no physiological diagnosis.",
    accepted=False,hardware_qualified=False),allow_nan=False))
