"""Read-only split of command/actual yaw from all32 archived motion57 instances."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
import numpy as np
digest=lambda b:hashlib.sha256(b).hexdigest()
BANDS=(("slow_0p1_0p8",.1,.8),("gait_0p8_1p2",.8,1.2),("mid_1p2_4",1.2,4),
       ("high_4_10",4,10),("upper_10_25",10,25.000001),("nine_8p5_9p5",8.5,9.5))
def split(y,c,dt=.02):
    y=np.asarray(y,dtype=np.float64);c=np.asarray(c,dtype=np.float64)
    assert y.shape==c.shape and y.ndim==1 and len(y)>=20
    e=y-c
    yy=y-y.mean();cc=c-c.mean();ee=e-e.mean()
    w=np.hanning(len(y));n=len(y)
    Y,C,E=(np.fft.rfft(x*w) for x in (yy,cc,ee))
    f=np.fft.rfftfreq(n,dt)
    multiplier=np.full(len(f),2.)
    multiplier[0]=1.
    if n%2==0: multiplier[-1]=1.
    normalization=n*np.sum(w*w)
    py,pc,pe=[multiplier*np.abs(x)**2/normalization for x in (Y,C,E)]
    cross=multiplier*np.real(Y*np.conj(C))/normalization
    assert np.allclose(pe,py+pc-2*cross,rtol=1e-10,atol=1e-15)
    selected=(f>=.1)&(f<=25)
    selected10=(f>=.1)&(f<=10)
    total=float(pe[selected].sum())
    out={}
    for name,lo,hi in BANDS:
        mask=(f>=lo)&(f<hi)
        yp,cp,ep,xp=[float(x[mask].sum()) for x in (py,pc,pe,cross)]
        assert abs(ep-(yp+cp-2*xp))<1e-12
        out[name]=dict(actual_rms=float(np.sqrt(yp)),command_rms=float(np.sqrt(cp)),
            error_rms=float(np.sqrt(ep)),cross_covariance=xp,
            error_power_fraction=ep/total if total>1e-20 else None)
    def peak(power):
        if power[selected10].sum()<1e-20: return None
        return float(f[np.flatnonzero(selected10)[np.argmax(power[selected10])]])
    covariance=float(np.mean(yy*cc))
    assert abs(float(ee.var())-(float(yy.var())+float(cc.var())-2*covariance))<1e-12
    return dict(samples=n,dt=dt,error_rmse=float(np.sqrt(np.mean(e*e))),
        actual_std=float(y.std()),command_std=float(c.std()),error_std=float(e.std()),
        actual_mean=float(y.mean()),command_mean=float(c.mean()),error_mean=float(e.mean()),
        actual_command_covariance=covariance,
        actual_command_correlation=float(np.corrcoef(y,c)[0,1]) if y.std()>1e-12 and c.std()>1e-12 else None,
        actual_increment_rms=float(np.sqrt(np.mean(np.diff(y)**2))),
        command_increment_rms=float(np.sqrt(np.mean(np.diff(c)**2))),
        peaks_0p1_10Hz=dict(actual=peak(py),command=peak(pc),error=peak(pe)),
        bands=out)
def self_test():
    t=np.arange(2500)*.02;s=np.sin(2*np.pi*9*t);z=np.zeros_like(s)
    a=split(.1*s,z);b=split(z,.1*s);d=split(.1*s,.1*s);e=split(.1*s,-.04*s)
    assert a['peaks_0p1_10Hz']['actual']==b['peaks_0p1_10Hz']['command']==9.
    assert a['bands']['nine_8p5_9p5']['command_rms']==0
    assert b['bands']['nine_8p5_9p5']['actual_rms']==0
    assert d['error_rmse']==0 and d['peaks_0p1_10Hz']['error'] is None
    assert abs(e['bands']['nine_8p5_9p5']['error_rms']-.14/np.sqrt(2))<1e-5
self_test()
path=Path(sys.argv[1])
assert digest(path.read_bytes())=='c7a4ff06d7724d57c9da90f164e21b57a5c50228a8a1900d715b4aed0bd9d891'
run='motion57_line_support_diagnostic_20261027'
records=[]
with tarfile.open(path,'r:gz') as tar:
    def read(name): return tar.extractfile(run+'/'+name).read()
    manifest_bytes=read('manifest.json')
    assert digest(manifest_bytes)=='6af11cfaa063d6a54e8303cdd89fad1302a4ca2360251f7682f62e6cf46117d6'
    m=json.loads(manifest_bytes)
    assert m['status']=='awaiting_analysis' and len(m['results'])==4
    for row in m['results']:
        report_bytes=read(row['name']+'.json')
        assert digest(report_bytes)==row['report_sha256']
        report=json.loads(report_bytes)
        trace_bytes=read(row['name']+'.npz')
        assert digest(trace_bytes)==row['trace']['sha256']
        with np.load(io.BytesIO(trace_bytes),allow_pickle=False) as file:
            metadata=json.loads(file['metadata_utf8'].tobytes().decode())
            assert metadata['command_yaw']=='yaw_rate-yaw_error' and metadata['step_dt_s']==.02
            y=file['yaw_rate'].astype(np.float64);error=file['yaw_error'].astype(np.float64)
            quality=file['quality_mask']
            assert quality.shape==y.shape==error.shape and y.shape[1]==8
            assert quality.dtype==np.bool_ and np.isfinite(y).all() and np.isfinite(error).all()
            for i in range(8):
                indices=np.flatnonzero(quality[:,i])
                assert len(indices)==7450 and np.all(np.diff(indices)==1)
                actual=y[indices,i];command=actual-error[indices,i]
                value=split(actual,command)
                score=report['per_environment'][i]
                assert abs(value['error_rmse']-score['yaw_rate_rmse_rad_s'])<=1.1e-6
                records.append(dict(name=row['name'],env=i,report_sha256=row['report_sha256'],
                    trace_sha256=row['trace']['sha256'],original_failures=score['line_failures'],**value))
assert len(records)==32
print(json.dumps(dict(archive_sha256=digest(path.read_bytes()),manifest_sha256=digest(manifest_bytes),
    analysis_source_sha256=digest(Path(__file__).read_bytes()),synthetic_self_tests_passed=True,
    starts=32,records=records,
    scope='Existing50Hz buffers only, all32 preserved. Command reconstructed as actual-error. Demeaned Hann one-sided window-normalized powers satisfy error=actual+command-2cross identity. Overlapping9Hzband is diagnostic; other fivebands partition. This is NOT a causal controller/policy ablation,58r2 replay,500Hz audit, sensor-noise estimate or new acceptance gate.',
    simulation_rerun=False,accepted=False,hardware_qualified=False),allow_nan=False))
