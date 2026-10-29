"""CPU-only necessary static screen; prescribed poses are never recovery executions."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
import scipy

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES, load_specs
from tools.frame_coordinates import rotation_xyzw
from tools.model_io import mesh_path, origin, read_stl, transform, vector
from tools.static_support import UrdfTree, support_certificate
from tools.train_payload import sha


def collision_vertices(tree, urdf):
    result = {}
    sources = {str(urdf):sha(urdf)}
    for name,link in tree.links.items():
        clouds = []
        for collision in link.findall('collision'):
            geometry = collision.find('geometry')
            mesh,box = geometry.find('mesh'),geometry.find('box')
            if mesh is not None:
                path = mesh_path(mesh.get('filename'),urdf)
                vertices = read_stl(path)*vector(mesh.get('scale','1 1 1'))
                sources[str(path)] = sha(path)
            elif box is not None:
                size = vector(box.get('size'))
                vertices = np.array(list(itertools.product((-1.,1.),repeat=3)))*size/2
            else:
                raise ValueError('Only the pinned mesh/box collision geometry is supported')
            clouds.append(transform(vertices,origin(collision.find('origin'))))
        result[name] = np.concatenate(clouds)
    return result,sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload-directory',type=Path,required=True)
    parser.add_argument('--native-motion-trace',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=root).strip()
    assert not args.output.exists()
    urdf = root/'src/doublefeet_rl/assets/data/doublefeet/robot.urdf'
    metadata_path = urdf.with_name('model.json')
    model = json.loads(metadata_path.read_text())
    tree = UrdfTree(urdf)
    assert tree.names==model['joint_names']
    specs = load_specs(args.payload_directory)
    contacts = []
    for name,offset,size in zip(model['foot_names'],model['foot_sole_offsets'],
                               model['foot_sole_box_sizes'],strict=True):
        for x,y in itertools.product((-1.,1.),repeat=2):
            contacts.append((name,np.asarray(offset)+[x*size[0]/2,y*size[1]/2,0.]))
    # Validate dynamic FK against already-recorded native positions, without
    # querying, advancing or modifying a simulator.
    errors = []
    with np.load(args.native_motion_trace,allow_pickle=False) as raw:
        for tick in np.linspace(0,len(raw['q'])-1,25,dtype=int):
            for env in np.flatnonzero(raw['first_active'][tick]):
                pose = np.eye(4)
                pose[:3,:3] = rotation_xyzw(raw['frame_root_quaternion_xyzw'][tick,env])
                pose[:3,3] = raw['frame_root_position'][tick,env]
                state = tree.forward(raw['q'][tick,env],pose)
                heights = np.array([tree.point(state,name,point)[2]
                                    for name,point in contacts]).reshape(2,4).min(-1)
                errors.extend(np.abs(heights-raw['minimum_clearance'][tick,env]).tolist())
    assert errors and max(errors)<2e-5,('URDF/native FK disagreement',max(errors))
    clouds,sources = collision_vertices(tree,urdf)
    lower = np.array([float(j.find('limit').get('lower'))*.95 for j in tree.joints])
    upper = np.array([float(j.find('limit').get('upper'))*.95 for j in tree.joints])
    records = []
    for arms in ('neutral','raised_with_crouch'):
        for angle in np.linspace(0,1.2,25):
            q = np.zeros(10)
            q[[1,2,5,6]] = [angle,-angle,-angle,angle]
            if arms=='raised_with_crouch':
                q[[8,9]] = [angle/1.2,-angle/1.2]
            state = tree.forward(q)
            feet = np.array([tree.point(state,name,point) for name,point in contacts])
            assert np.ptp(feet[:,2])<1e-6
            pose = np.eye(4)
            pose[2,3] = -feet[:,2].min()
            state = tree.forward(q,pose)
            minima = {name:float(transform(vertices,state['frames'][name])[:,2].min())
                      for name,vertices in clouds.items()}
            ground_clear = min(minima.values())>=-1e-7
            for name,spec in zip(CASE_NAMES,specs,strict=True):
                for mu in (.3,.65):
                    certificate = support_certificate(tree,state,contacts,spec['bodies_after'],
                        1.6671305*.85,8.*.9,lower,upper,mu)
                    records.append(dict(arms=arms,crouch_parameter_rad=float(angle),q_rad=q.tolist(),
                        prescribed_root_height_m=float(pose[2,3]),payload_case=name,assumed_mu=mu,
                        ground_geometry_clear=ground_clear,minimum_body_heights_m=minima,
                        static_screen_pass=ground_clear and certificate['feasible'],
                        certificate=certificate))
    result = dict(status='finite_prescribed_pose_static_screen_complete',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        source_sha256={name:sha(root/name) for name in (
            'tools/static_support.py','tools/screen_crouch_support.py','tools/model_io.py',
            'tools/frame_coordinates.py')},
        geometry_source_sha256=sources,model_metadata_sha256=sha(metadata_path),
        native_motion_trace_sha256=sha(args.native_motion_trace),
        native_sole_corner_values_compared=len(errors),maximum_native_fk_error_m=max(errors),
        payload_metadata_sha256=list(METADATA_HASHES),scipy_version=scipy.__version__,
        poses=len(records),static_screen_passed=sum(r['static_screen_pass'] for r in records),
        records=records,assumptions=dict(gravity_m_s2=9.81,stall_strength_fraction=.85,
            pd_stiffness_Nm_rad=7.2,target_limit_fraction=.95,friction_sensitivity=[.3,.65]),
        limitations=[
            'Prescribed root heights/joints are static mathematical inputs, not executed motion.',
            'No fallen-to-standing path, dynamics, impacts, tracking or walking handoff tested.',
            'Self-collision and real joint travel/payload properties are not certified.',
            'Stall ratings are not continuous-duty or calibrated hardware torque limits.',
            'Mu0.3 is an unmeasured sensitivity scenario, not a claim about PLA/PVC friction.',
            'Inner friction pyramid is conservative; failed samples do not prove impossibility.',
        ],recovery_qualified=False,hardware_qualified=False,accepted=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:result[k] for k in ('status','poses','static_screen_passed',
        'native_sole_corner_values_compared','maximum_native_fk_error_m')}))


if __name__=='__main__':
    main()
