"""URDF virtual-work and rigid planar support screen, not a recovery controller."""

import numpy as np

from tools.model_io import origin, read_robot, vector, zero_frames


def skew(value):
    x, y, z = value
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    cross = skew(axis)
    return np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross@cross)


class UrdfTree:
    def __init__(self, path):
        self.robot = read_robot(path)
        zero_frames(self.robot)  # reject disconnected/multiple-parent trees
        self.links = {link.get('name'):link for link in self.robot.findall('link')}
        self.joints = list(self.robot.findall('joint'))
        self.names = [joint.get('name') for joint in self.joints]
        assert len(set(self.names))==len(self.names)
        assert all(joint.get('type')=='revolute' for joint in self.joints)
        self.axes = [vector(joint.find('axis').get('xyz')) for joint in self.joints]
        assert all(np.isclose(np.linalg.norm(axis),1.,atol=1e-8) for axis in self.axes)
        self.origins = [origin(joint.find('origin')) for joint in self.joints]

    def forward(self, q, root=None):
        q = np.asarray(q,dtype=float)
        assert q.shape==(len(self.joints),) and np.isfinite(q).all()
        root = np.eye(4) if root is None else np.asarray(root,dtype=float)
        assert root.shape==(4,4) and np.isfinite(root).all()
        np.testing.assert_allclose(root[3],[0,0,0,1],atol=1e-12)
        np.testing.assert_allclose(root[:3,:3].T@root[:3,:3],np.eye(3),atol=1e-10)
        frames,ancestors = {'base_link':root.copy()},{'base_link':[]}
        points,axes = np.zeros((len(q),3)),np.zeros((len(q),3))
        pending = list(range(len(q)))
        while pending:
            ready = [i for i in pending
                     if self.joints[i].find('parent').get('link') in frames]
            assert ready
            for i in ready:
                parent = self.joints[i].find('parent').get('link')
                child = self.joints[i].find('child').get('link')
                reference = frames[parent]@self.origins[i]
                points[i] = reference[:3,3]
                axes[i] = reference[:3,:3]@self.axes[i]
                rotation = np.eye(4)
                rotation[:3,:3] = axis_rotation(self.axes[i],q[i])
                frames[child] = reference@rotation
                ancestors[child] = [*ancestors[parent],i]
                pending.remove(i)
        return dict(frames=frames,ancestors=ancestors,joint_points=points,
                    joint_axes=axes,root=root.copy(),q=q.copy())

    def point(self, state, link, local):
        frame = state['frames'][link]
        return frame[:3,3]+frame[:3,:3]@np.asarray(local,dtype=float)

    def jacobian(self, state, link, local):
        point = self.point(state,link,local)
        result = np.zeros((3,6+len(self.joints)))
        result[:,:3] = np.eye(3)
        result[:,3:6] = -skew(point-state['root'][:3,3])
        for i in state['ancestors'][link]:
            result[:,6+i] = np.cross(state['joint_axes'][i],point-state['joint_points'][i])
        return result

    def gravity(self, state, properties=None, g=9.81):
        result = np.zeros(6+len(self.joints))
        potential,total = 0.,0.
        for name,link in self.links.items():
            if properties is None:
                mass = float(link.find('inertial/mass').get('value'))
                com = origin(link.find('inertial/origin'))[:3,3]
            else:
                mass,com = properties[name]['mass_kg'],properties[name]['com_m']
            assert mass>0
            result += self.jacobian(state,name,com).T@np.array([0.,0.,-mass*g])
            potential += mass*g*self.point(state,name,com)[2]
            total += mass
        return result,potential,total


def support_certificate(tree, state, contacts, properties, effort_limit,
                        stiffness, lower, upper, mu):
    """Minimize peak stall fraction subject to6D equilibrium and PD target bounds.

    Each contact has an independent nonnegative normal force and an inscribed
    diamond Coulomb pyramid |fx|+|fy|<=mu*fz. Geometry, support choice and zero
    acceleration are assumptions, not a dynamic fallen-to-standing trajectory.
    """
    from scipy.optimize import linprog

    n,count = len(tree.joints),len(contacts)
    assert count and 0<mu<=2
    limit = np.broadcast_to(np.asarray(effort_limit,dtype=float),(n,))
    kp = np.broadcast_to(np.asarray(stiffness,dtype=float),(n,))
    lower,upper = np.asarray(lower,dtype=float),np.asarray(upper,dtype=float)
    assert lower.shape==upper.shape==(n,) and np.all(lower<upper)
    assert np.all(limit>0) and np.all(kp>0)
    points = np.array([tree.point(state,link,local) for link,local in contacts])
    assert np.max(np.abs(points[:,2]))<1e-5,'Only already-planar assumed contacts'
    matrix = np.concatenate([tree.jacobian(state,link,local).T
                             for link,local in contacts],axis=1)
    gravity,_,mass = tree.gravity(state,properties)
    equality = np.c_[matrix[:6],np.zeros(6)]
    rows,rhs = [],[]
    for i in range(count):
        for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            row = np.zeros(3*count+1)
            row[3*i:3*i+3] = [sx,sy,-mu]
            rows.append(row)
            rhs.append(0.)
    for i in range(n):
        # tau = -gravity_joint - J_contact_joint^T * force
        for sign in (-1.,1.):
            rows.append(np.r_[sign*matrix[6+i],-limit[i]])
            rhs.append(-sign*gravity[6+i])
        rows.append(np.r_[-matrix[6+i],0.])
        rhs.append(kp[i]*(upper[i]-state['q'][i])+gravity[6+i])
        rows.append(np.r_[matrix[6+i],0.])
        rhs.append(kp[i]*(state['q'][i]-lower[i])-gravity[6+i])
    objective = np.zeros(3*count+1)
    objective[-1] = 1.
    bounds = [(None,None),(None,None),(0,None)]*count+[(0,1)]
    a,b = np.asarray(rows),np.asarray(rhs)
    solution = linprog(objective,A_ub=a,b_ub=b,A_eq=equality,b_eq=-gravity[:6],
        bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9,
                                           'dual_feasibility_tolerance':1e-9})
    if not solution.success:
        return dict(feasible=False,solver_status=int(solution.status),message=solution.message,
                    selected_pose_only=True,recovery_qualified=False)
    force = solution.x[:-1]
    tau = -gravity[6:]-matrix[6:]@force
    target = state['q']+tau/kp
    equilibrium_error = float(np.abs(equality@solution.x+gravity[:6]).max())
    constraint_error = float(np.maximum(a@solution.x-b,0).max())
    assert equilibrium_error<1e-7 and constraint_error<1e-7
    return dict(feasible=True,solver_status=0,assumed_mass_kg=mass,
        contact_points_world_m=points.tolist(),contact_forces_N=force.reshape(count,3).tolist(),
        gravity_generalized=gravity.tolist(),joint_torque_Nm=tau.tolist(),
        required_pd_targets_rad=target.tolist(),max_stall_fraction=float(solution.x[-1]),
        equilibrium_residual=equilibrium_error,constraint_residual=constraint_error,
        friction_pyramid='|fx|+|fy|<=mu*fz; inscribed conservative diamond',
        quasi_static_only=True,self_collision_certified=False,
        dynamic_execution_verified=False,recovery_qualified=False,hardware_qualified=False)
