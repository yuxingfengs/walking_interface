"""Single free-base PhysX articulation, implementing the SAC Turn environment contract."""
import math
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.utils.math import quat_apply_inverse
from pxr import Usd, UsdPhysics, UsdGeom
from basewalk.core import JOINTS, DEFAULT_POSE, MINIMUM, MAXIMUM, joint_targets, observation
from basewalk.reward_dispatch import motion_reward
from basewalk.reward_velocity import RewardVelocity
from basewalk.support_observation import SupportObservation
from joint_initialization import derive_mimic_limits, validate_initial_pose, apply_mimic_limits, v6_leg_effort_limits


def host(tensor):
    return tensor.detach().cpu().numpy().copy()


def filter_joint_housings(stage, root):
    """Exclude overlapping housings in the imported H25 model, preserving inter-leg contact."""
    bodies = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(root))
              if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    # These pairs generated internal forces even in the nominal pose in mid-air.
    # base_link contains the fixed torso collision mesh after URDF import.
    pairs = [('Head', 'base_link')]
    for side in ('L', 'R'):
        hand = [n for n in bodies if n == side.lower() + '_wrist'
                or n.startswith((side + 'Finger', side + 'Thumb'))]
        pairs.extend(combinations(hand, 2))
        pairs.extend([(side+'Pelvis', side+'Thigh'), (side+'Thigh', 'base_link'),
                      (side+'Bicep', 'base_link'), (side+'Bicep', side+'ForeArm'),
                      (side+'Tibia', side.lower()+'_ankle')])
    for first, second in pairs:
        UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel().AddTarget(bodies[second].GetPath())


class UprightResetError(RuntimeError):
    """The free-standing robot exceeded a configured fall threshold after settling."""


def configure_webots_contacts(stage, roots, settings):
    """Replace imported ankle colliders with the Webots 005 force pads before PhysX starts."""
    from pxr import Gf, PhysxSchema
    profile = settings['webots_005']
    scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    PhysxSchema.PhysxSceneAPI.Apply(scene).CreateBounceThresholdAttr(profile['bounce_threshold_m_s'])
    x, y, z = profile['left_sole_center_m']
    for root in roots:
        hip = stage.GetPrimAtPath(root + '/joints/RHipYawPitch')
        for schema in hip.GetAppliedSchemas():
            if schema.startswith('PhysxMimicJointAPI:'):
                hip.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, schema.split(':')[1])
        # The URDF importer omits the angular drive on mimic followers.
        UsdPhysics.DriveAPI.Apply(hip, 'angular').CreateTypeAttr().Set('force')
        for name, sign in zip(settings['feet'], (1, -1)):
            ankle = stage.GetPrimAtPath(root + '/' + name)
            for prim in Usd.PrimRange(ankle):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
            for prim in Usd.PrimRange(ankle):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            pad = UsdGeom.Cube.Define(stage, str(ankle.GetPath()) + '/ForcePad')
            pad.CreateSizeAttr(1.)
            pad.AddTranslateOp().Set(Gf.Vec3d(x, sign*y, z))
            pad.AddScaleOp().Set(Gf.Vec3f(*profile['sole_size_m']))
            pad.CreatePurposeAttr('guide')
            UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
            sim_utils.bind_physics_material(str(pad.GetPath()), '/World/Ground/physicsMaterial')


class IsaacTurn:
    # One ordinary control tick here lets PhysX remove the old ground contacts.
    reset_clearance_m = 0.10
    # The standing-pose FSR boxes extend 2.423 mm below the nominal ground.
    reset_release_offset_m = 0.003

    score_motion = staticmethod(motion_reward)

    def __init__(self, sim, settings, cfg, asset, cache, *, on_ground_ready=None):
        self.sim, self.settings, self.cfg = sim, settings, cfg
        self.env = cfg['environment']
        self.dt = settings['decimation'] * settings['physics_dt']
        self.phase = 0.
        self.persistent_fixed_cycle_stages = None
        self.render = not settings['headless']
        self.webots_scene = settings.get('webots_005')
        material = sim_utils.RigidBodyMaterialCfg(static_friction=settings['friction'],
                                                  restitution=settings.get('webots_005', {}).get('restitution', 0.),
                                                  dynamic_friction=settings['friction'])
        if 'standing_ground' in settings:
            plane = sim_utils.UsdFileCfg(usd_path=settings['standing_ground'])
            plane.func('/World/Ground', plane)
            material.func('/World/Ground/physicsMaterial', material)
            sim_utils.bind_physics_material('/World/Ground/Floor', '/World/Ground/physicsMaterial')
        else:
            plane = sim_utils.GroundPlaneCfg(physics_material=material)
            plane.func('/World/Ground', plane)
        light = sim_utils.DomeLightCfg(intensity=1600.)
        light.func('/World/Light', light)
        if on_ground_ready is not None:
            on_ground_ready(sim)
        spawn = dict(activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=settings.get('self_collisions', True),
            solver_position_iteration_count=settings.get('solver_position_iterations', 8),
            solver_velocity_iteration_count=settings.get('solver_velocity_iterations', 2)))
        if asset.suffix.lower()=='.urdf':
            drive = UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0., damping=0.))
            # In the installed Lab 2.2.1 converter this misleadingly named field
            # is forwarded directly to Sim 5.0 ImportConfig.set_parse_mimic().
            # True therefore enables physical URDF mimic import in this SDK.
            spawn = sim_utils.UrdfFileCfg(asset_path=str(asset), usd_dir=str(cache), fix_base=False,
                merge_fixed_joints=True, convert_mimic_joints_to_normal_joints=True, joint_drive=drive, **spawn)
        else:
            spawn = sim_utils.UsdFileCfg(usd_path=str(asset), **spawn)
        if 'standing_joint_positions' in settings:
            pose = settings['standing_joint_positions']
        else:
            pose = dict(zip(JOINTS, map(float, DEFAULT_POSE)))
            pose.update(settings['upper_joint_positions'])
        joint_source = asset if asset.suffix.lower()=='.urdf' else settings['urdf_source']
        validate_initial_pose(joint_source, pose)
        finger_limits = derive_mimic_limits(joint_source)
        legs = '|'.join(JOINTS)
        webots = settings.get('webots_v5_servo')
        servo = webots or settings.get('v6_position_servo')
        self.webots_gain = None
        self.command_substeps = 0
        driven = [j for j in JOINTS if self.webots_scene or j != 'RHipYawPitch']
        effort_limits = v6_leg_effort_limits(settings['v6_leg_continuous_torque'], driven)
        leg_drive = dict(stiffness=settings['leg_stiffness'], damping=settings['leg_damping'],
                         effort_limit_sim=effort_limits)
        if servo:
            ticks = servo['command_period_s'] / settings['physics_dt']
            if not math.isfinite(ticks) or ticks < 1 or not math.isclose(ticks, round(ticks)):
                raise ValueError('The servo period must contain a whole number of physics steps')
            self.command_substeps = round(ticks)
            if webots:
                self.webots_gain = webots['position_gain_per_s']
                kp, kd = 0., webots['physx_velocity_damping_Nm_s_per_rad']
                effort_limits = {j: webots['torque_limits_Nm'][j[1:]] for j in driven}
                if not all(math.isfinite(x) and x > 0 for x in (self.webots_gain, kd, *effort_limits.values())):
                    raise ValueError('Invalid Webots velocity servo gains or torque limits')
            else:
                fraction = servo['stiffness_fraction']
                kp, kd = servo['position_kp_Nm_per_rad'], servo['velocity_kd_Nm_s_per_rad']
                if not (0 <= fraction <= 1 and math.isfinite(kp) and kp > 0 and math.isfinite(kd) and kd >= 0):
                    raise ValueError('Invalid stiffness fraction or position servo gains')
                effort_limits = {j: limit * fraction for j, limit in effort_limits.items()}
            speed = {j: servo['velocity_limits_rad_s'][j[1:]] * self.env['motor_velocity_scale'] for j in JOINTS}
            if not all(math.isfinite(v) and v > 0 for v in speed.values()):
                raise ValueError('Invalid servo velocity limit')
            leg_drive.update(stiffness=kp, damping=kd, effort_limit_sim=effort_limits,
                             velocity_limit_sim={j: speed[j] for j in driven})
        self.count = settings['num_envs']
        robot_path = '/World/NAO'
        roots = [robot_path]
        if self.count > 1:
            from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
            self.scene = InteractiveScene(InteractiveSceneCfg(num_envs=self.count, env_spacing=4.,
                                                               replicate_physics=False))
            roots = [path + '/NAO' for path in self.scene.env_prim_paths]
            robot_path = self.scene.env_regex_ns + '/NAO'
        if self.render:
            scale_asset = (Path(__file__).parent / 'assets' / 'walk_ground_scale.usda').resolve()
            origins = self.scene.env_origins.tolist() if self.count > 1 else [(0., 0., 0.)]
            for index, origin in enumerate(origins):
                scale = UsdGeom.Xform.Define(sim.stage, f'/World/GroundScales/Lane_{index}')
                scale.GetPrim().GetReferences().AddReference(scale_asset.as_posix())
                scale.AddTranslateOp().Set(tuple(origin))
        robot_cfg = ArticulationCfg(prim_path=robot_path, spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,settings['spawn_height']),joint_pos=pose),
            actuators={'legs':ImplicitActuatorCfg(joint_names_expr=driven, **leg_drive),
                'upper':ImplicitActuatorCfg(joint_names_expr=['(?!(?:'+legs+')$).*'],
                stiffness=settings['other_stiffness'],damping=settings['other_damping'])})
        if not self.webots_scene:
            robot_cfg.actuators['follower'] = ImplicitActuatorCfg(
                joint_names_expr=['RHipYawPitch'], stiffness=0., damping=0.)
        self.robot = Articulation(robot_cfg)
        if self.webots_scene:
            configure_webots_contacts(sim.stage, roots, settings)
        if settings.get('self_collisions', True):
            for path in roots:
                filter_joint_housings(sim.stage, path)
        finger_record = [entry for path in roots for entry in apply_mimic_limits(sim.stage, path, finger_limits)]
        if self.count > 1:
            self.scene.filter_collisions(['/World/Ground'])
        initialization_record = dict(initial_positions_rad=pose, source=str(joint_source),
                                     driven_leg_effort_limits_Nm=effort_limits,
                                     finger_overrides=finger_record, physics_initialized=False)
        initialization_file = cache.parent/'joint_initialization.json'
        initialization_file.write_text(json.dumps(initialization_record,indent=2),encoding='utf-8')
        prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath(roots[0])))
        hips = [p for p in prims if p.GetName() == 'RHipYawPitch' and p.IsA(UsdPhysics.RevoluteJoint)]
        hip_record = dict(expected='paired_position_targets' if self.webots_scene else 'physical_mimic_1_to_1',
                          joints=[dict(path=str(p.GetPath()), schemas=p.GetAppliedSchemas(),
                                       authored_schemas=str(p.GetMetadata('apiSchemas'))) for p in hips])
        (cache.parent/'hip_import.json').write_text(json.dumps(hip_record,indent=2),encoding='utf-8')
        if len(hips) != 1 or any('MimicJointAPI' in api for api in hips[0].GetAppliedSchemas()) == bool(self.webots_scene):
            raise ValueError('The right hip coupling does not match the configured profile. '
                             'See hip_import.json for imported joint/schema details.')
        self.feet = []
        ground_shapes = [str(p.GetPath()) for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Ground'),
                                                                 Usd.TraverseInstanceProxies())
                         if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not ground_shapes:
            raise ValueError('No ground collider for the foot support sensors')
        for name in settings['feet']:
            matches = [p for p in prims if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(matches)!=1:
                raise ValueError('Expected one rigid foot named '+name)
            self.feet.append(ContactSensor(ContactSensorCfg(
                prim_path=str(matches[0].GetPath()).replace(roots[0], robot_path, 1),
                filter_prim_paths_expr=ground_shapes)))
        self.imu = None
        estimator = self.env.get('planar_velocity_estimator')
        if estimator:
            from isaaclab.sensors import Imu, ImuCfg
            from contact_imu import SENSOR_POSITION
            self.imu_period = estimator['sample_period_s']
            ratio = self.imu_period / settings['physics_dt']
            self.imu_stride = round(ratio)
            if self.imu_stride < 1 or not math.isclose(ratio, self.imu_stride) or settings['decimation'] % self.imu_stride:
                raise ValueError('IMU samples must align with physics and Actor steps')
            self.imu_window = self.imu_stride if estimator.get('average_physics_samples', False) else 1
            self.imu_read_stride = self.imu_stride // self.imu_window
            self.imu_read_dt = self.imu_read_stride * settings['physics_dt']
            self.imu = Imu(ImuCfg(prim_path=robot_path + '/base_link',
                                  offset=ImuCfg.OffsetCfg(pos=tuple(map(float, SENSOR_POSITION)))))
        sim.reset()
        if not self.robot.is_initialized:
            raise RuntimeError('NAO PhysX articulation initialization failed; see the Kit log')
        initialization_record['physics_initialized'] = True
        initialization_file.write_text(json.dumps(initialization_record,indent=2),encoding='utf-8')
        if self.robot.num_instances != self.count:
            raise ValueError('PhysX articulation count differs from configured environment count')
        if self.robot.is_fixed_base:
            raise ValueError('NAO requires a floating base')
        if self.webots_scene and 'PhysicsDriveAPI:angular' not in hips[0].GetAppliedSchemas():
            raise ValueError('Webots 005 requires a separate right HipYawPitch angular drive')
        self.ids, names = self.robot.find_joints(list(JOINTS), preserve_order=True)
        if tuple(names)!=JOINTS:
            raise ValueError('NAO leg joint contract mismatch: '+str(names))
        limits=host(self.robot.data.joint_pos_limits[0,self.ids])
        margin=self.env['joint_margin']
        self.lower=np.maximum(limits[:,0],MINIMUM)+margin
        self.upper=np.minimum(limits[:,1],MAXIMUM)-margin
        if np.any(self.lower >= self.upper):
            raise ValueError('NAO leg joint limits do not intersect the SAC Action contract')
        if servo:
            speeds = self.robot.data.joint_vel_limits.new_tensor([[speed[j] for j in JOINTS]])
            self.servo_ids = [self.ids[i] for i, j in enumerate(JOINTS) if j in driven]
            if webots:
                self.servo_speeds = speeds[:, [i for i, j in enumerate(JOINTS) if j in driven]]
                self.held_velocities = torch.zeros_like(self.robot.data.joint_pos[:, self.servo_ids])
        else:
            speeds=self.robot.data.joint_vel_limits[:,self.ids]*self.env['motor_velocity_scale']
        self.robot.write_joint_velocity_limit_to_sim(speeds.expand(self.count, -1).contiguous(),joint_ids=self.ids)
        self.targets=self.robot.data.default_joint_pos.clone()
        if self.command_substeps:
            self.held_positions = self.targets.clone()
            self.command_phase = torch.zeros((self.count, 1), dtype=torch.long, device=self.targets.device)
        self.yaw_filter=RewardVelocity('command_ema',
            -math.expm1(-self.dt/cfg['reward']['biped_tracking']['turn_yaw_lowpass_tau_s']),
            continuous_turn='yaw_ramp' in cfg['training'] or 'omni_curriculum' in cfg['training'])
        if self.render:
            x, y, _ = origins[0]
            if 'standing_joint_positions' in settings:
                sim.set_camera_view(eye=(x+.88, y+.73, .54), target=(x, y, .27))
            else:
                sim.set_camera_view(eye=(x+1.2, y+1.2, .85), target=(x, y, .23))

    def _advance_physics(self, trace=None):
        samples = []
        if not self.command_substeps:
            self.robot.set_joint_position_target(self.targets)
        accumulated = self.targets.new_zeros((self.count, len(self.feet), 3))
        if trace is not None:
            trace(0, None)
        for substep in range(1, self.settings['decimation'] + 1):
            if self.command_substeps:
                # Sample the leg command on each robot's own servo clock.
                self.held_positions = torch.where(self.command_phase == 0, self.targets, self.held_positions)
                self.robot.set_joint_position_target(self.held_positions)
                if self.webots_gain is not None:
                    error = self.held_positions[:, self.servo_ids] - self.robot.data.joint_pos[:, self.servo_ids]
                    velocity = torch.clamp(self.webots_gain * error, -self.servo_speeds, self.servo_speeds)
                    self.held_velocities = torch.where(self.command_phase == 0, velocity, self.held_velocities)
                    self.robot.set_joint_velocity_target(self.held_velocities, joint_ids=self.servo_ids)
                self.command_phase.add_(1).remainder_(self.command_substeps)
            self.robot.write_data_to_sim()
            self.sim.step(render=self.render)
            self.robot.update(self.settings['physics_dt'])
            if self.imu is not None and substep % self.imu_read_stride == 0:
                # Isaac Lab differences linear velocity using the elapsed time between reads.
                self.imu.update(self.imu_read_dt)
                sample = self.imu.data
                samples.append(torch.cat((sample.lin_acc_b, sample.ang_vel_b), dim=1))
            for index, foot in enumerate(self.feet):
                foot.update(self.settings['physics_dt'])
                force = foot.data.force_matrix_w[:, 0].sum(dim=1)
                if self.webots_scene:
                    accumulated[:, index] = force
                else:
                    accumulated[:, index] += force
            if trace is not None:
                trace(substep, self.held_positions[:, self.servo_ids] if self.command_substeps else None)
        if samples:
            self.imu_samples = host(torch.stack(samples))
            if self.imu_window > 1:
                from contact_imu import average_imu_samples
                self.imu_samples = average_imu_samples(self.imu_samples, self.imu_window)
        return accumulated if self.webots_scene else accumulated / self.settings['decimation']

    def _advance(self):
        return host(self._advance_physics()[0])

    def write_reset_pose(self, ids, height_offset_m):
        """Place only the selected robots and overwrite their previous drive commands."""
        robot = self.robot
        root = robot.data.default_root_state[ids].clone()
        if self.count > 1:
            root[:, :3] += self.scene.env_origins[ids]
        root[:, 2] += height_offset_m
        q = robot.data.default_joint_pos[ids]
        zero = torch.zeros_like(q)
        robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        robot.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]), env_ids=ids)
        robot.write_joint_state_to_sim(q, zero, env_ids=ids)
        robot.reset(ids)
        self.targets[ids] = q
        if self.command_substeps:
            self.held_positions[ids] = q
            self.command_phase[ids] = 0
            if self.webots_gain is not None:
                self.held_velocities[ids] = 0
        robot.set_joint_position_target(q, env_ids=ids)
        robot.set_joint_velocity_target(zero, env_ids=ids)
        robot.set_joint_effort_target(zero, env_ids=ids)
        for sensor in self.feet:
            sensor.reset(ids)
        if self.imu is not None:
            self.imu.reset(ids)

    def _read(self):
        data=self.robot.data
        self.pos=host(data.root_link_pos_w[0])
        quat=data.root_link_quat_w[:1]
        w,x,y,z=host(quat[0])
        self.yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self.gravity=host(data.projected_gravity_b[0])
        self.gyro=host(data.root_ang_vel_b[0])
        self.gyro_value = self.gyro[:2]
        self.actor_gyro_z=float(self.gyro[2])
        self.q=host(data.joint_pos[0,self.ids])
        if not np.isfinite(np.r_[self.pos, self.gravity, self.gyro, self.q]).all():
            raise FloatingPointError('Nonfinite PhysX feedback')
        return quat

    def _obs(self):
        base=observation(self.gravity,self.gyro[:2],self.command,self.phase,self.q,self.qvel,
            self.last,self.env,yaw_rate=self.velocity[2],
            body_velocity=self.policy_velocity if self.imu is not None else self.velocity[:2],
            support_load_difference=self.support.value)
        scale=self.env['yaw_rate_scale']
        actor_gyro_z = self.actor_gyro_z
        if self.webots_scene and self.imu is not None:
            imu = self.velocity_estimator.imu
            base[:3] = imu.projected_gravity
            base[3:5] = imu.last_rate[:2]
            actor_gyro_z = float(imu.last_rate[2])
            base[46] = actor_gyro_z * scale  # InertialWalk mirrors the calibrated rate in slots 46 and 50.
        key = self.yaw_filter.command_key(self.command, 0)
        valid=self.yaw_filter.key == key and np.linalg.norm(self.command[:2]) <= 1e-8
        ema=self.yaw_filter.value[2] if valid else 0.
        return np.r_[base,actor_gyro_z*scale,ema*scale,float(valid),0.,0.].astype(np.float32)

    def _fell(self):
        return bool(self.pos[2]-self.env['floor_z']<self.env['fall_height'] or
                    -self.gravity[2]<math.cos(self.env['fall_tilt_rad']))

    def reset(self,command, *, observe_settle=None):
        retry_log = getattr(self, 'reset_retry_log', None)
        attempts = 3 if retry_log and observe_settle is None else 1
        for attempt in range(1, attempts + 1):
            try:
                return self._reset_once(command, observe_settle=observe_settle)
            except UprightResetError as exc:
                if retry_log:
                    import json
                    with retry_log.open('a', encoding='utf-8') as stream:
                        stages = self.persistent_fixed_cycle_stages.state()
                        stream.write(json.dumps(dict(attempt=attempt, stages=stages, error=str(exc))) + '\n')
                if attempt == attempts:
                    raise

    def _reset_once(self, command, *, observe_settle=None):
        self.command=np.asarray(command,np.float32)
        self.phase=float(self.env.get('initial_gait_phase',0.))
        self.elapsed=0.
        self.last=np.zeros(12,np.float32)
        self.velocity=np.zeros(3,np.float32)
        self.qvel=np.zeros(12,np.float32)
        self.yaw_filter.reset()
        ids = torch.arange(self.count, device=self.sim.device)
        planar = self.settings.get('experiment_variant') in ('walk_lateral', 'walk_lateral_random_vx')
        if planar and observe_settle is None:
            self.write_reset_pose(ids, self.reset_clearance_m)
            self._advance()
            self.write_reset_pose(ids, self.reset_release_offset_m)
        else:
            self.write_reset_pose(ids, 0.)
        history=[]
        if self.imu is not None:
            from contact_imu import PlanarVelocity
            self.velocity_estimator = PlanarVelocity(self.env['planar_velocity_estimator'])
        if observe_settle is not None:
            self._read()
            observe_settle(0, None)
        for step in range(1, self.env['settle_steps'] + 1):
            forces = self._advance()
            history.append(forces)
            if self.imu is not None:
                self.velocity_estimator.window.extend(self.imu_samples[:, 0])
            if observe_settle is not None:
                self._read()
                observe_settle(step, forces)
        self._read()
        if self._fell():
            tilt = math.degrees(math.acos(np.clip(-self.gravity[2], -1., 1.)))
            raise UprightResetError(f'NAO failed unsupported upright reset '
                                   f'(root z={self.pos[2]:.5f} m, tilt={tilt:.2f} deg)')
        self.support=SupportObservation(self.cfg['support_observation'],history)
        if self.imu is not None:
            try:
                self.policy_velocity = self.velocity_estimator.calibrate(self.q, self.support.loads)
            except ValueError as exc:
                raise UprightResetError(str(exc)) from exc
        self.qvel = host(self.robot.data.joint_vel[0, self.ids])
        if not np.isfinite(self.qvel).all():
            raise FloatingPointError('Nonfinite joint velocity after settling')
        if self.webots_scene:
            self.qvel.fill(0.)
        return self._obs()

    def step(self,action):
        qtarget,executed=joint_targets(action,self.env['action_scale'],self.lower,self.upper)
        self.targets[:,self.ids]=torch.as_tensor(qtarget,device=self.sim.device)
        old_pos,old_yaw,old_q=self.pos.copy(),self.yaw,self.q.copy()
        forces = self._advance()
        self.support.advance(forces)
        quat=self._read()
        if self.imu is not None:
            loads = np.maximum(0., forces[:, 2] * self.support.sign)
            self.policy_velocity = self.velocity_estimator.advance(self.imu_samples[:, 0], self.q, loads)
        world_vel=torch.as_tensor((self.pos-old_pos)/self.dt,device=quat.device,dtype=quat.dtype)[None]
        linear=host(quat_apply_inverse(quat,world_vel)[0])
        wz=math.atan2(math.sin(self.yaw-old_yaw),math.cos(self.yaw-old_yaw))/self.dt
        return self.finish_step(executed, old_pos, old_q, linear, wz)

    def finish_step(self, executed, old_pos, old_q, linear, wz):
        self.velocity=np.asarray([*linear[:2],wz],np.float32)
        self.qvel=(self.q-old_q)/self.dt
        gyro_velocity=np.array([*linear[:2],self.actor_gyro_z],np.float32)
        command = self.command
        mode = 2 if np.linalg.norm(command[:2]) > 1e-8 else 0
        reward_velocity = gyro_velocity.copy()
        if mode == 0:
            filtered = self.yaw_filter.advance(gyro_velocity, command, mode)
            if not self.cfg['reward']['biped_tracking'].get('turn_yaw_use_raw_gyro'):
                reward_velocity[2] = filtered[2]
        else:
            self.yaw_filter.reset()
        reward,terms=self.score_motion(command,reward_velocity,self.gyro[:2],self.gravity,mode,self.cfg)
        fell=self._fell()
        terms['fall']=-self.cfg['reward']['fall_penalty'] if fell else 0.
        before=self.phase
        self.phase=(before+self.dt*self.env['gait_frequency_hz'])%1.
        if self.persistent_fixed_cycle_stages is not None:
            self.persistent_fixed_cycle_stages.advance_phase(before,self.phase,fell=fell)
            self.command = self.persistent_fixed_cycle_stages.command(0, 0)
        self.elapsed+=self.dt
        self.last=executed
        truncated=not self.env.get('disable_time_limit',False) and self.elapsed+1e-8>=self.env['episode_seconds']
        info=dict(executed_action=executed,command=command, motion_phase='walk' if mode == 2 else 'turn', actual_velocity=self.velocity,
                  position=self.pos,yaw=self.yaw,reward_terms=terms,reward_velocity=reward_velocity,
                  support_loads=self.support.loads.copy(),
                  cycle_actual=[*(self.pos-old_pos)[:2], wz*self.dt], cycle_dt=self.dt)
        return self._obs(), reward+terms['fall'], fell, truncated, info
