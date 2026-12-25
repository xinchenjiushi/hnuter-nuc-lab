"""对齐 12 月 4 日三架辨识日志，比较力矩、水平力和垂向推力模型。"""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from 十二月辨识 import OUT, DATA, NUC, axis, collect_ulog, lines, nearest, sample_ulog

RUNS = {47: '20261204_172935_383427', 48: '20261204_174402_108104', 51: '20261204_180644_459671'}
G = 9.80665


def collect_actions(number, run, max_acc=.60):
    u, data, start, meta = collect_ulog(next((DATA/'px4日志').glob(f'log_{number}_*.ulg')))
    commands = [s for s in lines(NUC/'offboard_sysid_v1'/'runs'/'sysid'/run/'setpoints.jsonl')
                if s['phase'] == 'RECORDING']
    mass = u.initial_parameters['HNTR_MASS']
    controller = data['hnuter_control_status']
    pos = data['vehicle_local_position']
    rot_cmd = axis(controller,'attitude_setpoint_q',4)
    force_body = axis(controller,'force_body',3)
    position_accel = np.column_stack([pos[c] for c in ('ax','ay','az')])
    battery = data['battery_status']
    imu = data['vehicle_acceleration']
    specific = axis(imu,'xyz',3)
    alloc = data['hnuter_allocator_status']
    def take(topic,t,limit):
        times = (topic['timestamp'].astype(float)-u.start_timestamp)/1e6+start
        idx = nearest(t,times)
        return idx, np.abs(t-times[idx]) <= limit

    rows, arms, forces, accels, body_axes = [], [], [], [], []
    for index in range(16):
        tag = f'S{index:02}'
        cmd = [s for s in commands if s['action_id']==tag]
        t = np.array([s['message']['timestamp']/1e6 for s in cmd])
        targets = np.degrees([s['message']['jerk'][:2] for s in cmd])
        z = sample_ulog(t,data,start,u)
        ci,vc = take(controller,t,.05)
        pi,vp = take(pos,t,.10)
        bi,vb = take(battery,t,.25)
        ii,vi = take(imu,t,.10)
        ai,_ = take(alloc,t,.05)
        v = np.column_stack([z[x] for x in ('vx','vy','vz')])
        a = position_accel[pi]
        mask = vc & vp & vb & vi & (z['nav_state']==14) & (z['arming_state']==2) & (z['active']==1)
        mask &= (z['landed']==0) & (z['z']<-.45) & (np.linalg.norm(v,axis=1)<.20)
        mask &= (np.linalg.norm(a,axis=1)<max_acc) & (np.degrees(np.linalg.norm(z['xyz'],axis=1))<10)
        mask &= np.array([s['position_error_m']<.25 for s in cmd])
        mask &= np.isfinite(z['q']).all(axis=1) & np.isfinite(z['torque_command']).all(axis=1)
        valid_commands = np.isfinite(z['jerk']).all(axis=1)
        sync_error = np.max(np.abs(np.degrees(z['jerk'][valid_commands])-targets[valid_commands]))
        assert sync_error < .5, (number,tag,sync_error)
        assert mask.sum()>=20, (number,tag,mask.sum())
        q = z['q'][mask][:,[1,2,3,0]]
        rot = Rotation.from_quat(q)
        measured = rot.as_euler('xyz',degrees=True)
        desired = Rotation.from_quat(rot_cmd[ci[mask]][:,[1,2,3,0]]).as_euler('xyz',degrees=True)
        force = rot.apply(force_body[ci[mask]])
        world_specific = rot.apply(specific[ii[mask]])
        required_specific = a[mask].copy()
        required_specific[:,2] -= G
        accel_mean, force_mean = required_specific.mean(axis=0), force.mean(axis=0)
        imu_mean = world_specific.mean(axis=0)
        # Unit-mass static thrust vector in body FRD coordinates.
        hover_force = rot.inv().apply(np.broadcast_to([0.,0.,-G],q.shape[:1]+(3,)))
        arms.append(np.cross(np.eye(3)[None],hover_force[:,None]).transpose(0,2,1).mean(axis=0))
        tau = z['torque_command'][mask]
        net = (tau-z['torque_trim'][mask]).mean(axis=0)
        gamma = accel_mean[2]/force_mean[2]
        residual = accel_mean[:2] - gamma*force_mean[:2]
        track = (measured-desired+180)%360-180
        rows.append(dict(日志=number,动作=tag,样本=int(mask.sum()),质量设定_kg=mass,时刻_s=np.mean(t[mask])-start,
                         电压_V=np.median(battery['voltage_v'][bi[mask]]),电流_A=np.median(battery['current_a'][bi[mask]]),
                         Roll_deg=measured[:,0].mean(),Pitch_deg=measured[:,1].mean(),Yaw_deg=measured[:,2].mean(),
                         Roll误差_RMS_deg=np.sqrt(np.mean(track[:,0]**2)),Pitch误差_RMS_deg=np.sqrt(np.mean(track[:,1]**2)),
                         NUC飞控指令最大差_deg=sync_error,向上力请求_N=-force_mean[2],北向力请求_N=force_mean[0],
                         东向力请求_N=force_mean[1],北向加速度_m_s2=accel_mean[0],东向加速度_m_s2=accel_mean[1],
                         向上比力_m_s2=-accel_mean[2],推力等效质量_kg=1/gamma,IMU等效质量_kg=force_mean[2]/imu_mean[2],
                         北向残差_m_s2=residual[0],东向残差_m_s2=residual[1],
                         北向IMU残差_m_s2=imu_mean[0]-imu_mean[2]/force_mean[2]*force_mean[0],
                         东向IMU残差_m_s2=imu_mean[1]-imu_mean[2]/force_mean[2]*force_mean[1],
                         Roll额外力矩_Nm=net[0],Pitch额外力矩_Nm=net[1],Yaw额外力矩_Nm=net[2],
                         Pitch未分配最大_Nm=np.max(abs(z['allocator_pitch_residual_nm'][mask])),
                         尾推限幅比例=np.mean(alloc['tail_limited'][ai[mask]]!=0)))
        body_axes.append(rot.as_matrix().mean(axis=0)[:2,:2])
        forces.append(force_mean)
        accels.append(accel_mean)
    return rows, arms, forces, accels, body_axes, meta


def rms(error):
    return np.sqrt(np.mean(np.asarray(error)**2,axis=0))


def fit_matrix(design, y):
    return np.linalg.lstsq(design.reshape(-1,design.shape[-1]),y.ravel(),rcond=None)[0]


def main():
    batches = [collect_actions(k,run) for k,run in RUNS.items()]
    actions = pd.DataFrame([r for b in batches for r in b[0]])
    h = np.concatenate([b[1] for b in batches])
    force = np.concatenate([b[2] for b in batches])
    acc = np.concatenate([b[3] for b in batches])
    body = np.concatenate([b[4] for b in batches])
    tau = actions[[a+'额外力矩_Nm' for a in ('Roll','Pitch','Yaw')]].to_numpy()
    horizontal = actions[['北向残差_m_s2','东向残差_m_s2']].to_numpy()
    voltage = actions['电压_V'].to_numpy()-21.
    assert len(actions)==48
    summary, scores = [], []
    for k in RUNS:
        test = actions['日志'].to_numpy()==k
        train = ~test
        mass = actions.loc[test,'质量设定_kg'].iloc[0]
        arm = fit_matrix(h[test],tau[test])/mass
        neutral = test & actions['动作'].isin(['S00','S05','S10','S15']).to_numpy()
        co = actions.loc[test]
        h_fit = fit_matrix(body[test],horizontal[test])
        summary.append(dict(日志=k,稳定秒=co['样本'].sum()/20.,平均电压_V=co['电压_V'].mean(),
                            回零首末电压_V=list(actions.loc[neutral,'电压_V'].iloc[[0,-1]].round(2)),
                            平均电流_A=co['电流_A'].mean(),质量等效平均_kg=co['推力等效质量_kg'].mean(),
                            回零首末等效质量_kg=list(actions.loc[neutral,'推力等效质量_kg'].iloc[[0,-1]].round(2)),
                            IMU等效平均_kg=co['IMU等效质量_kg'].mean(),X_mm=arm[0]*1000,Y_mm=arm[1]*1000,Z_mm=arm[2]*1000,
                            水平残差机体前向等效_N=h_fit[0]*mass,水平残差机体右向等效_N=h_fit[1]*mass,
                            水平残差北向等效_N=horizontal[test,0].mean()*mass,水平残差东向等效_N=horizontal[test,1].mean()*mass))
        def torque_result(name, predicted):
            e = rms(tau[test]-predicted)
            scores.append(dict(日志=k,观测='额外力矩（N·m）',模型=name,第一轴=e[0],第二轴=e[1],第三轴=e[2]))
        torque_result('零额外补偿',0.)
        torque_result('留一架恒定力矩',tau[train].mean(axis=0))
        torque_result('留一架固定重心',h[test]@fit_matrix(h[train],tau[train]))
        torque_result('留一架固定重心XY',h[test,:,:2]@fit_matrix(h[train,:,:2],tau[train]))
        for name, error in [
            ('仅用垂向效能尺度',horizontal[test]),
            ('再加世界系恒定水平力',horizontal[test]-horizontal[train].mean(axis=0)),
            ('再加机体系恒定水平力',horizontal[test]-body[test]@fit_matrix(body[train],horizontal[train]))]:
            e = rms(error)
            scores.append(dict(日志=k,观测='水平加速度（m/s²）',模型=name,第一轴=e[0],第二轴=e[1],合成=np.linalg.norm(e)))
        for name, x in [('合推力固定效能', force[:,2:3]),
                        ('合推力效能随电压线性变化',force[:,2:3]*np.column_stack([np.ones(len(acc)),voltage]))]:
            c = np.linalg.lstsq(x[train],acc[train,2],rcond=None)[0]
            e = rms(acc[test,2]-x[test]@c)
            scores.append(dict(日志=k,观测='垂向比力（m/s²）',模型=name,第一轴=e))
    for name, table in [('三架次配对',pd.DataFrame([b[-1] for b in batches])),
                        ('三架次逐动作三类误差',actions),('三架次三类误差概览',pd.DataFrame(summary)),
                        ('三架次留整架对照',pd.DataFrame(scores))]:
        table.to_csv(OUT/f'{name}.csv',encoding='utf-8-sig',index=False,float_format='%.6f')


if __name__=='__main__':
    main()
