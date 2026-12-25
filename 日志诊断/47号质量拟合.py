"""用 47 号垂向力请求估计等效质量，并检验质量和重心偏移的可辨识性。"""
from importlib import import_module

import numpy as np
import pandas as pd

from 十二月辨识 import DATA, OUT, axis, collect_ulog, nearest


G = 9.80665


def origin_slope(x, y):
    return np.dot(x, y) / np.dot(x, x)


def main():
    model = import_module('47号重心验证')
    geom = import_module('47号姿态反算')
    samples = []
    actions, h = model.action_means(0., .60, sample_records=samples)
    u, data, _, _ = collect_ulog(next((DATA/'px4日志').glob('log_47_*.ulg')))
    controller, pos, imu = (data[k] for k in (
        'hnuter_control_status', 'vehicle_local_position', 'vehicle_acceleration'))

    def sampled(topic, t):
        times = (topic['timestamp'].astype(float) - u.start_timestamp) / 1e6
        idx = nearest(t,times)
        if np.any(np.abs(times[idx]-t)>.10):
            raise ValueError('日志主题与动作时刻的间距超过 0.10 秒')
        return idx

    rows = []
    for sample in samples:
        t = sample['time']
        control_idx = sampled(controller,t)
        pos_idx = sampled(pos,t)
        imu_idx = sampled(imu,t)
        rotation = geom.rotation(sample['measured_q'])
        force_up = -rotation.apply(axis(controller,'force_body',3)[control_idx])[:,2]
        acc_ned = pos['az'][pos_idx]
        imu_up = -rotation.apply(axis(imu,'xyz',3)[imu_idx])[:,2]
        rows.append(dict(动作=sample['action'],样本=len(t),世界系向上推力请求_N=np.mean(force_up),
                         位置估计NED向下加速度_m_s2=np.mean(acc_ned),
                         IMU向上比力_m_s2=np.mean(imu_up),
                         位置加速度等效质量_kg=origin_slope(G-acc_ned,force_up),
                         IMU比力等效质量_kg=origin_slope(imu_up,force_up)))
    fits = pd.DataFrame(rows).merge(actions[['动作','电压_V','实际俯仰_deg']],on='动作',validate='one_to_one')
    force = fits['世界系向上推力请求_N'].to_numpy()
    upward_specific_acc = G - fits['位置估计NED向下加速度_m_s2'].to_numpy()
    mass_equiv = origin_slope(upward_specific_acc,force)
    mass_imu = origin_slope(fits['IMU向上比力_m_s2'].to_numpy(),force)
    prediction = mass_equiv*upward_specific_acc
    print(f'等动作权重整体拟合 {mass_equiv:.6f} kg，IMU比力交叉检查 {mass_imu:.6f} kg')
    print(f'每动作质量范围 {fits["位置加速度等效质量_kg"].min():.6f}–{fits["位置加速度等效质量_kg"].max():.6f} kg')
    print(f'垂向力拟合RMS {np.sqrt(np.mean((force-prediction)**2)):.6f} N')
    print(f'估计向下加速度的动作均值范围 {fits["位置估计NED向下加速度_m_s2"].min():.6f}–{fits["位置估计NED向下加速度_m_s2"].max():.6f}')
    fits.to_csv(OUT/'47号逐动作等效质量.csv',index=False,encoding='utf-8-sig',float_format='%.6f')

    axes = ('Roll','Pitch','Yaw')
    net = actions[[a+'请求_Nm' for a in axes]].to_numpy()-actions[[a+'已有配平_Nm' for a in axes]].to_numpy()
    h_unit = h/u.initial_parameters['HNTR_MASS']
    first_moment = np.linalg.lstsq(h_unit.reshape(-1,3),net.ravel(),rcond=None)[0]
    profile = []
    for mass in (4.8, 5.0, 5.5, 6.0, mass_equiv, 7.0):
        arm = first_moment/mass
        residual = net - (h_unit*mass) @ arm
        rms = np.sqrt(np.mean(residual**2,axis=0))
        profile.append(dict(假定质量_kg=mass,X_mm=arm[0]*1000,Y_mm=arm[1]*1000,Z_mm=arm[2]*1000,
                            Roll残差RMS_Nm=rms[0],Pitch残差RMS_Nm=rms[1],Yaw残差RMS_Nm=rms[2]))
    result = pd.DataFrame(profile)
    np.testing.assert_allclose(np.ptp(result.iloc[:,4:].to_numpy(),axis=0),0.,atol=1e-12)
    result.to_csv(OUT/'47号质量与重心不可辨识对照.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
    print('质量×等效力臂 kg·mm', first_moment*1000)


if __name__=='__main__':
    main()
