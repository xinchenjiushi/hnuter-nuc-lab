"""保持 47 号姿态命令不变，估计附加重心前馈后的准静态姿态。"""
from importlib import import_module

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from 十二月辨识 import DATA, OUT, collect_ulog, sample_ulog


def rotation(q_wxyz):
    return Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]])


def attitude_error(actual, target):
    matrix = (target.inv() * actual).as_matrix()
    return .5 * np.column_stack((matrix[:,2,1]-matrix[:,1,2],
                                matrix[:,0,2]-matrix[:,2,0],
                                matrix[:,1,0]-matrix[:,0,1]))


def error_rotation(error):
    norm = np.linalg.norm(error, axis=1)
    if np.any(norm >= 1):
        raise ValueError('姿态误差向量超出小于 90° 的反算分支')
    scale = np.ones_like(norm)
    np.divide(np.arcsin(norm), norm, out=scale, where=norm>1e-9)
    return Rotation.from_rotvec(error*scale[:,None])


def difference(a,b):
    return (a-b+180)%360-180


def main():
    samples = []
    model = import_module('47号重心验证')
    actions, h = model.action_means(0., .60, sample_records=samples)
    torque = actions[[f'{axis}请求_Nm' for axis in ('Roll','Pitch','Yaw')]].to_numpy()
    trim = actions[[f'{axis}已有配平_Nm' for axis in ('Roll','Pitch','Yaw')]].to_numpy()
    arm = np.linalg.lstsq(h.reshape(-1,3), (torque-trim).ravel(), rcond=None)[0]

    src = next((DATA/'px4日志').glob('log_47_*.ulg'))
    u, data, start, _ = collect_ulog(src)
    gains = np.array([u.initial_parameters[f'HNTR_ATT_KR_{axis}'] for axis in 'RPY'])
    elapsed_zero = samples[0]['interval'][0]
    euler = lambda r: r.as_euler('xyz',degrees=True)
    frames, forward_checks = [], []
    for sample in samples:
        actual = rotation(sample['measured_q'])
        command = rotation(sample['target_q'])
        proportional = sample['p_torque']
        error = sample['error']
        np.testing.assert_allclose(proportional, -error*gains, atol=2e-6)
        geometry_error = attitude_error(actual,command)
        ratio = error_rotation(geometry_error)
        np.testing.assert_allclose((actual.inv()*(command*ratio)).magnitude(),0.,atol=1e-9)
        modeled_torque = sample['regressor'] @ arm
        # Anchor to the original measured attitude. At fixed command the
        # proportional torque change must cancel the new feedforward torque.
        predicted = command * error_rotation(geometry_error + modeled_torque/gains)
        delta_p = -(attitude_error(predicted,command)-geometry_error)*gains
        forward_checks.extend(np.abs(delta_p+modeled_torque).ravel())
        e_command, e_actual, e_predicted = map(euler,(command,actual,predicted))
        frame = pd.DataFrame({'动作':sample['action'], '试验相对_s':sample['time']-elapsed_zero, 'ULog_s':sample['time']})
        for i, axis in enumerate(('Roll','Pitch','Yaw')):
            frame[axis+'命令_deg'] = e_command[:,i]
            frame[axis+'实测_deg'] = e_actual[:,i]
            frame[axis+'补偿后预测姿态_deg'] = e_predicted[:,i]
            frame[axis+'重心前馈_Nm'] = modeled_torque[:,i]
        frames.append(frame)
    frame = pd.concat(frames,ignore_index=True)
    assert len(frame)==actions['样本'].sum()
    assert max(forward_checks)<1e-10
    frame.to_csv(OUT/'47号重心补偿后姿态预测.csv',index=False,encoding='utf-8-sig',float_format='%.6f')

    t_grid = np.arange(elapsed_zero,samples[-1]['interval'][1]+.025,.05)
    series = sample_ulog(t_grid+start,data,start,u)
    both = (series['nav_state']==14)&(series['active']==1)
    both &= np.isfinite(series['q']).all(axis=1)&np.isfinite(series['attitude_setpoint_q']).all(axis=1)
    measured, target = np.full((len(t_grid),3),np.nan), np.full((len(t_grid),3),np.nan)
    measured[both] = euler(rotation(series['q'][both]))
    target[both] = euler(rotation(series['attitude_setpoint_q'][both]))
    font = 'C:/Windows/Fonts/msyh.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(3,1,figsize=(13.6,7.7),sharex=True,layout='constrained')
    fig.suptitle('47 号实飞 · 原姿态命令、实测姿态与重心补偿后预测姿态', fontsize=17)
    for i, (ax, axis) in enumerate(zip(axes, ('Roll','Pitch','Yaw'))):
        ax.plot(t_grid-elapsed_zero,target[:,i],label='PX4 原姿态命令',color='#2c5c88',lw=1.35)
        ax.plot(t_grid-elapsed_zero,measured[:,i],label='实测姿态',color='#26323b',lw=1.05,alpha=.9)
        ax.scatter(frame['试验相对_s'],frame[axis+'补偿后预测姿态_deg'],label='加入重心前馈后的预测姿态',
                   color='#d36b2b',s=4.5,zorder=3,alpha=.65,linewidths=0)
        ax.set_ylabel(axis+'（°）')
        for span in samples:
            lo,hi=np.array(span['interval'])-elapsed_zero
            ax.axvspan(lo,hi,color='#eff2f4',zorder=-1)
        ax.grid(axis='y',alpha=.23)
        ax.spines[['top','right']].set_visible(False)
        rms_before=np.sqrt(np.mean(difference(frame[axis+'命令_deg'],frame[axis+'实测_deg'])**2))
        rms_after=np.sqrt(np.mean(difference(frame[axis+'命令_deg'],frame[axis+'补偿后预测姿态_deg'])**2))
        print(f'{axis}: 实测对命令 RMS {rms_before:.3f}°，补偿后预测对命令 RMS {rms_after:.3f}°')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.37),ncols=3,frameon=False,fontsize=10)
    axes[0].secondary_xaxis('top').set_xticks(
        [np.mean(s['interval'])-elapsed_zero for s in samples],
        [s['action'] for s in samples],fontsize=8)
    axes[-1].set_xlabel('相对 S00 记录段起点的时间（s） · 灰色为记录区间，橙点为通过准静态筛选的样本')
    axes[-1].set_xlim(0,t_grid[-1]-elapsed_zero)
    fig.savefig(OUT/'47号重心补偿后姿态预测.png',dpi=175)
    plt.close(fig)
    print('拟合的附加偏移 mm',arm*1000)
    print('补偿后力矩平衡的最大回代差 N·m',max(forward_checks))


if __name__=='__main__':
    main()
