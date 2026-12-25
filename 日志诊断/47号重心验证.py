"""针对 47 号稳定 Offboard 记录段，比较固定力臂、常力矩和时变力矩。"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from 十二月辨识 import OUT, DATA, NUC, lines, collect_ulog, sample_ulog, angles, sensitivity, nearest


def action_means(edge_s, max_acceleration, sample_records=None):
    path = next((DATA / 'px4日志').glob('log_47_*.ulg'))
    u, d, start, _ = collect_ulog(path)
    run = NUC / 'offboard_sysid_v1/runs/sysid/20261204_172935_383427'
    commands = [m for m in lines(run / 'setpoints.jsonl') if m['phase'] == 'RECORDING']
    mass = u.initial_parameters['HNTR_MASS']
    pos = d['vehicle_local_position']
    times = (pos['timestamp'].astype(float) - u.start_timestamp) / 1e6 + start
    records, regressors = [], []
    def read_topic(name, t):
        topic = d[name]
        seconds = (topic['timestamp'].astype(float) - u.start_timestamp) / 1e6 + start
        idx = nearest(t, seconds)
        assert np.max(abs(t - seconds[idx])) < .15, name
        return {key: values[idx] for key, values in topic.items()}

    for i in range(16):
        label = f'S{i:02}'
        action = [m for m in commands if m['action_id'] == label]
        t = np.array([m['message']['timestamp'] / 1e6 for m in action])
        z = sample_ulog(t, d, start, u)
        acc = np.column_stack([np.interp(t, times, pos[x]) for x in ('ax', 'ay', 'az')])
        velocity = np.column_stack([z[x] for x in ('vx', 'vy', 'vz')])
        select = (z['nav_state'] == 14) & (z['arming_state'] == 2) & (z['active'] == 1)
        select &= (z['landed'] == 0) & (z['z'] < -.45)
        select &= (np.linalg.norm(velocity, axis=1) < .20)
        select &= (np.degrees(np.linalg.norm(z['xyz'], axis=1)) < 10)
        select &= (np.linalg.norm(acc, axis=1) < max_acceleration)
        select &= np.array([m['position_error_m'] < .25 for m in action])
        select &= (t >= t[0] + edge_s) & (t <= t[-1] - edge_s)
        select &= np.isfinite(z['torque_command']).all(axis=1)
        assert select.sum() >= 20, (label, select.sum())
        att = angles(z['q'][select])
        h = sensitivity(att, mass).mean(axis=0)
        tau = z['torque_command'][select].mean(axis=0)
        trim = z['torque_trim'][select].mean(axis=0)
        selected_times = t[select]
        controller = read_topic('hnuter_control_status', selected_times)
        if sample_records is not None:
            sample_records.append(dict(
                action=label, time=selected_times-start, interval=(t[0]-start,t[-1]-start),
                measured_q=z['q'][select], target_q=z['attitude_setpoint_q'][select],
                p_torque=np.column_stack([controller[f'torque_p[{j}]'] for j in range(3)]),
                error=np.column_stack([controller[f'attitude_error[{j}]'] for j in range(3)]),
                regressor=sensitivity(att,mass)))
        allocation = read_topic('hnuter_allocator_status', selected_times)
        pwm = read_topic('actuator_outputs', selected_times)
        target = np.degrees(action[0]['message']['jerk'][:2])
        record = dict(动作=label, 飞控时间_s=t[select].mean()-start, 样本=select.sum(),
                      Roll目标_deg=target[0], Pitch目标_deg=target[1], 实际滚转_deg=att[:,0].mean(),
                      实际俯仰_deg=att[:,1].mean(), 等效Fz_N=-h[1,0],
                      Roll请求_Nm=tau[0], Pitch请求_Nm=tau[1], Yaw请求_Nm=tau[2],
                      Roll已有配平_Nm=trim[0], Pitch已有配平_Nm=trim[1], Yaw已有配平_Nm=trim[2],
                      电压_V=np.median(z['voltage_v'][select]),
                      Pitch分配残差绝对最大_Nm=np.max(np.abs(controller['allocator_pitch_residual_nm'])),
                      Pitch达到请求限幅比例=np.mean(abs(controller['torque_command[1]'])>=u.initial_parameters['HNTR_TAU_P']-1e-4),
                      尾推限幅比例=np.mean(allocation['tail_limited'] != 0),
                      尾推模型请求_N=np.mean(allocation['tail_force_requested']),
                      尾推模型指令_N=np.mean(allocation['tail_force_commanded']),
                      尾电机PWM_us=np.mean(pwm['output[4]']))
        for name in ('p','d','i','gravity','bias'):
            record[f'Pitch_{name}_Nm'] = controller[f'torque_{name}[1]'].mean()
        records.append(record)
        regressors.append(h)
    return pd.DataFrame(records), np.array(regressors)


def compare(df, h, torque, label):
    elapsed = df['飞控时间_s'].to_numpy()
    elapsed = (elapsed - elapsed.mean()) / 60
    identity = np.broadcast_to(np.eye(3), h.shape)
    drift = identity * elapsed[:, None, None]
    models = {
        '常力矩': (identity, False),
        '固定力臂': (h, True),
        '固定力臂加常力矩': (np.concatenate((h, identity), axis=2), True),
        '常力矩加线性漂移': (np.concatenate((identity, drift), axis=2), False),
        '固定力臂加线性漂移': (np.concatenate((h, drift), axis=2), True),
        '固定力臂加常力矩及漂移': (np.concatenate((h, identity, drift), axis=2), True),
    }
    block = np.minimum(np.arange(len(df))//5, 2)
    rows = []
    for name, (a, has_arm) in models.items():
        def fit(mask):
            return np.linalg.lstsq(a[mask].reshape(-1, a.shape[-1]), torque[mask].ravel(), rcond=None)[0]
        params = fit(np.ones(len(df), dtype=bool))
        errors = np.empty_like(torque)
        residuals_by_block = []
        for j in range(3):
            test = block == j
            errors[test] = torque[test] - a[test] @ fit(~test)
            residuals_by_block.append(np.sqrt(np.mean(errors[test,1]**2)))
        score = np.sqrt(np.mean(errors**2, axis=0))
        row = dict(口径=label,模型=name,滚转留组RMS_Nm=score[0],俯仰留组RMS_Nm=score[1],偏航留组RMS_Nm=score[2],
                   留出滚转组俯仰RMS_Nm=residuals_by_block[0],留出俯仰组俯仰RMS_Nm=residuals_by_block[1],
                   留出组合组俯仰RMS_Nm=residuals_by_block[2])
        if has_arm:
            row.update(dict(zip(('X_mm','Y_mm','Z_mm'), params[:3]*1000)))
        rows.append(row)
        if label == '主筛选总请求':
            df[name+'俯仰拟合_Nm'] = (a @ params)[:,1]
            df[name+'俯仰留组预测_Nm'] = torque[:,1]-errors[:,1]
    return rows


def compare_interactions(df, h, torque):
    elapsed = df['飞控时间_s'].to_numpy()
    elapsed = (elapsed - elapsed.mean()) / 60
    voltage = df['电压_V'].to_numpy(copy=True)
    voltage -= voltage.mean()
    ident = np.broadcast_to(np.eye(3), h.shape)
    time = ident * elapsed[:, None, None]
    battery = ident * voltage[:, None, None]
    # An X moment arm that varies linearly over time, beyond a fixed arm
    # and an additive drift. Only one interaction is tested.
    hx = h[:, :, :1]
    interaction = (hx - hx.mean(axis=0)) * elapsed[:, None, None]
    models = {
        '常力矩': ident,
        '固定力臂': h,
        '常力矩加时间': np.concatenate((ident, time), axis=2),
        '固定力臂加时间': np.concatenate((h, time), axis=2),
        '固定力臂加时间及交互': np.concatenate((h, time, interaction), axis=2),
        '固定力臂加常力矩及时间': np.concatenate((h, ident, time), axis=2),
        '固定力臂加常力矩及时间和交互': np.concatenate((h, ident, time, interaction), axis=2),
        '常力矩加电压': np.concatenate((ident, battery), axis=2),
        '固定力臂加电压': np.concatenate((h, battery), axis=2),
    }
    block = np.minimum(np.arange(len(df))//5,2)
    targets = df[['Roll目标_deg','Pitch目标_deg']].to_numpy()
    masks = [
        ('留一动作组', [block==j for j in range(3)]),
        ('留一目标组合', [(targets == target).all(axis=1) for target in np.unique(targets,axis=0)]),
        ('前两组拟合后组', [block==2]),
    ]
    rows = []
    for name, design in models.items():
        a = design.reshape(-1, design.shape[-1])
        all_params = np.linalg.lstsq(a,torque.ravel(),rcond=None)[0]
        for method, tests in masks:
            errors = []
            base = []
            for test in tests:
                train = ~test
                a_train = design[train].reshape(-1, design.shape[-1])
                params = np.linalg.lstsq(a_train,torque[train].ravel(),rcond=None)[0]
                errors.extend(torque[test] - design[test] @ params)
                base.extend(torque[test] - torque[train].mean(axis=0))
            e = np.mean(np.array(errors)**2,axis=0)
            mse_base = np.mean(np.array(base)**2,axis=0)
            row = dict(模型=name, 验证=method, 滚转RMS_Nm=np.sqrt(e[0]), 俯仰RMS_Nm=np.sqrt(e[1]), 偏航RMS_Nm=np.sqrt(e[2]),
                       俯仰相对常力矩MSE改善率=1-e[1]/mse_base[1])
            if '交互' in name:
                row['交互等效X_mm每分钟']=1000*all_params[-1]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    all_rows = []
    for name, edge, max_acc in [('主筛选', 0., .60), ('裁两端各1秒', 1., .60), ('更低加速度', 0., .40)]:
        df, h = action_means(edge, max_acc)
        torque = df[[x+'请求_Nm' for x in ('Roll','Pitch','Yaw')]].to_numpy()
        all_rows.extend(compare(df, h, torque, name+'总请求'))
        if name == '主筛选':
            trim = df[[x+'已有配平_Nm' for x in ('Roll','Pitch','Yaw')]].to_numpy()
            all_rows.extend(compare(df, h, torque-trim, '主筛选扣已有配平'))
            interactions = compare_interactions(df,h,torque)
            interactions.to_csv(OUT / '47号误差分量交叉验证.csv', encoding='utf-8-sig', float_format='%.6f', index=False)
            df.to_csv(OUT / '47号逐动作重心预测.csv', encoding='utf-8-sig', float_format='%.6f', index=False)
            fig, ax = plt.subplots(figsize=(9,4), layout='constrained')
            ax.plot(df['动作'],df['Pitch请求_Nm'],'o-',ms=5,color='#243847',label='PX4 request')
            ax.plot(df['动作'],df['固定力臂俯仰留组预测_Nm'],'s--',ms=4,color='#b36227',label='Fixed CG arm')
            ax.plot(df['动作'],df['固定力臂加线性漂移俯仰留组预测_Nm'],'^--',ms=4,color='#257382',label='Fixed CG arm + time drift')
            ax.axvline(4.5,color='#d0d5d9',lw=1)
            ax.axvline(9.5,color='#d0d5d9',lw=1)
            ax.set(ylabel='Pitch torque request (N·m)', xlabel='Offboard action', title='Flight 47 | Predicting held-out action groups')
            ax.grid(axis='y',alpha=.22)
            ax.legend(loc='best',fontsize=9)
            fig.savefig(OUT / '47号俯仰力矩预测.png',dpi=165)
            plt.close(fig)
    pd.DataFrame(all_rows).to_csv(OUT / '47号重心模型敏感性.csv',encoding='utf-8-sig',float_format='%.6f',index=False)


if __name__ == '__main__':
    main()
