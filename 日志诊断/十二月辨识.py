"""分析 12 月 4 日的姿态辨识日志。依赖 pyulog、numpy、pandas、matplotlib。"""
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyulog import ULog

OUT = Path(__file__).resolve().parent / '20261204'
DATA = OUT.parent.parent / '实飞数据'
NUC = DATA / 'nuc日志' / 'NUC_Flight_Logs_2026-12-04'
CST = timezone(timedelta(hours=8))


def lines(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith('\n'):
                    raise


def local(t):
    return datetime.fromtimestamp(t, CST).strftime('%H:%M:%S.%f')[:-3]


def angles(q):
    w,x,y,z=np.asarray(q).T
    return np.degrees(np.column_stack((
        np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
        np.arcsin(np.clip(2*(w*y-z*x),-1,1)))))


def nearest(t, s):
    hi=np.clip(np.searchsorted(s,t),0,len(s)-1)
    lo=np.maximum(hi-1,0)
    return np.where(abs(t-s[lo])<abs(t-s[hi]),lo,hi)


def collect_ulog(path):
    u=ULog(str(path))
    d={x.name:x.data for x in u.data_list if x.multi_id==0}
    sync=d['timesync_status']
    clock=sync['source_protocol']==2
    offset=np.median(sync['estimated_offset'][clock])
    start=(u.start_timestamp-offset)/1e6
    pos=d['vehicle_local_position']
    nav=d['vehicle_status']
    transitions=np.flatnonzero(np.diff(nav['nav_state'])!=0)+1
    off=(nav['nav_state_timestamp'][transitions[nav['nav_state'][transitions]==14]].astype(float)-offset)/1e6
    internal=next(x.message.split()[-1] for x in u.logged_messages if 'Opened full log file:' in x.message)
    meta=dict(文件=path.name,起始北京时间=local(start),Offboard切入=' / '.join(map(local,off)),
              原飞控路径=internal,时长_s=(u.last_timestamp-u.start_timestamp)/1e6,
              质量设定_kg=u.initial_parameters['HNTR_MASS'],
              SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),dropout=len(u.dropouts),
              ULog本地最高_m=-np.nanmin(pos['z']))
    return u,d,start,meta


def read_nuc(run):
    topics={
        'vehicle_attitude': ('q',), 'vehicle_angular_velocity': ('xyz',),
        'vehicle_local_position_v1': ('z','vx','vy','vz','ax','ay','az'),
        'vehicle_control_mode': ('flag_control_offboard_enabled','flag_armed')}
    data={k:[] for k in topics}
    for row in lines(run/'px4_state_rx.jsonl'):
        topic=row['topic'].rsplit('/',1)[-1]
        if topic in data:
            m=row['message']
            v=[]
            for f in topics[topic]:
                x=m[f]
                v.extend(x if isinstance(x,list) else [x])
            data[topic].append([m['timestamp']/1e6,*v])
    return {k:np.asarray(v)[np.argsort(np.asarray(v)[:,0])] for k,v in data.items()}


def sample_nuc(t,data):
    out={}
    for k,s in data.items():
        i=nearest(t,s[:,0])
        val=s[i,1:].copy()
        val[abs(t-s[i,0])>(.65 if k=='vehicle_control_mode' else .10)]=np.nan
        out[k]=val
    return out


def axis(d,key,n):
    return np.column_stack([d[f'{key}[{i}]'] for i in range(n)])


def sample_ulog(t,d,start,u):
    res={}
    for k,fields in {
        'trajectory_setpoint': [('jerk',2)],
        'hnuter_control_status':[('attitude_setpoint_q',4),('torque_command',3),('torque_trim',3),
                                ('allocator_pitch_residual_nm',0),('pitch_target_blocked',0),('active',0),
                                ('takeoff_output_scale',0),('landing_output_scale',0)],
        'vehicle_attitude':[('q',4)], 'battery_status':[('voltage_v',0),('warning',0)],
        'vehicle_status':[('nav_state',0),('arming_state',0)],
        'vehicle_angular_velocity':[('xyz',3)],
        'vehicle_land_detected':[('landed',0),('ground_contact',0)],
        'vehicle_local_position':[(x,0) for x in ('z','vx','vy','vz','xy_valid','z_valid','v_xy_valid','v_z_valid')],
    }.items():
        a=d[k]
        s=(a['timestamp'].astype(float)-u.start_timestamp)/1e6+start
        i=nearest(t,s)
        max_gap=2 if k in ('battery_status','vehicle_status','vehicle_land_detected') else .15
        for f,n in fields:
            values=(axis(a,f,n) if n else a[f])[i].astype(float)
            values[abs(t-s[i])>max_gap]=np.nan
            res[f]=values
    return res


def sensitivity(att,mass):
    r,p=np.radians(att.T)
    f=mass*9.80665*np.column_stack([np.sin(p),-np.sin(r)*np.cos(p),-np.cos(r)*np.cos(p)])
    return np.cross(np.eye(3)[None],f[:,None]).transpose(0,2,1)


def fit_actions(h,y,elapsed,action_ids):
    uniform=np.broadcast_to(np.eye(3),h.shape)
    centered=(elapsed-np.mean(elapsed))/60
    drift=uniform*centered[:,None,None]
    blocks=np.minimum(np.array([int(s[1:]) for s in action_ids])//5,2)
    res=[]
    for name,a in [('常力矩',uniform),('固定力臂',h),('力臂加常力矩',np.concatenate([h,uniform],axis=2)),
                   ('常力矩加线性漂移',np.concatenate([uniform,drift],axis=2)),
                   ('固定力臂加线性漂移',np.concatenate([h,drift],axis=2))]:
        regression=a.reshape(-1,a.shape[-1])
        b=np.linalg.lstsq(regression,y.ravel(),rcond=None)[0]
        pred=[]
        for i in range(len(y)):
            use=np.arange(len(y))!=i
            c=np.linalg.lstsq(a[use].reshape(-1,a.shape[-1]),y[use].ravel(),rcond=None)[0]
            pred.append(a[i]@c)
        rms=np.sqrt(np.mean((y-pred)**2,axis=0))
        block_prediction=np.empty_like(y)
        for block in np.unique(blocks):
            use=blocks!=block
            c=np.linalg.lstsq(a[use].reshape(-1,a.shape[-1]),y[use].ravel(),rcond=None)[0]
            block_prediction[~use]=a[~use]@c
        block_rms=np.sqrt(np.mean((y-block_prediction)**2,axis=0))
        joint=np.sqrt(np.mean((y-a@b)**2,axis=0))
        sv=np.linalg.svd(regression/np.linalg.norm(regression,axis=0),compute_uv=False)
        res.append(dict(模型=name,参数列表=json.dumps(np.round(b,6).tolist()),归一化条件数=sv[0]/sv[-1],
                        样本内滚转_Nm=joint[0],样本内俯仰_Nm=joint[1],样本内偏航_Nm=joint[2],
                        留一滚转_Nm=rms[0],留一俯仰_Nm=rms[1],留一偏航_Nm=rms[2],
                        留一动作组滚转_Nm=block_rms[0],留一动作组俯仰_Nm=block_rms[1],留一动作组偏航_Nm=block_rms[2]))
    return res


def main():
    OUT.mkdir(exist_ok=True)
    flights={p.name.split('_')[1]:collect_ulog(p) for p in sorted((DATA/'px4日志').glob('*.ulg'))}
    bundled=collect_ulog(next((NUC/'px4').glob('*.ulg')))
    roles={'42':'前期 Position，地面附近','43':'17:08运行，未开始动作','44':'17:18运行，低高度部分动作','45':'舵机延迟实验',
           '46':'快速平移实验，包内ULog同一份','47':'17:29运行，完整辨识'}
    inventory=[dict(v[3],用途=roles[k]) for k,v in flights.items()]
    inventory.append(dict(bundled[3],用途='快速平移实验的包内文件'))
    u,d,start,_=flights['47']
    actions=[];runs=[];series=[];h_all=[];y_all=[];action_times=[];action_ids=[]
    for run in sorted((NUC/'offboard_sysid_v1'/'runs'/'sysid').iterdir()):
        cmds=list(lines(run/'setpoints.jsonl'))
        events=list(lines(run/'events.jsonl'))
        recording=[s for s in cmds if s['phase']=='RECORDING']
        counts=Counter(s['action_id'] for s in recording)
        key=run.name.split('_')[1]
        runs.append(dict(运行=run.name,配对ULog={'170817':'43','171818':'44','172935':'47'}.get(key,''),
                         首次发布=local(cmds[0]['send_unix_ns']/1e9),末次发布=local(cmds[-1]['send_unix_ns']/1e9),
                         动作数=len(counts),达到9_9秒动作=sum(n>=199 for n in counts.values()),
                         事件完成=any(e['event']=='sysid_done' for e in events)))
        if not recording:
            continue
        received=read_nuc(run)
        for action in sorted(counts):
            group=[s for s in recording if s['action_id']==action]
            t=np.array([s['message']['timestamp']/1e6 for s in group])
            target=np.degrees(np.array([s['message']['jerk'][:2] for s in group]))
            rx=sample_nuc(t,received)
            measured=angles(rx['vehicle_attitude'])
            p=rx['vehicle_local_position_v1']
            rate=np.degrees(np.linalg.norm(rx['vehicle_angular_velocity'],axis=1))
            speed=np.linalg.norm(p[:,1:4],axis=1)
            acc=np.linalg.norm(p[:,4:7],axis=1)
            mode=rx['vehicle_control_mode']
            airborne=(p[:,0]<-.45)&(mode==1).all(axis=1)
            steady=airborne&(speed<.20)&(rate<10)&(acc<.60)
            poserr=np.array([s['position_error_m'] for s in group],dtype=float)
            steady &= poserr<.25
            row=dict(运行=key,动作=action,起点北京时间=local(t[0]),持续_s=t[-1]-t[0]+.05,
                Roll目标_deg=target[0,0],Pitch目标_deg=target[0,1],Roll实测均值_deg=np.nanmean(measured[:,0]),
                Pitch实测均值_deg=np.nanmean(measured[:,1]),速度P95_m_s=np.nanpercentile(speed,95),
                角速率P95_deg_s=np.nanpercentile(rate,95),加速度P95_m_s2=np.nanpercentile(acc,95),
                位置误差P95_m=np.nanpercentile(poserr,95),离地占比=np.mean(airborne),严格稳定占比=np.mean(steady),
                高度中位_m=-np.nanmedian(p[:,0]))
            for dim,i in [('Roll',0),('Pitch',1)]:
                row[dim+'跟踪RMS_deg']=np.sqrt(np.nanmean((measured[:,i]-target[:,i])**2))
            if key=='172935':
                z=sample_ulog(t,d,start,u)
                internal=angles(z['attitude_setpoint_q'])
                via_ulog=angles(z['q'])
                row.update(与ULog姿态差P95_deg=np.nanpercentile(np.max(abs(via_ulog-measured),axis=1),95),
                           ULog指令差P95_deg=np.nanpercentile(np.max(abs(np.degrees(z['jerk'])-target),axis=1),95),
                           Roll内部目标_deg=np.nanmean(internal[:,0]),Pitch内部目标_deg=np.nanmean(internal[:,1]),
                           Roll内部目标跟踪误差_deg=np.nanmean(via_ulog[:,0]-internal[:,0]),
                           Pitch内部目标跟踪误差_deg=np.nanmean(via_ulog[:,1]-internal[:,1]),
                           俯仰分配残差绝对P95_Nm=np.nanpercentile(abs(z['allocator_pitch_residual_nm']),95),
                           电压中位_V=np.nanmedian(z['voltage_v']),电池告警中位=np.nanmedian(z['warning']),
                           Roll请求均值_Nm=np.nanmean(z['torque_command'][:,0]),Pitch请求均值_Nm=np.nanmean(z['torque_command'][:,1]))
                mask=steady&(z['nav_state']==14)&(z['arming_state']==2)&(z['active']==1)
                row['用于拟合_s']=mask.sum()*.05
                if mask.sum()>=20:
                    h_all.append(sensitivity(via_ulog[mask],6.).mean(axis=0))
                    y_all.append(z['torque_command'][mask].mean(axis=0))
                    action_times.append(t[mask].mean()-start)
                    action_ids.append(action)
            actions.append(row)
            if key in ('172935','174402','180644'):
                series.append((key,action,target[0],np.nanmedian(measured,axis=0)))
    fit=fit_actions(np.array(h_all),np.array(y_all),np.array(action_times),action_ids)
    position=[]
    for k in ('42','43','44','47'):
        f,d2,s,_=flights[k]
        t=s+np.arange(0,(f.last_timestamp-f.start_timestamp)/1e6,.05)
        z=sample_ulog(t,d2,s,f)
        states=d2['vehicle_status']
        trans=np.flatnonzero(np.diff(states['nav_state'])!=0)+1
        boundary=(states['nav_state_timestamp'][trans].astype(float)-f.start_timestamp)/1e6+s
        kill=min([(e.timestamp-f.start_timestamp)/1e6+s for e in f.logged_messages if 'Kill engaged' in e.message],default=t[-1])
        distance=np.min(abs(t[:,None]-boundary),axis=1) if len(boundary) else np.full(len(t),np.inf)
        att=angles(z['q']); ref=angles(z['attitude_setpoint_q'])
        keep=(distance>5)&(t<kill)&(z['nav_state']==2)&(z['arming_state']==2)&(z['ground_contact']==0)&(z['landed']==0)&(z['active']==1)&(z['z']<-.45)
        keep&=(z['takeoff_output_scale']>.99)&(z['landing_output_scale']>.99)
        keep&=(np.hypot(z['vx'],z['vy'])<.35)&(abs(z['vz'])<.20)&(np.degrees(np.linalg.norm(z['xyz'],axis=1))<15)
        keep&=np.isfinite(att).all(axis=1)&np.isfinite(ref).all(axis=1)&np.isfinite(z['torque_command']).all(axis=1)
        for key in ('xy_valid','z_valid','v_xy_valid','v_z_valid'):
            keep&=z[key]==1
        if keep.sum()<3:
            position.append(dict(日志=k,有效秒=keep.sum()*.05))
            continue
        h=sensitivity(att[keep],f.initial_parameters['HNTR_MASS'])
        y=z['torque_command'][keep]
        b=np.linalg.lstsq(h.reshape(-1,3),y.ravel(),rcond=None)[0]
        position.append(dict(日志=k,有效秒=keep.sum()*.05,俯仰误差均值_deg=np.mean((att-ref)[keep,1]),
                             x_mm=b[0]*1000,y_mm=b[1]*1000,z_mm=b[2]*1000,条件数=np.linalg.cond(h.reshape(-1,3))))
    for name,table in [('ULog配对',inventory),('NUC运行',runs),('逐动作',actions),('Offboard力矩模型',fit),('Position独立拟合',position)]:
        pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
    graph=pd.DataFrame(series,columns=['run','action','target','measured'])
    fig,axs=plt.subplots(2,1,figsize=(9.5,5.3),sharex=True,layout='constrained')
    for i,name in enumerate(['Roll','Pitch']):
        ax=axs[i]
        block=graph[graph.run=='172935']
        ax.step(block.action,[r[i] for r in block.target],where='mid',color='#374151',label='Command (FRD)')
        for j,(run,group) in enumerate(graph.groupby('run')):
            ax.plot(group.action,[r[i] for r in group.measured],marker='o',ms=3,
                    label=run[:2]+':'+run[2:4]+' run',color=['#146775','#b85b27','#935e94'][j])
        ax.set_ylabel(f'{name} (deg)');ax.grid(alpha=.2)
    axs[0].legend(ncols=4,loc='upper left',fontsize=8)
    axs[-1].set_xlabel('Action (RECORDING)')
    fig.savefig(OUT/'三次辨识姿态对照.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
