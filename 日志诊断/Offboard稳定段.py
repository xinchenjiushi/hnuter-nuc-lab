"""离线读取机载 CSV 与相同架次的 ULog，仅拟合 Offboard 控制模式。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyulog import ULog

OUT = Path(__file__).resolve().parent
ARCH = (OUT.parent / '实飞数据/飞控日志/20261112_205950_降带宽版')
NOV2 = (OUT.parent / '实飞数据/NUC_20261127_control/source/hnuter_ctrl/Hnuter-Controller-main/hnuter_logs/hardware_drcda_v2/status_fix_20261102_194809')
CSV = {
    '28': NOV2/'external_control/hardware/drcda_v2/hnuter_1793620089.csv',
    '32': ARCH/'对照架次原始数据/hnuter_1794487118.csv',
    '33': ARCH/'nuc_run/external_control/hardware/drcda_v2/hnuter_1794488391.csv',
    'A': ARCH/'对照架次原始数据/hnuter_1794484036.csv',
}
POS = pd.read_csv(OUT/'稳定段重心拟合.csv')
POS = POS[(POS['边沿排除半宽_s']==5)&~POS['仅首次切换前']&(POS['权重']=='单架')].set_index('集合')


def nearest(t, samples):
    hi = np.clip(np.searchsorted(samples,t),0,len(samples)-1)
    lo = np.maximum(hi-1,0)
    return np.where(abs(t-samples[lo]) < abs(t-samples[hi]),lo,hi)


def read_flight(label, path):
    matches = list(OUT.parent.rglob(f'log_{label}_*.ulg')) if label!='A' else [ARCH.parent/'log_32_未知日期.ulg']
    if len(matches)!=1:
        raise ValueError((label,matches))
    u=ULog(str(matches[0]),message_name_filter_list=['vehicle_status','timesync_status','vehicle_attitude','vehicle_local_position','vehicle_land_detected'])
    raw=pd.read_csv(path)
    def topic(name):
        return u.get_dataset(name).data
    sync=topic('timesync_status')
    valid=sync['source_protocol']==2
    remote=sync['remote_timestamp'][valid].astype(float)
    offset=sync['estimated_offset'][valid].astype(float)
    order=np.argsort(remote)
    src=np.array([json.loads(x)['source_timestamps_us']['attitude'] for x in raw.v2_state_timing_json],dtype=float)
    t=(src + np.interp(src,remote[order],offset[order])-u.start_timestamp)/1e6
    if (np.diff(t)<=0).any():
        raise ValueError('nonmonotone sensor clock')
    def times(d):
        return (d['timestamp'].astype(float)-u.start_timestamp)/1e6
    status=topic('vehicle_status')
    ix=np.r_[0,np.flatnonzero(np.diff(status['nav_state']))+1]
    starts=(status['nav_state_timestamp'][ix].astype(float)-u.start_timestamp)/1e6
    nav=status['nav_state'][ix]
    kill=min([(m.timestamp-u.start_timestamp)/1e6 for m in u.logged_messages if 'Kill engaged' in m.message],default=(u.last_timestamp-u.start_timestamp)/1e6)
    ends=np.minimum(np.r_[starts[1:],kill],kill)
    seg=np.clip(starts.searchsorted(t,side='right')-1,0,len(starts)-1)
    a=topic('vehicle_attitude')
    ai=nearest(t,times(a))
    w,x,y,z=[a[f'q[{j}]'][ai].astype(float) for j in range(4)]
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    disagreement=np.maximum(abs(np.degrees(pitch)+raw.pitch_deg),abs(np.degrees(roll)-raw.roll_deg))
    p=topic('vehicle_local_position')
    pi=nearest(t,times(p))
    # The older NUC writer uses -1 when its local nav_state is unavailable.
    # PX4 mode intervals, armed status and landing state remain available.
    si=np.maximum(times(status).searchsorted(t,side='right')-1,0)
    land=topic('vehicle_land_detected')
    li=np.maximum(times(land).searchsorted(t,side='right')-1,0)
    common=((nav[seg]==14)&raw.nav_state.isin([-1,14])&(raw.offboard==1)&(raw.armed==1)&(raw.landed==0)&(raw.ground_contact==0)
        &(status['arming_state'][si]==2)&(land['landed'][li]==0)&(t-times(land)[li]<1.4)
        &(raw.hardware_control_active==1)&(raw.v2_output_enabled==1)&(raw.hardware_handover_blend>=.999)
        &(raw.direct_safety_cutoff==0)&(raw.drcda_status=='solved')&raw.v2_fault.isna()
        &(abs(t-times(a)[ai])<=.045)&(abs(t-times(p)[pi])<=.08)
        &(p['z'][pi]<-.45)&(p['xy_valid'][pi]==1)&(p['z_valid'][pi]==1)&(p['v_z_valid'][pi]==1)&(p['v_xy_valid'][pi]==1)
        &(np.hypot(raw.velocity_x_enu_mps,raw.velocity_y_enu_mps)<.35)&(abs(raw.velocity_z_enu_mps)<.20)
        &(np.degrees(np.linalg.norm(raw[['angular_p_frd_rps','angular_q_frd_rps','angular_r_frd_rps']],axis=1))<15)
        &(disagreement<2))
    y=raw[[f'commanded_tau_{c}_nm' for c in 'xyz']].to_numpy()
    allocated_frame=raw[[f'wrench_tau_{c}_nm' for c in 'xyz']].to_numpy()*[1,-1,-1]
    if not np.allclose(y,allocated_frame,atol=1e-5):
        raise ValueError('wrench frame mismatch: '+label)
    bias=np.array([json.loads(s)['torque_bias_body_nm'] for s in raw.v2_handover_wrench_check_json])
    mass=u.initial_parameters['HNTR_MASS']
    force=mass*9.80665*np.column_stack([np.sin(pitch),-np.sin(roll)*np.cos(pitch),-np.cos(roll)*np.cos(pitch)])
    h=np.cross(np.eye(3)[None,:,:],force[:,None,:]).transpose(0,2,1)
    part=raw.v2_control_session_id.to_numpy()
    return dict(label=label, t=t, part=part, common=common.to_numpy(), margin=np.minimum(t-starts[seg],ends[seg]-t),
                h=h,y=y,bias=bias,pitch=np.degrees(pitch),disagreement=disagreement.to_numpy(),mass=mass,
                source=path.name)


def stable_windows(f, seconds):
    t=f['t']
    eligible=np.flatnonzero(f['common'] & (f['margin']>seconds))
    cuts=(np.diff(eligible)>1)|(np.diff(t[eligible])>.25)|(np.diff(f['part'][eligible])!=0)
    return [i for i in np.split(eligible,np.flatnonzero(cuts)+1) if len(i)>1 and t[i[-1]]-t[i[0]]>=1.]


def fit(h,y,weights):
    a=(h*np.sqrt(weights[:,None,None])).reshape(-1,3)
    r,_,rank,sv=np.linalg.lstsq(a,(y*np.sqrt(weights[:,None])).ravel(),rcond=None)
    if rank<3:
        raise ValueError('insufficient rank')
    return r,sv[0]/sv[-1]


def describe(label,h,y,b,weight,seconds,duration):
    r,condition=fit(h,y,weight)
    clean,_=fit(h,y-b,weight)
    def pitch_rms(arm):
        return np.sqrt(np.average((y-h@arm)[:,1]**2,weights=weight))
    row=dict(集合=label,排除半宽_s=seconds,连续稳定秒=duration,样本=len(y),条件数=condition,
             x_mm=r[0]*1000,y_mm=r[1]*1000,z_mm=r[2]*1000,俯仰残差_Nm=pitch_rms(r),
             扣接管配平x_mm=1000*clean[0],扣接管配平y_mm=1000*clean[1],扣接管配平z_mm=1000*clean[2],
             俯仰请求均值_Nm=np.average(y[:,1],weights=weight),接管配平俯仰均值_Nm=np.average(b[:,1],weights=weight))
    if label in POS.index:
        row['使用同架Position偏移的Offboard俯仰残差_Nm']=pitch_rms(POS.loc[label,['x_mm','y_mm','z_mm']].to_numpy(float)/1000)
    return row


def main():
    flights={k:read_flight(k,p) for k,p in CSV.items()}
    fits,windows,counts=[],[],[]
    for seconds in (5,2):
        selected={}
        for k,f in flights.items():
            segs=stable_windows(f,seconds)
            counts.append(dict(日志=k,排除半宽_s=seconds,来源=f['source'],样本总数=len(f['t']),稳定窗口数=len(segs),
                               稳定样本=sum(map(len,segs))))
            if not segs:
                continue
            indices=[]; ws=[]
            for i in segs:
                t=f['t'][i]
                # Each sample represents half the intervals to its immediate neighbours.
                dt=np.diff(t)
                weights=(np.r_[0,dt]+np.r_[dt,0])*.5
                indices.extend(i);ws.extend(weights)
                windows.append(dict(日志=k,排除半宽_s=seconds,接管段=f['part'][i[0]],起点_ULog秒=t[0],终点_ULog秒=t[-1],
                              持续秒=t[-1]-t[0],样本数=len(i),俯仰中位_deg=np.median(f['pitch'][i]),
                              双端姿态差P95_deg=np.percentile(f['disagreement'][i],95)))
            vec=np.array(ws);i=np.array(indices)
            data=[f[name][i] for name in ['h','y','bias']]
            fits.append(describe(k,*data,vec,seconds,vec.sum()))
            selected[k]=(*data,vec)
        use=[k for k in selected if flights[k]['mass']==6]
        if len(use)>1:
            joint=[np.concatenate([selected[k][j] for k in use]) for j in range(3)]
            w=np.concatenate([selected[k][3]/selected[k][3].sum() for k in use])
            fits.append(describe('6kg Offboard '+'+'.join(use),*joint,w,seconds,sum(selected[k][3].sum() for k in use)))
    for name,rows in [('拟合',fits),('窗口',windows),('覆盖',counts)]:
        pd.DataFrame(rows).to_csv(OUT/f'Offboard稳定段_{name}.csv',index=False,encoding='utf-8-sig',float_format='%.6f')


if __name__=='__main__':
    main()
