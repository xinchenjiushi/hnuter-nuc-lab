"""在本目录执行 python 复算.py 。依赖 pyulog, numpy, pandas, matplotlib。"""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyulog import ULog

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DT = .05
ARCHIVE = (OUT.parent / "实飞数据/飞控日志/log_32_未知日期.ulg")
records, inventory, edges, quality, matrices, feedback = {}, [], [], [], {}, {}


def rms(x):
    return np.sqrt(np.mean(x*x))


def attitude(q):
    w, x, y, z = q.T
    return np.degrees(np.column_stack((
        np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
        np.arcsin(np.clip(2*(w*y-z*x), -1, 1)))))


def analyze(path, label):
    u = ULog(str(path))
    origin = u.start_timestamp
    t = np.arange(0, (u.last_timestamp-origin)/1e6, DT)
    def time(d):
        return (d['timestamp'].astype(float)-origin)/1e6
    def pick(name, keys, gap, hold=False):
        d = u.get_dataset(name).data
        ts = time(d)
        hi = np.clip(ts.searchsorted(t), 0, len(ts)-1)
        lo = np.clip(ts.searchsorted(t, side='right')-1, 0, len(ts)-1)
        idx = lo if hold else np.where(abs(t-ts[hi]) < abs(t-ts[lo]), hi, lo)
        a = np.column_stack([d[k][idx] for k in keys]).astype(float)
        a[(abs(t-ts[idx]) > gap) | (hold & (t < ts[idx]))] = np.nan
        return a
    def cols(s,n):
        return [f'{s}[{i}]' for i in range(n)]
    def control(keys):
        return pick('hnuter_control_status', keys, .035)
    def scalar(topic, key, gap):
        return pick(topic,[key],gap,True)[:,0]
    actual = attitude(pick('vehicle_attitude',cols('q',4),.045))
    ref = attitude(control(cols('attitude_setpoint_q',4)))
    err = (actual-ref+180)%360-180
    omega = pick('vehicle_angular_velocity',cols('xyz',3),.035)
    pos = pick('vehicle_local_position',['z','vx','vy','vz','xy_valid','z_valid','v_xy_valid','v_z_valid'],.075)
    nav = scalar('vehicle_status','nav_state',1.3)
    active = control(['active'])[:,0] == 1
    kill_times = [(m.timestamp-origin)/1e6 for m in u.logged_messages if 'Kill engaged' in m.message]
    kill = min(kill_times, default=t[-1])
    in_air = ((scalar('vehicle_land_detected','landed',1.4)==0) &
              (scalar('vehicle_status','arming_state',1.3)==2) & (t<kill))
    navdata = u.get_dataset('vehicle_status').data
    nav_raw = navdata['nav_state']
    guard = np.ones(len(t),bool)
    edge_distance = np.full(len(t), np.inf)
    first_edge = np.inf
    for j in np.flatnonzero(np.diff(nav_raw)!=0)+1:
        e = (float(navdata['nav_state_timestamp'][j])-origin)/1e6
        if abs(e-time(navdata)[j])>1.3:
            e = time(navdata)[j]
        guard &= abs(t-e)>2
        edge_distance = np.minimum(edge_distance, abs(t-e))
        first_edge = min(first_edge, e)
        if nav_raw[j-1]==14 and nav_raw[j]==2 and e<kill:
            c = u.get_dataset('hnuter_control_status').data
            a = u.get_dataset('vehicle_attitude').data
            at = time(a)
            ap = attitude(np.column_stack([a[k] for k in cols('q',4)]))[:,1]
            win = (at>=e)&(at<e+1)&(at<kill)
            ci = np.searchsorted(time(c),e)
            if ci<len(time(c)) and time(c)[ci]-e<.12 and win.any():
                target0 = attitude(np.array([[c[f'attitude_setpoint_q[{i}]'][ci] for i in range(4)]]))[0,1]
                cwin = (time(c)>=e)&(time(c)<min(e+1,kill))
                prior = (float(navdata['nav_state_timestamp'][j-1])-origin)/1e6
                edges.append([label,e,e-prior,target0-np.interp(time(c)[ci],at,ap),np.max(ap[win])-np.interp(e,at,ap),
                              c['allocator_pitch_residual_nm'][ci], np.max(abs(c['allocator_pitch_residual_nm'][cwin]))])
    base = (in_air & (nav==2) & active & guard & (pos[:,0]<-.45)
            & (pos[:,4:]==1).all(axis=1)
            & (control(['takeoff_output_scale','landing_output_scale'])>.99).all(axis=1)
            & (control(['ground_contact','landing_suppression_active'])==0).all(axis=1)
            & np.isfinite(err).all(axis=1))
    vxy = np.linalg.norm(pos[:,1:3],axis=1)
    rate = np.degrees(np.linalg.norm(omega,axis=1))
    def quiet(v,z,w):
        return base & (vxy<v) & (abs(pos[:,3])<z) & (rate<w)
    sel = quiet(.35,.20,15)
    mass = u.initial_parameters['HNTR_MASS']
    r,p = np.radians(actual.T)
    force = np.column_stack((np.sin(p),-np.sin(r)*np.cos(p),-np.cos(r)*np.cos(p)))*mass*9.80665
    eye = np.eye(3)
    H = np.cross(eye[None,:,:],force[:,None,:]).transpose(0,2,1)
    tau = control(cols('torque_command',3))
    data = {'t_s':t, 'roll':actual[:,0],'pitch':actual[:,1], 'pitch_ref':ref[:,1],
            'roll_err':err[:,0],'pitch_err':err[:,1], 'candidate':base,'selected':sel,
            'nav':nav,'in_air':in_air,'tau':tau[:,1],
            'edge_distance_s':edge_distance,'before_first_edge':t < first_edge}
    for n in ['p','d','i','gravity','bias','trim']:
        data[n] = control([f'torque_{n}[1]'])[:,0]
    data['resid'] = control(['allocator_pitch_residual_nm'])[:,0]
    data['tail_limit'] = pick('hnuter_allocator_status',['tail_limited'],.035)[:,0]
    data['tail_req'],data['tail_cmd'] = pick('hnuter_allocator_status',['tail_force_requested','tail_force_commanded'],.035).T
    df = pd.DataFrame(data)
    records[label]=df
    matrices[label]=(H[sel],tau[sel])
    feedback[label] = tau[sel]-control(cols('torque_trim',3))[sel]
    acc = pick('vehicle_local_position',['ax','ay','az'],.075)
    for name,mask in [('宽',quiet(.50,.30,22)),('主',sel),('严',quiet(.20,.12,10)),('低加速度',sel & (np.linalg.norm(acc,axis=1)<.8))]:
        if mask.any():
            quality.append([label,name,mask.sum()*DT,np.median(err[mask,1]),np.median(tau[mask,1])])
    summary = dict(日志=label,文件=path.name,SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),固件=u.msg_info_dict['ver_sw'],质量设定=mass,
                   原始时长_s=t[-1],空中至Kill_s=in_air.sum()*DT,空中Offboard_s=(in_air&(nav==14)).sum()*DT,
                   有效Position_s=base.sum()*DT,准静态_s=sel.sum()*DT,掉包事件=len(u.dropouts),解析损坏=u.file_corruption)
    summary.update({k:df.loc[sel,k].mean() for k in ['pitch','pitch_ref','pitch_err','roll_err','p','d','i','gravity','bias','trim','tau']})
    h=H[sel,1,0]
    # Under the quasi-static approximation h is -Fz; a constant h mimics a bias.
    summary.update(力臂系数相对标准差=np.std(h)/abs(np.mean(h)),俯仰跟踪RMS_deg=rms(err[sel,1]),
                   实际Pitch_P10=np.quantile(actual[sel,1],.1),实际Pitch_P90=np.quantile(actual[sel,1],.9))
    summary.update(pitch_P10=df.loc[sel,'pitch_err'].quantile(.1),pitch_P90=df.loc[sel,'pitch_err'].quantile(.9),
                   分配残差绝对P95=df.loc[sel,'resid'].abs().quantile(.95),
                   尾推限幅占比=df.loc[sel,'tail_limit'].mean(),
                   力矩求和误差绝对P95=(df.tau-df.p-df.d-df.i-df.trim)[sel].abs().quantile(.95))
    inventory.append(summary)


sources = {p.name.split('_')[1]:p for p in sorted(ROOT.rglob('log_*.ulg')) if p.name.split('_')[1] in ('27','28','29','30','31','32','33')}
for label,path in sources.items():
    analyze(path,label)
if ARCHIVE.exists():
    analyze(ARCHIVE,'A')


def fit(H,y):
    return np.linalg.lstsq(H.reshape(-1,3), y.ravel(),rcond=None)[0]


if __name__ == '__main__' and sys.argv[1:] == ['--cog']:
    from 稳定段重心 import summarize
    summarize(OUT, DT, records, matrices, inventory, fit)
    sys.exit()


def save(rows, cols, name):
    pd.DataFrame(rows,columns=cols).to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.6f')


save(inventory,None,'架次筛选.csv')
save(quality,['日志','筛选','秒','俯仰误差中位_deg','俯仰请求中位'],'筛选敏感性.csv')
save(edges,['日志','切回时刻_s','前一Offboard时长_s','初帧目标减实测_deg','后1秒抬头增量_deg','首帧分配残差_Nm','1秒绝对残差峰值_Nm'],'模式边沿.csv')
results=[]
for train,(H,y) in matrices.items():
    if len(y)<3:
        continue
    r=fit(H,y)
    constant=y.mean(axis=0)
    additional=fit(H,feedback[train])
    sv=np.linalg.svd(H.reshape(-1,3),compute_uv=False)
    for test,(B,truth) in matrices.items():
        if not len(truth):
            continue
        yc=truth[:,1]
        previous = np.array([-.06660,.01091,.00568])
        net=feedback[test][:,1]
        results.append([train,test,*list(1000*r),sv[0]/sv[-1],rms(yc),rms(yc-constant[1]),rms(yc-(B@r)[:,1]),rms(yc-(B@previous)[:,1]),
                        rms(net-feedback[train][:,1].mean()),rms(net-(B@additional)[:,1])])
cv = pd.DataFrame(results,columns=['辨识','测试','x_mm','y_mm','z_mm','条件数','零模型','常力矩','等效力臂','纪要原参数','扣配平后常力矩','扣配平后力臂'])
save(cv,None,'整架交叉预测.csv')
leave=[]
for test in list(sources)+(['A'] if 'A' in matrices else []):
    same=[str(q['日志']) for q in inventory if q['日志']!=test and q['日志']!='A' and q['固件']==next(x['固件'] for x in inventory if x['日志']==test)]
    if not same:
        continue
    # Equal weight for each training flight, irrespective of its duration.
    hs,ys=zip(*[(matrices[k][0]/np.sqrt(len(matrices[k][1])),matrices[k][1]/np.sqrt(len(matrices[k][1]))) for k in same if len(matrices[k][1])])
    r=fit(np.concatenate(hs),np.concatenate(ys)); b=np.mean([matrices[k][1].mean(axis=0) for k in same],axis=0)
    B,Y=matrices[test]
    leave.append([test,','.join(same),*list(1000*r),rms(Y[:,1]-b[1]),rms(Y[:,1]-(B@r)[:,1])])
save(leave,['测试','训练','x_mm','y_mm','z_mm','常力矩','等效力臂'],'同固件整架留出.csv')
off=[]
folder=ARCHIVE.parent/'20261112_205950_降带宽版'
for label,rel in [('A','对照架次原始数据/hnuter_1794484036.csv'),('32','对照架次原始数据/hnuter_1794487118.csv'),('33','nuc_run/external_control/hardware/drcda_v2/hnuter_1794488391.csv')]:
    path=folder/rel
    if not path.exists():
        continue
    csv=pd.read_csv(path,low_memory=False)
    ok=(csv.offboard==1)&(csv.armed==1)&(csv.hardware_control_active==1)&(csv.v2_output_enabled==1)
    for session,d in csv[ok].groupby('v2_control_session_id'):
        error=d.pitch_deg-d.target_pitch_deg
        off.append([label,path.name,session,len(d),rms(error),abs(error).quantile(.90)])
save(off,['日志','机载CSV','控制段','样本','俯仰跟踪RMS_deg','绝对误差P90_deg'],'外部控制分段.csv')
fig,axes = plt.subplots(len(records),1,figsize=(10,1.58*len(records)),layout='constrained')
for ax,(label,df) in zip(axes,records.items()):
    ok=df.in_air & (df.nav==2)
    ax.plot(df.t_s,df.pitch.where(df.in_air),color='#42668a',lw=1,label='Measured pitch')
    ax.plot(df.t_s,df.pitch_ref.where(ok),color='#c0661c',lw=1,label='Position target')
    ax.scatter(df.t_s[df.selected],df.pitch[df.selected],s=2.5,color='#25895a',label='Quasi-static')
    ax.set(ylabel=f'{label} (deg)'); ax.grid(alpha=.2)
axes[0].legend(loc='upper left',ncol=3,fontsize=8)
axes[-1].set_xlabel('Seconds since ULog start')
fig.savefig(OUT/'俯仰时序.png',dpi=150)
