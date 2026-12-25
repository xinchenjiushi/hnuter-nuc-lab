"""使用 python 复算.py --cog 生成逐架与合并的稳定段重心拟合。"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(out, dt, records, matrices, inventory, fit):
    masses = {row['日志']: row['质量设定'] for row in inventory}
    workspace = [k for k in records if k != 'A']
    groups = {k: [k] for k in records}
    for mass in sorted({masses[k] for k in workspace}):
        groups[f'{mass:g} kg组'] = [k for k in workspace if masses[k] == mass]
    groups['工作区合并'] = workspace
    if 'A' in records:
        groups['含归档合并'] = workspace + ['A']
    rows, shared_errors = [], []
    for seconds, before_first in [(5, False), (10, False), (5, True)]:
        data = {}
        for k, df in records.items():
            valid = df.loc[df.selected]
            use = valid.edge_distance_s.to_numpy() > seconds
            if before_first:
                use &= valid.before_first_edge.to_numpy()
            H, y = matrices[k]
            assert len(use) == len(y)
            use &= np.isfinite(y).all(axis=1) & np.isfinite(H).all(axis=(1, 2))
            data[k] = (H[use], y[use])
        for group, keys in groups.items():
            if any(len(data[k][1]) < 3 for k in keys):
                continue
            for weighting in (['架次等权', '样本等权'] if len(keys)>1 else ['单架']):
                hs, ys, counts = [], [], []
                for key in keys:
                    h, y = data[key]
                    counts.append(len(y))
                    w = 1/np.sqrt(len(y)) if weighting == '架次等权' else 1
                    hs.append(h*w)
                    ys.append(y*w)
                h, y = np.concatenate(hs), np.concatenate(ys)
                r = fit(h, y)
                singular = np.linalg.svd(h.reshape(-1,3), compute_uv=False)
                denom = len(keys) if weighting == '架次等权' else sum(counts)
                delta = y - h @ r
                row = {
                    '集合': group, '日志': ','.join(keys), '边沿排除半宽_s': seconds,
                    '仅首次切换前': before_first, '权重': weighting, '有效秒': sum(counts)*dt,
                    'x_mm':r[0]*1000, 'y_mm':r[1]*1000, 'z_mm':r[2]*1000,
                    '三轴矩阵条件数':singular[0]/singular[-1],
                    '俯仰请求RMS_Nm':np.linalg.norm(y[:,1])/np.sqrt(denom),
                    '俯仰拟合残差RMS_Nm':np.linalg.norm(delta[:,1])/np.sqrt(denom)}
                rows.append(row)
                if (group=='工作区合并' and weighting=='架次等权' and
                    seconds==5 and not before_first):
                    for key, (b, truth) in data.items():
                        rms = np.sqrt(np.mean((truth-b@r)**2,axis=0))
                        shared_errors.append((key,key in keys,*rms))
    result=pd.DataFrame(rows)
    result.to_csv(out/'稳定段重心拟合.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
    errors=pd.DataFrame(shared_errors,columns=['日志','参与共同拟合','滚转残差RMS_Nm','俯仰残差RMS_Nm','偏航残差RMS_Nm'])
    errors.to_csv(out/'共同偏移逐架残差.csv',index=False,encoding='utf-8-sig',float_format='%.6f')

    main = result[(result['边沿排除半宽_s']==5) & ~result['仅首次切换前']]
    single = main[main['权重']=='单架'].set_index('集合')
    joint = main[(main['集合']=='工作区合并') & (main['权重']=='架次等权')].iloc[0]
    fig, axes = plt.subplots(1,3,figsize=(9,4.6),sharey=True,layout='constrained')
    labels = list(single.index) + ['27–33']
    for ax,column,axis_name in zip(axes,['x_mm','y_mm','z_mm'],['X (forward)','Y (right)','Z (down)']):
        ax.axvline(0,c='#bcc7ca',lw=.85)
        ax.axvline(joint[column],c='#49606e',ls='--',lw=1)
        for i,k in enumerate(single.index):
            color = '#b65b26' if masses[k]<5 else '#266486'
            ax.scatter(single.loc[k,column], i, marker='o',facecolors='none' if k=='A' else color,edgecolors=color,s=52)
        ax.scatter(joint[column],len(labels)-1,marker='D',color='#26363e',s=64)
        ax.set_title(axis_name)
        ax.set_xlabel('mm')
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
        ax.set_ylim(len(labels)-.5,-.5)
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].set_ylabel('Flight log')
    fig.savefig(out/'稳定段重心偏移.png',dpi=170)
    plt.close(fig)
