"""Run both missions or select --goal 2/3 and optionally --nominal-only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quadsim import plotting as qp
from quadsim.params import QuadParams, BOM, total_mass
from quadsim.analysis import closed_loop_eigs, momentum_theory_check
from quadsim.missions import run_case, CircleMission, WaypointMission
from quadsim.mission_analysis import evaluate, norm


def save(fig, path):
    fig.savefig(path)
    qp.plt.close(fig)


def export(L, goal, folder, tag):
    t, x, r = L['t'], L['x'], L['p_ref']
    dt = t[1]-t[0]
    k = slice(None,None,round(.1/dt))
    data = np.column_stack([t[k], x[k,:12], np.degrees(x[k,6:9]), x[k,12:16]*30/np.pi,
                            L['u'][k], L['thrust'][k], L['P_batt'][k], L['soc'][k],
                            r[k], L['v_ref'][k], np.degrees(L['psi_ref'][k])])
    hdr = ('t,x,y,z,vx,vy,vz,phi,theta,psi,p,q,r,phi_deg,theta_deg,psi_deg,'
           'rpm1,rpm2,rpm3,rpm4,tau1,tau2,tau3,tau4,T1,T2,T3,T4,P_batt,soc,'
           'x_ref,y_ref,z_ref,vx_ref,vy_ref,vz_ref,psi_ref_deg')
    np.savetxt(folder/f'{tag}_timeseries.csv', data, delimiter=',', header=hdr, comments='', fmt='%.9g')
    if goal == 3:
        w = t >= WaypointMission.t_land
        np.savetxt(folder/f'{tag}_landing_data.csv',
                   np.column_stack([t[w],x[w,:6],r[w,2],L['v_ref'][w,2]]),
                   delimiter=',', header='t,x,y,z,vx,vy,vz,z_ref,vz_ref', comments='', fmt='%.10g')

    def plot(fig, name):
        save(fig, folder/f'{tag}_{name}.png')

    title = f' - Goal {goal}, case {tag}'
    window = (CircleMission.t_start, CircleMission.t_final) if goal == 2 else (8,34)
    span = dict(window=window)
    plot(qp.fig_position(L, span, title), 'position')
    fig = qp.fig_euler(L, span, title)
    for ax, label in zip(fig.axes, ('roll','pitch','yaw')):
        ax.set_ylabel(label+' [deg]')
    plot(fig, 'euler')
    plot(qp.fig_power(L, span, title), 'power')
    plot(qp.fig_rotors(L, title), 'rotors')
    fig = qp.fig_3d(L,title)
    if goal == 3:
        fig.axes[0].set(xlim=(-.5,5.5), ylim=(-.5,5.5))
    plot(fig, '3d')
    fig, ax = qp.plt.subplots(figsize=(6,5))
    ax.plot(x[:,0],x[:,1], color=qp.C[0],label='simulated')
    ax.plot(r[:,0],r[:,1],'--',color=qp.C[1],lw=1,label='reference')
    ax.scatter(*x[0,:2],color=qp.C[2],label='start',zorder=5)
    ax.scatter(*x[-1,:2],color=qp.C[1],label='end',zorder=5)
    ax.set(xlabel='x [m]',ylabel='y [m]',aspect='equal',title='Horizontal trajectory'+title)
    ax.legend(loc='best')
    plot(fig,'trajectory')

    def series(name, heading, w, rows):
        fig, axes = qp.plt.subplots(len(rows),1,sharex=True,figsize=(8,5.8))
        for ax, (label, actual, target) in zip(axes,rows):
            ax.plot(t[w],actual[w],color=qp.C[0],label='simulated')
            if np.isscalar(target):
                ax.axhline(target,color=qp.C[1],ls='--',label='limit' if 'down' in label else 'target')
            else:
                ax.plot(t[w],target[w],color=qp.C[1],ls='--',label='reference')
            ax.set_ylabel(label)
            if name == 'landing' and 'downward' in label and w.any():
                i = np.argmax(actual[w])
                peak = actual[w][i]
                ax.scatter(t[w][i],peak,color=qp.C[2],zorder=5,s=25,
                           label=f'peak {peak:.3f} cm/s')
                ax.set_ylim(min(-.05,actual[w].min()-.05), max(1.25,peak+.25))
                ax.legend(ncol=3,loc='upper right',fontsize=8)
            else:
                ax.legend(ncol=2,loc='upper right',fontsize=8)
        axes[-1].set_xlabel('time [s]')
        fig.suptitle(heading+title)
        plot(fig,name)

    speed = norm(x[:,3:5])
    if goal == 2:
        series('circle_accuracy','Circular flight errors',t>=window[0],[
            ('radius error [cm]',100*(norm(x[:,:2])-2),0),
            ('altitude error [cm]',100*(x[:,2]-1),0),
            ('speed error [cm/s]',100*(speed-.5),0)])
    else:
        series('maneuvers','Maneuvers',t<=34,[
            ('x [m]',x[:,0],r[:,0]), ('y [m]',x[:,1],r[:,1]),
            ('speed [m/s]',speed,norm(L['v_ref'][:,:2])),
            ('yaw [deg]',np.degrees(x[:,8]),np.degrees(L['psi_ref']))])
        hits = np.flatnonzero((t>=34)&(x[:,2]<=0))
        end = hits[0] if hits.size else len(t)
        series('landing','Airborne descent',(t>=34)&(np.arange(len(t))<end),[
            ('altitude [m]',x[:,2],r[:,2]),('downward speed [cm/s]',-100*x[:,5],1)])


def report(goal, nominal_only=False, simulate_case=run_case):
    folder = ROOT/'results'/f'goal{goal}'
    if nominal_only:
        folder = folder/'nominal_only'
    folder.mkdir(parents=True,exist_ok=True)
    P = QuadParams()
    mt = momentum_theory_check(P)
    eig, _ = closed_loop_eigs(P)
    fig = qp.fig_eigs(eig, title='Goal 1 baseline poles at hover')
    save(fig, folder/'eigenvalues.png')
    results = dict(FM=float(mt['FM']),eig_max_real=float(eig.real.max()))
    with (folder/'bom.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['role','part','qty','unit_mass_g','total_mass_g','note'])
        for part in BOM:
            writer.writerow([part.role,part.part,part.qty,part.unit_mass*1000,part.mass*1000,part.note])
        writer.writerow(['TOTAL','','','',total_mass()*1000,''])
    title = ('2 m circle at 1 m, 0.5 m/s for 60 s' if goal==2 else
             'two 5 m legs at 1 m, 90 deg left yaw and vertical landing')
    lines = [f'AE352 GOAL {goal} - {title}',P.summary(),
             f'Baseline Goal 1 hover equilibrium: {len(eig)} poles, max real part {eig.real.max():.4f} /s',
             'Hover momentum theory: '+', '.join(f'{k}={v:.4g}' for k,v in mt.items()),
             'Tracking tolerances are proposed evaluation criteria. See GOALS23.md.']
    for tag in ('A',) if nominal_only else ('A','B'):
        case = 'nominal' if tag=='A' else 'wind, gust, sensors, +8% mass, +10% inertia'
        print(f'Goal {goal}, case {tag} - {case}',flush=True)
        L = simulate_case(goal,P,tag=='B')
        m = results[tag] = evaluate(L,goal)
        lines.append(f'\n=== Case {tag} - {case} ===')
        for key, value in m.items():
            if key not in ('checks','passed'):
                lines.append(f'{key:32s} {value:.8g}')
        for name,ok in m['checks'].items():
            lines.append(f"{name:32s} {'PASS' if ok else 'FAIL'}")
        lines.append("Overall: "+("PASS" if m['passed'] else "FAIL"))
        export(L,goal,folder,tag)
        del L
    (folder/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
    summary = '\n'.join(lines)+'\n'
    (folder/'summary.txt').write_text(summary,encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal',type=int,choices=(2,3))
    parser.add_argument('--nominal-only',action='store_true')
    args = parser.parse_args()
    for g in [args.goal] if args.goal else [2,3]:
        report(g,args.nominal_only)

