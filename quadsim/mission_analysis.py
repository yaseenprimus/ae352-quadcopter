"""Evaluate actual flight logs, including the last airborne sample."""
import numpy as np
from .missions import CircleMission, WaypointMission

norm = lambda a: np.linalg.norm(a, axis=-1)


def integrate(y, t):
    return np.sum((y[1:]+y[:-1]) * np.diff(t) * .5)


def evaluate(L, goal):
    t, x = L['t'], L['x']
    p, v = x[:, :3], x[:, 3:6]
    m, checks = {}, {}

    def window(a, b):
        return (t >= a) & (t <= b)

    def check(name, value, target, tol):
        m[name] = float(value)
        checks[name] = bool(abs(value-target) <= tol)

    if goal == 2:
        k = window(CircleMission.t_start, CircleMission.t_final)
        tt = t[k]
        r, speed = norm(p[k,:2]), norm(v[k,:2])
        angle = np.unwrap(np.arctan2(p[k,1], p[k,0]))
        err = norm(p[k]-L['p_ref'][k])
        duration = tt[-1]-tt[0]
        m.update(duration_s=duration, mean_radius_m=r.mean(), mean_speed_mps=speed.mean(),
                 mean_altitude_m=p[k,2].mean(), distance_m=integrate(speed,tt),
                 rms_position_error_m=np.sqrt(np.mean(err**2)), max_position_error_m=err.max())
        checks['duration_s'] = bool(duration >= 60-1e-9)
        check('max_radius_error_m', max(abs(r-2)), 0, .1)
        check('max_speed_error_mps', max(abs(speed-.5)), 0, .05)
        check('revolutions', (angle[-1]-angle[0])/(2*np.pi), duration*.25/(2*np.pi), .05)
    else:
        k = window(8, 34)
        check('takeoff_drift_m', norm(p[window(0,8),:2]).max(), 0, .1)
        for i, start in enumerate([8,24]):
            w = window(start,start+5)
            leg = f'leg{i+1}_'
            path = integrate(norm(v[w,:2]), t[w])
            m[leg+'path_m'] = path
            check(leg+'distance_m', p[w,i][-1]-p[w,i][0], 5, .1)
            check(leg+'mean_speed_mps', path/(t[w][-1]-t[w][0]), 1, .05)
            check(leg+'cross_track_m', max(abs(p[w,1-i]-5*i)), 0, .1)
            h = window(15,17) if i == 0 else window(32,34)
            check(leg+'hover_error_m', norm(p[h]-[5,5*i,1]).max(), 0, .1)
            check(leg+'hover_speed_mps', norm(v[h]).max(), 0, .05)
        yaw = np.degrees(np.unwrap(x[:,8]))
        check('yaw_change_deg', yaw[window(23,24)].mean()-yaw[window(16,17)].mean(),90,2)
        check('turn_drift_m', norm(p[window(17,24),:2]-[5,0]).max(), 0, .1)
        start = WaypointMission.t_land
        hits = np.flatnonzero((t >= start) & (p[:,2] <= 0))
        j = int(hits[0]) if hits.size else len(t)
        airborne = (t >= start) & (np.arange(len(t)) < j)
        checks['ground_contact'] = bool(hits.size and airborne.any() and p[-1,2] <= 0)
        if hits.size and airborne.any():
            m['touchdown_s'] = t[j]
            check('touchdown_vertical_mps', abs(v[j-1,2]),0,.01)
            check('touchdown_total_mps', norm(v[j-1]),0,.01)
        if airborne.any():
            check('peak_descent_mps', max(0., -v[airborne,2].min()),0,.01)
            m['peak_descent_time_s'] = t[airborne][np.argmin(v[airborne,2])]
            m['descent_margin_cm_s'] = 1 - 100*m['peak_descent_mps']
            m['descent_samples_over_limit'] = np.count_nonzero(v[airborne,2] < -.01)
            check('landing_drift_m', norm(p[airborne,:2]-[5,5]).max(),0,.1)
        check('final_speed_mps', norm(v[-1]),0,.01)
        m['final_z_m'] = p[-1,2]
    check('max_altitude_error_m', max(abs(p[k,2]-1)),0,.05)
    m.update(mean_power_W=L['P_batt'].mean(), peak_power_W=L['P_batt'].max(),
             energy_Wh=integrate(L['P_batt'],t)/3600, final_soc_pct=100*L['soc'][-1],
             min_soc_pct=100*min(L['soc']), min_voltage_V=min(L['V_batt']),
             peak_current_A=max(L['I_batt']), peak_torque_Nm=abs(L['u']).max(),
             peak_rpm=x[:,12:16].max()*30/np.pi,
             max_tilt_deg=np.degrees(np.arccos(np.clip(np.cos(x[:,6])*np.cos(x[:,7]),-1,1))).max())
    checks['reserve_20_pct'] = bool(m['min_soc_pct'] >= 20)
    return dict({k:float(val) for k,val in m.items()}, checks=checks, passed=all(checks.values()))

