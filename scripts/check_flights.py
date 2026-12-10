"""Recheck the exported 10 Hz trajectories and the 1 kHz raw landing logs."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'


def read(goal, tag, kind='timeseries'):
    path = ROOT / f'goal{goal}' / f'{tag}_{kind}.csv'
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    assert np.isfinite(data).all()
    return data


def check(tag):
    for goal in (1, 2, 3):
        d = read(goal, tag)
        t, p, v = d[:,0], d[:,1:4], d[:,4:7]
        assert np.allclose(np.diff(t), .1)
        assert .20 <= d[:,29].min() <= d[:,29].max() <= 1.0
        print(f'Goal {goal} {tag}  final charge {100*d[-1,29]:.3f}%')

        def win(a,b):
            return (t>=a) & (t<=b)

        if goal == 1:
            w = win(8,128)
            assert t[w][-1]-t[w][0] >= 120
            assert max(abs(p[w,2]-1)) <= .05
            assert max(np.linalg.norm(p[w,:2],axis=1)) <= .1
            print('  hover max altitude error [m]',max(abs(p[w,2]-1)))
        elif goal == 2:
            w = win(17,77)
            assert t[w][-1]-t[w][0] >= 60
            r = np.linalg.norm(p[w,:2],axis=1)
            speed = np.linalg.norm(v[w,:2],axis=1)
            angle = np.unwrap(np.arctan2(p[w,1],p[w,0]))
            assert max(abs(r-2)) <= .1 and max(abs(speed-.5)) <= .05
            assert max(abs(p[w,2]-1)) <= .05
            assert abs(angle[-1]-angle[0]-15) <= .05*2*np.pi
            print('  mean radius, altitude and speed',r.mean(),p[w,2].mean(),speed.mean())
        else:
            assert p[0,2]<=0 and max(np.linalg.norm(p[win(0,8),:2],axis=1))<=.1
            assert max(abs(p[win(8,34),2]-1)) <= .05
            for i, start in enumerate([8,24]):
                w = win(start,start+5)
                net = p[w,i][-1]-p[w,i][0]
                speed = np.linalg.norm(v[w,:2],axis=1)
                mean = np.sum((speed[:-1]+speed[1:])*.5*np.diff(t[w]))/5
                cross = max(abs(p[w,1-i]-5*i))
                h = win(15,17) if i == 0 else win(32,34)
                stop = max(np.linalg.norm(v[h],axis=1))
                assert abs(net-5)<=.1 and abs(mean-1)<=.05 and cross<=.1 and stop<=.05
                assert max(np.linalg.norm(p[h]-[5,5*i,1],axis=1)) <= .1
                print('  leg',i+1,'net, mean speed, cross-track, hover speed',net,mean,cross,stop)
            yaw = np.degrees(np.unwrap(d[:,9]))
            turn = yaw[win(23,24)].mean()-yaw[win(16,17)].mean()
            assert abs(turn-90)<=2
            assert max(np.linalg.norm(p[win(17,24),:2]-[5,0],axis=1))<=.1
            a = read(3,tag,'landing_data')
            assert a[0,0]==34 and np.allclose(np.diff(a[:,0]),.001)
            j = np.flatnonzero(a[:,3]<=0)[0]
            assert j>0 and a[-1,3]<=0 and np.linalg.norm(a[-1,4:7])<=.01
            assert max(np.linalg.norm(a[:j,1:3]-[5,5],axis=1)) <= .1
            descent = -a[:j,6]
            impact = np.linalg.norm(a[j-1,4:7])
            print('  yaw deg, peak downward and contact speeds [cm/s]',turn,100*max(descent),100*impact)
            assert max(descent)<=.01 and impact<=.01


if __name__ == '__main__':
    for case in 'AB':
        check(case)
    print('All exported trajectory checks passed.')

