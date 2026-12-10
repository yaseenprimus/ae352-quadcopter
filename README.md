# AE352 Quadcopter Digital Twin

A 6-DOF quadcopter model. The four **motor torques** are the only control input. The model includes rotor-speed dynamics, measured propeller aerodynamics, a DC-motor and battery power model, drag, wind and ground contact, and a cascaded flight controller. This first part covers **Performance Goal 1 (hover 1 m above ground for 2 minutes)**. The trajectory and controller modules are already general enough for Goals 2 and 3.

```
pip install -r requirements.txt
python scripts/run_goal1_hover.py          # full 2-min runs, ~3 min wall time
python scripts/run_goal1_hover.py --fast   # 20-s window, quick check
python -m pytest -q                        # 16 physics / sign-convention tests
python scripts/animate_hover.py            # optional: results/goal1/takeoff.mp4
```

Outputs land in `results/goal1/`: figures (`*.png`), 10 Hz time series (`*_timeseries.csv`), `metrics.json`, `summary.txt` (requirement pass/fail) and `bom.csv` (mass budget).

## Repository layout

| file | contents |
|---|---|
| `quadsim/params.py` | Bill of materials → mass, inertia tensor, prop / motor / battery models |
| `data/apcsf_10x4.7_static_kt0835.txt` | Measured static C_T, C_P of the APC 10x4.7 SF prop (UIUC Propeller Database) |
| `quadsim/dynamics.py` | Equations of motion, RK4 integrator |
| `quadsim/controller.py` | Position PID → geometric SO(3) attitude → prioritised mixer → rotor-speed loop → motor torque |
| `quadsim/trajectory.py` | Minimum-jerk segments, hover mission (reusable for goals 2–3) |
| `quadsim/environment.py` | Wind (steady + turbulence + 1-cos gust) and sensor noise / bias |
| `quadsim/simulate.py` | 1 kHz plant, 500 Hz controller with zero-order hold, logging |
| `quadsim/analysis.py` | Goal-1 metrics, momentum-theory check, linearised closed-loop eigenvalues |
| `quadsim/plotting.py` | Report figures |
| `tests/test_model.py` | Equilibrium, free fall, torque signs, conservation laws, allocator, stability |

## Conventions

* Inertial frame N: x-East, y-North, **z-Up**. Body frame B: x-forward, y-left, z-up (FLU), origin at the CoM.
* Attitude: Z-Y-X Euler angles (ψ yaw, θ pitch, φ roll), with $R = R_z(\psi)R_y(\theta)R_x(\phi)$ mapping B → N.
* X configuration. Rotor $i$ sits at $\mathbf r_i = (\pm a, \pm a, 0)$ with $a = L/\sqrt2$ and spin sign $s_i$ ($+1$ = CCW seen from above):

| rotor | position | spin |
|---|---|---|
| 1 | front-right $(+a,-a)$ | CCW, $s=+1$ |
| 2 | front-left $(+a,+a)$ | CW, $s=-1$ |
| 3 | back-left $(-a,+a)$ | CCW, $s=+1$ |
| 4 | back-right $(-a,-a)$ | CW, $s=-1$ |

## Equations of motion

State: $\mathbf x = [\mathbf p,\ \mathbf v,\ \boldsymbol\eta,\ \boldsymbol\omega,\ \Omega_{1..4},\ q]$, where $\boldsymbol\eta=[\phi,\theta,\psi]$, $\boldsymbol\omega=[p,q,r]$ is the body angular velocity, $\Omega_i$ the rotor speeds and $q$ the charge drawn from the battery. Input: motor shaft torques $\tau_{m,i}$.

**Rotor aerodynamics** (measured, RPM-dependent coefficients, $n_i=\Omega_i/2\pi$):

$$T_i = C_T(n_i)\,\rho\,n_i^2 D^4, \qquad Q_i = \frac{C_P(n_i)}{2\pi}\,\rho\,n_i^2 D^5$$

**Translation** (Newton, in N):

$$\dot{\mathbf p} = \mathbf v,\qquad m\dot{\mathbf v} = R\begin{bmatrix}0\\0\\\sum_i T_i\end{bmatrix} - mg\,\mathbf e_3 - \tfrac12\rho C_DA\,\lVert\mathbf v-\mathbf v_w\rVert(\mathbf v-\mathbf v_w) + \mathbf F_{ground}$$

**Attitude kinematics:**

$$\dot{\boldsymbol\eta} = W(\phi,\theta)\,\boldsymbol\omega,\qquad W = \begin{bmatrix}1 & \sin\phi\tan\theta & \cos\phi\tan\theta\\ 0 & \cos\phi & -\sin\phi\\ 0 & \sin\phi/\cos\theta & \cos\phi/\cos\theta\end{bmatrix}$$

**Rotation** (Euler, in B):

$$J\dot{\boldsymbol\omega} = \underbrace{\sum_i \mathbf r_i\times T_i\mathbf e_3}_{\text{roll/pitch}} \;-\; \underbrace{\Big(\sum_i s_i\tau_{m,i}\Big)\mathbf e_3}_{\text{motor reaction (yaw)}} \;-\; \boldsymbol\omega\times\big(J\boldsymbol\omega + \mathbf h_r\big), \qquad \mathbf h_r = J_r\Big(\sum_i s_i\Omega_i\Big)\mathbf e_3$$

For the X layout the thrust torque works out to $\tau_x = a(-T_1+T_2+T_3-T_4)$ and $\tau_y = a(-T_1-T_2+T_3+T_4)$.

**Rotors** (this is where ER2 lives, because torque is the only thing the controller sets):

$$J_r\,\dot\Omega_i = \tau_{m,i} - Q_i(\Omega_i)$$

**Battery:** $\dot q = I_{batt}$, where $I_{batt}$ solves $P_{batt} = (V_{oc}(SoC) - I R_{int})\,I$ and $P_{batt} = \sum_i V_{m,i}I_{m,i}/\eta_{ESC} + P_{avionics}$, with $I_{m,i} = \tau_{m,i}/K_t + I_0$ and $V_{m,i} = I_{m,i}R + K_e\Omega_i$.

**Actuator limits:** $-K_tI_{max} \le \tau_{m,i} \le K_t\big(\min(I_{max},\,(V_{bus}-K_e\Omega_i)/R) - I_0\big)$. This is the DC-motor torque–speed line with a current limit. Negative torque means active braking.

### Derivation of the yaw term

Take angular momentum balance for the frame plus the four rotors. The only external torques are thrust moments and the aerodynamic drag on each rotor, $-s_iQ_i\mathbf e_3$:

$$J\dot{\boldsymbol\omega} + \dot{\mathbf h}_r + \boldsymbol\omega\times(J\boldsymbol\omega+\mathbf h_r) = \boldsymbol\tau_T - \sum_i s_iQ_i\mathbf e_3$$

Substituting the rotor equation, $\dot{\mathbf h}_r = \sum_i s_i(\tau_{m,i}-Q_i)\mathbf e_3$, the $Q_i$ terms cancel and only $-\sum_i s_i\tau_{m,i}\mathbf e_3$ is left. In steady state ($\tau_m = Q$) this reduces to the textbook $-\sum_i s_iQ_i$. During rotor transients it also captures the reaction from spinning the rotors up or down.

## Controller

1. **Position PID.** All three closed-loop poles sit at $s=-\omega_n$: $K_d=3\omega_n,\ K_p=3\omega_n^2,\ K_i=\omega_n^3$, with $\omega_n=1.4$ rad/s horizontally and $2$ rad/s vertically. The loop outputs the desired force $\mathbf F_d = m(\ddot{\mathbf p}_d - K_p\mathbf e_p - K_d\mathbf e_v - K_i\!\int\!\mathbf e_p + g\mathbf e_3)$, with tilt limited to 30°.
2. **Attitude.** The desired attitude is $\mathbf b_{3d} = \mathbf F_d/\lVert\mathbf F_d\rVert$ with heading set by $\psi_d$, and the thrust command is $T_c = \mathbf F_d\cdot R\mathbf e_3$.
3. **Geometric attitude control on SO(3)** (Lee, Leok & McClamroch 2010): $\mathbf e_R = \tfrac12(R_d^TR - R^TR_d)^\vee$ and $\boldsymbol\tau_c = -K_R\mathbf e_R - K_\omega\mathbf e_\omega + \boldsymbol\omega\times J\boldsymbol\omega$. The design point is $\omega_n=12$ rad/s, $\zeta=0.9$ for roll and pitch, and $5$ rad/s for yaw. There are no Euler-angle singularities, so the 90° yaw in goal 3 is not a special case.
4. **Prioritised mixer.** The order is thrust > roll/pitch > yaw. Each lower-priority axis is scaled down only as far as the rotor thrust limits require.
5. **Rotor-speed loop:** $\tau_{m,i} = k_Q\Omega_{d,i}^2 + J_rk_\Omega(\Omega_{d,i}-\Omega_i)$ with $k_\Omega = 60$ rad/s. This loop is what produces the motor torque input. It corresponds to an RPM-governed ESC (BLHeli_32 with bidirectional DShot).

The controller only knows the hover-fit constants $k_T$, $k_Q$ and the nominal $m$ and $J$. The plant uses the full measured $C_T(n)$ and $C_P(n)$ curves, so the controller is always working against some model mismatch.

## References

* J. B. Brandt, R. W. Deters, G. K. Ananda, O. D. Dantsker, M. S. Selig, *UIUC Propeller Database*, Vol. 1, APC 10x4.7 SF static data. https://m-selig.ae.illinois.edu/props/propDB.html
* T. Lee, M. Leok, N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)," *IEEE CDC*, 2010.
* J. G. Leishman, *Principles of Helicopter Aerodynamics*, Cambridge UP (momentum theory, figure of merit).

## Performance Goals 2 and 3

### Goal 2 – Circular Flight

Fly in a circle of radius 2 m at an altitude of 1 m
and a tangential speed of 0.5 m/s for 60 seconds.

### Goal 3 – Waypoint Flight

- Launch vertically to an altitude of 1 m.
- Travel 5 m at an average speed of 1 m/s.
- Stop and hover.
- Yaw 90 degrees to the left.
- Travel another 5 m.
- Stop and hover.
- Land vertically with a maximum descent speed of 1 cm/s.

### Running the simulations

```bash
python scripts/run_goal1_hover.py
python scripts/run_goals23.py
```

Run individual performance goals:

```bash
python scripts/run_goals23.py --goal 2
python scripts/run_goals23.py --goal 3
```

### Validation

```bash
python -m pytest -q
python scripts/check_flights.py
```

### Results

Simulation outputs are stored in:

- results/goal1/
- results/goal2/
- results/goal3/

Additional implementation details and modeling assumptions
are documented in GOALS23.md.
