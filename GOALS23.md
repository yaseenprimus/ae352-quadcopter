# AE352 flight simulations

These additions target yaseenprimus/ae352-quadcopter at 4cea7b7. Extract the add-on into the repository root so that quadsim and scripts merge with their existing folders. All original files are unchanged. Alternatively use the complete project archive on its own.

With Python 3.10+ and NumPy 2.x (needed by the original hover analysis), run from the project root

```sh
python -m pip install -r requirements.txt "numpy>=2"
python -m pytest -q
python scripts/run_goal1_hover.py
python scripts/run_goals23.py
```

Use --goal 2 or --goal 3 to run just one new mission. Add --nominal-only to put a separate nominal run under results/goalN/nominal_only. The default run writes both cases under results/goal2 and results/goal3. Read summary.txt and metrics.json for individual checks. A completed run can include failed checks.

## Model and evaluation

Each case starts independently with a full battery. The original 1 kHz RK4 plant and 500 Hz motor torque controller are used. Case A uses the nominal plant and ideal measurements. Case B uses the Goal 1 mass and inertia perturbations, noisy sensors, wind and turbulence with a three-second gust beginning at 47 s for the circle and 10 s for the waypoint flight. A single deterministic disturbance realization does not establish general robustness. The eigenvalue figure is the original Goal 1 hover baseline only.

Goal 2 starts on the ground at (2, 0). After takeoff and hover, angular speed increases smoothly from 0 to 0.25 rad/s over 8–12 s. The aircraft maintains a fixed yaw. The 60-second window runs from 17 through 77 s. Metrics use actual horizontal velocity, radius about the origin and unwrapped polar angle. The target is 30 m in 2.387 revolutions. The circle uses horizontal and attitude natural frequencies of 1.8 and 18 rad/s respectively.

Goal 3 uses the original gains through the two straight legs. From ground level at the origin, climb during 1–5 s. Fly along +x during 8–13 s, hover, yaw left during 17–21 s, hover, then fly along +y during 24–29 s. Each minimum-jerk leg covers a commanded 5 m in 5 s. Report both net displacement and integrated horizontal speed divided by elapsed time. Hover checks cover 15–17 and 32–34 s. Descent starts at 34 s, reaches 0.5 cm/s after 4 s and targets ground contact at 236 s. An ideal binary gear switch latches the motors off on contact at a controller update. The ground model allows small negative z under spring compression. No states are overwritten. Speed at touchdown uses the last 1 kHz airborne sample. The landing plot stops before the ground reaction. The separate landing CSV retains the ground settling interval.

## Landing control and sensor assumptions

The position controller switches to landing gains at 32 s, two seconds before descent. The proportional gains are 20 per second squared on all three axes, the velocity gains are 9, 9 and 25 per second, and the roll and pitch design frequencies increase from 12 to 25 rad/s. The controller keeps its existing integral state and motor torque allocation. A reset restores the flight gains.

In case B a complementary filter starts during the hover at 29 s. It predicts position and velocity using a simulated gravity-compensated accelerometer and corrects the prediction with the original noisy position and velocity measurements. It also combines gyroscope rates and attitude measurements near level flight. The accelerometer is an additional modeling assumption. The simulator computes the mean inertial acceleration over each 2 ms interval from successive simulated velocities, then adds independent Gaussian noise with a standard deviation of 0.015 m/s^2 per axis and a constant bias of (0.001, -0.001, 0.0005) m/s^2. These illustrative values are not validated sensor specifications. Case A uses ideal measurements. The wind and mass perturbations in case B are unchanged.

For the landing speed check, use the unfiltered simulated state. Take the largest negative vertical velocity magnitude from 34 s up to first contact. Also check the magnitude of all three velocity components together on the last airborne sample. The plotted 1 cm/s line is the assignment limit. No state or speed is clipped to that limit.

## Interpreting checks

The assignment defines the targets and the 1 cm/s landing limit. Proposed numerical tolerances are 5 cm altitude, 10 cm radial, horizontal or leg distance error, 0.05 m/s speed error or hover speed, 0.05 revolutions and 2 degrees yaw error. The reserve floor is 20%. These are evaluation choices. The code applies the strict descent interpretation to the entire airborne descent and checks both vertical and total speed at contact. The standard CSV contains 10 Hz samples and reference columns. Full-rate checks can capture peaks missing from that file.

Use the generated values in the summaries when reporting results. A failed disturbed case should be described separately from nominal performance.

