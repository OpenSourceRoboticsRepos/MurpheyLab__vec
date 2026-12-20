# CLAUDE.md

## What this is

Tutorial code for **Volumetric Ergodic Control (VEC)** (Kwon, Sun, Murphey, ICRA 2026,
arXiv 2511.11533). Ergodic control plans trajectories whose time-averaged statistics match a
target distribution; VEC replaces the point state in the Fourier ergodic metric by the
average of the Fourier basis over a sampled *volumetric* state (a tool shape, a LiDAR
footprint). Control is receding-horizon iLQR (LQRax) in JAX.

The repository has no Python package, only three self-contained notebooks in `tutorials/`:

| Notebook | Task | Volumetric state | Stop condition |
| --- | --- | --- | --- |
| `erasing_mpc_samples.ipynb` | erase a 2-D point cloud (default target `lock`) | tool point cloud (default `sword`), double integrator in (x, y, theta) | coverage 1.0, max 500 steps |
| `erasing_mpc_gaussian.ipynb` | erase a 3-component Gaussian mixture | tool `fire` | coverage >= 0.95 |
| `groundserach_mpc.ipynb` | find 3 targets (Gaussian means) | forward solid-state LiDAR fan, 2nd-order diff drive | all targets found |

Data: `tutorials/2d_agent/*.txt` (tool shapes) and `tutorials/2d_target/*.txt` (targets),
1000 points each, in [0, 1]^2. The notebooks download them from raw.githubusercontent.com;
the Docker scripts read the bundled copies instead.

## Architecture (each notebook)

1. Dynamics class subclassing `lqrax.iLQR` (`dyn`), Q/R weights, `jit(..., device=device)`.
2. Fourier basis: `numk = 20` per dimension (400 coefficients), Sobolev weights
   `lamks`, target coefficients `phiks` (from points or a gridded density).
3. `body_to_world` / `lidar_points`: sampled volumetric state, in-bounds weights.
   `fks_x` is the point basis, `fks_x_footprint` the volumetric average.
4. `fourier_metric`: receding-horizon ergodic metric (past running sum `fk_sum_prev` +
   planned horizon of 50 steps, dt 0.05) + boundary barrier. The commented line
   `fk_traj = vmap(fks_x)(x_traj)` gives the point-based baseline.
5. `ilqr_opt`: 30 iLQR iterations with a 20-step line search, executed every MPC step.
6. Task metric: `covered_now` (erasing, 0.005 radius) or `detect_targets` (0.01 radius).
7. Plots and an mp4 video (imageio + ffmpeg).

## Docker (replication)

- `Dockerfile` (root): `python:3.12-slim`, `jax[cuda12]==0.10.0`, `lqrax==0.0.6`, nbconvert.
  Non-root user `vec`. Default command runs `docker/run_tutorials.py`.
- `docker/nbtools.py`: loads a notebook, swaps the URL loads for the bundled files, inserts
  override / timing cells, executes it with nbconvert (upstream files are never modified).
- `docker/run_tutorials.py`: runs the three notebooks and prints `[demo] RESULT: PASS|FAIL`.
- `docker/benchmark.py`: VEC vs point-based baseline on randomized erasing and ground-search
  trials (paper Fig. 4 and Fig. 5, configurable number of trials).
- `VEC_OUT=/path` keeps executed notebooks, videos and `benchmark.json`; otherwise a temp dir.

```bash
docker build -t osrr/murpheylab__vec:demo .
docker run --rm --cpus=3 --gpus all osrr/murpheylab__vec:demo
docker run --rm --cpus=3 --gpus all osrr/murpheylab__vec:demo python3 /opt/vec/docker/benchmark.py --trials 10
# CPU only: replace --gpus all by -e NVIDIA_VISIBLE_DEVICES=void
```

Not in the repository: the aerial-search (12-DOF quadcopter) benchmark, the benchmark
scripts with the paper's 25 randomized trials, and the Franka experiments.
