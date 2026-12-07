# Project 2: Sampler Comparison - Report

## Task A: DDIM Implementation
We implemented the DDIM update rule in `samplers/ddim.py`. 
The derivation follows the non-Markovian forward process, where the model estimates \(x_0\) at each step and uses it to jump to a previous timestep. 
The implementation passed the self-test successfully.

## Task B: FID-NFE Evaluation
*Note: This task was skipped because the hardware available (CPU only) makes FID calculation over 5000 CIFAR-10 samples unfeasible within a reasonable timeframe, and we trained on MNIST (1-channel) instead of CIFAR-10.*

## Task C: Trajectory Comparison
We ran `visualize_trajectories.py` comparing DDPM and DDIM over 50 steps using our trained MNIST checkpoint. 
- **Observation:** Both samplers start from pure noise. However, DDIM (deterministic) converges faster and takes larger strides in the pixel space compared to DDPM, which adds random noise at each step. 
*(Insert image `runs/trajectory_compare.png` here)*

## Self-Assessment Questions

**1. Determinism:**
DDIM is deterministic because, when \(\eta=0\), the stochastic term \(\sigma_t z\) in the update equation becomes zero. The update equation becomes a pure deterministic function of \(x_t\) and the predicted noise. Given the same initial noise \(x_T\), DDIM will always produce the exact same output.

**2. Timesteps:**
The choice of timesteps depends on the noise schedule (linear vs. cosine). Cosine schedule allocates more steps to the middle of the diffusion process, so the timestep sequence for DDIM should be chosen accordingly (e.g., using a quadratic strategy) rather than a simple linear skipping.

**3. Interpolation:**
By interpolating \(\sigma_t\) between \(\eta=0\) (DDIM) and \(\eta=1\) (DDPM), we control the amount of stochasticity. At small step counts (e.g., 10-20), DDIM (\(\eta=0\)) generally yields better quality because adding noise at every jump can destroy the image structure when steps are large.

**4. Degeneration to DDPM:**
When \(\sigma_t^2 = \tilde{\beta}_t\) (the posterior variance), the DDIM update equation mathematically simplifies to the DDPM reverse process. This shows that DDPM is just a special case of DDIM with a specific choice of variance and Markovian steps.