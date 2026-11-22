// Reduced-dimension linear DSTM with lead-tau process model
//   Z_t = Phi alpha_t + eps_t,         eps_t ~ N(0, sigma2_nu I_m)
//   alpha_{t+tau} = M alpha_t + eta_t, eta_t ~ N(0, Sigma_eta)
// Because Phi has orthonormal columns, the m-dimensional likelihood is
// replaced by an exactly equivalent one in terms of alpha_hat_t = Phi' Z_t
// and ss_perp, the sum of squares of Z outside span(Phi).

data {
  int<lower=1> T;                  // number of training months
  int<lower=1> p;                  // p_alpha, number of EOFs
  int<lower=1> tau;                // forecast lead (months)
  int<lower=1> m;                  // number of ocean grid cells

  array[T] vector[p] alpha_hat;    // Phi' Z_t (centered anomalies)
  real<lower=0> ss_perp;           // sum_t ||(I - Phi Phi') Z_t||^2

  // Hyperparameters
  real<lower=0> m_prior_var;       // vec(M) ~ N(0, m_prior_var * I)
  real<lower=p - 1> d_eta;         // Sigma_eta ~ IW(S_eta * d_eta, d_eta)
  cov_matrix[p] S_eta;
  real<lower=0> nu_shape;          // sigma2_nu ~ IG(nu_shape, nu_scale)
  real<lower=0> nu_scale;
}

transformed data {
  if (T <= tau) reject("T must be greater than tau");
  matrix[p, p] Sigma_eta_scale = S_eta * d_eta;
  real m_prior_sd = sqrt(m_prior_var);
}

parameters {
  matrix[p, p] M;
  cov_matrix[p] Sigma_eta;
  real<lower=0> sigma2_nu;
  array[T - tau] vector[p] alpha_free;   // alpha_{tau+1}, ..., alpha_T
}

transformed parameters {
  // alpha_1, ..., alpha_tau are fixed at Phi' Z_t
  array[T] vector[p] alpha;
  for (t in 1:tau) alpha[t] = alpha_hat[t];
  for (t in (tau + 1):T) alpha[t] = alpha_free[t - tau];
}

model {
  // Priors
  to_vector(M) ~ normal(0, m_prior_sd);
  Sigma_eta ~ inv_wishart(d_eta, Sigma_eta_scale);
  sigma2_nu ~ inv_gamma(nu_shape, nu_scale);

  // Process model
  {
    matrix[p, p] L = cholesky_decompose(Sigma_eta);
    for (t in (tau + 1):T)
      alpha[t] ~ multi_normal_cholesky(M * alpha[t - tau], L);
  }

  // Data model (projected form). Terms with t <= tau have alpha = alpha_hat,
  // so they contribute nothing to the projected sum of squares.
  {
    real ss_proj = 0;
    for (t in (tau + 1):T)
      ss_proj += dot_self(alpha_hat[t] - alpha[t]);
    target += -0.5 * m * T * log(sigma2_nu)
              - 0.5 * (ss_proj + ss_perp) / sigma2_nu;
  }
}