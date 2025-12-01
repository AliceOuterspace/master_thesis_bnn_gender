import io
import contextlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import norm

import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule, PyroSample
from pyro.infer import MCMC, NUTS, Predictive

pyro.set_rng_seed(42)


class PyroBNN(PyroModule):
    def __init__(self, in_dim, out_dim=1, hid_dim=128):
        super().__init__()
        self.activation = nn.Tanh()

        self.fc1 = PyroModule[nn.Linear](in_dim, hid_dim)
        self.fc1.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([hid_dim, in_dim]).to_event(2)
        )
        self.fc1.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([hid_dim]).to_event(1)
        )

        self.fc2 = PyroModule[nn.Linear](hid_dim, hid_dim // 2)
        self.fc2.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([hid_dim // 2, hid_dim]).to_event(2)
        )
        self.fc2.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([hid_dim // 2]).to_event(1)
        )

        self.fc3 = PyroModule[nn.Linear](hid_dim // 2, out_dim)
        self.fc3.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([out_dim, hid_dim // 2]).to_event(2)
        )
        self.fc3.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([out_dim]).to_event(1)
        )

    def forward(self, x, y=None):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        mu = self.fc3(x).squeeze(-1)

        sigma = pyro.sample("sigma", dist.Uniform(0.0, 0.5))
        with pyro.plate("data", x.shape[0]):
            obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
        return mu


def visualize_bnn_actual_vs_predicted(y_true, y_mean_pred, r2_score_value):
    print("\n--- Visualizing BNN Actual vs. Predicted Scores ---")

    y_true = np.asarray(y_true).flatten()
    y_mean_pred = np.asarray(y_mean_pred).flatten()

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=y_true,
        y=y_mean_pred,
        alpha=0.7,
        s=20,
        color="#9b59b6",
    )

    min_val, max_val = 0, 100
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        linewidth=2,
        color="#b03a2e",
        label="Perfect Prediction",
    )

    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.xticks(np.arange(0, 101, 10))
    plt.yticks(np.arange(0, 101, 10))

    plt.text(
        5,
        93,
        fr"$R^2 = {r2_score_value:.3f}$",
        fontsize=14,
        bbox=dict(
            boxstyle="round",
            edgecolor="black",
            facecolor="white",
            alpha=0.9,
        ),
    )

    plt.title(
        "Bayesian Neural Network: Predicted vs. Actual TGRSI (Test Set)",
        fontsize=16,
        pad=15,
    )
    plt.xlabel("Actual TGRSI Score", fontsize=14)
    plt.ylabel("Predicted TGRSI Score", fontsize=14)

    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("fig_actual_vs_pred.png", dpi=300, bbox_inches="tight")
    plt.show()


def visualize_bnn_prediction_intervals(
    y_true,
    y_mean_pred,
    lower_bound,
    upper_bound,
    r2_score_value,
    confidence_level=0.90,
):
    print(
        f"\n--- Visualizing BNN Predictions with {confidence_level*100:.0f}% Confidence Intervals ---"
    )

    y_true = np.asarray(y_true).flatten()
    y_mean_pred = np.asarray(y_mean_pred).flatten()
    lower_bound = np.asarray(lower_bound).flatten()
    upper_bound = np.asarray(upper_bound).flatten()

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 7))

    y_error = np.vstack(
        [y_mean_pred - lower_bound, upper_bound - y_mean_pred]
    )

    plt.errorbar(
        x=y_true,
        y=y_mean_pred,
        yerr=y_error,
        fmt="o",
        capsize=3,
        color="#c2ce14",
        alpha=0.6,
        markersize=4,
        label=f"Predicted Mean ± {confidence_level*100:.0f}% Interval",
    )

    min_val, max_val = 0, 100
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        linewidth=2,
        color="#b03a2e",
        label="Perfect Prediction (y=x)",
    )

    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.xticks(np.arange(0, 101, 10))
    plt.yticks(np.arange(0, 101, 10))

    plt.text(
        5,
        93,
        fr"$R^2 = {r2_score_value:.3f}$",
        fontsize=14,
        bbox=dict(
            boxstyle="round",
            edgecolor="black",
            facecolor="white",
            alpha=0.9,
        ),
    )

    plt.title(
        "BNN Prediction Intervals (90%) vs. Actual Score (Test Set)",
        fontsize=16,
        pad=15,
    )
    plt.xlabel("Actual TGRSI Score", fontsize=14)
    plt.ylabel("Predicted TGRSI Score with Uncertainty", fontsize=14)

    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("fig_intervals.png", dpi=300, bbox_inches="tight")
    plt.show()


# --- Helper for calibration plot ---
def calculate_picp(y_true, y_pred_mean, y_pred_std, confidence_level=0.90):
    """
    Calculate PICP (%) for given predictions and standard deviations.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred_mean = np.asarray(y_pred_mean).flatten()
    y_pred_std = np.asarray(y_pred_std).flatten()

    alpha = 1 - confidence_level
    z_score = norm.ppf(1 - alpha / 2)

    lower = y_pred_mean - z_score * y_pred_std
    upper = y_pred_mean + z_score * y_pred_std

    is_covered = (y_true >= lower) & (y_true <= upper)
    return np.mean(is_covered) * 100.0


def plot_calibration(
    y_true,
    y_pred_mean,
    y_pred_std,
    n_bins=10,
    confidence_level=0.90,
):
    """
    Creates a reliability diagram to evaluate uncertainty calibration.
    Bins points by their predicted std dev and computes coverage per bin.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred_mean = np.asarray(y_pred_mean).flatten()
    y_pred_std = np.asarray(y_pred_std).flatten()

    alpha = 1 - confidence_level
    z_score = norm.ppf(1 - alpha / 2)
    interval_widths = 2 * z_score * y_pred_std  # not strictly needed but kept for reference

    # Bin by predicted std dev (uncertainty)
    bin_edges = np.percentile(y_pred_std, np.linspace(0, 100, n_bins + 1))
    bin_indices = np.digitize(y_pred_std, bin_edges, right=True)

    observed_picp_per_bin = []
    avg_uncertainty_per_bin = []

    for i in range(1, n_bins + 1):
        in_bin = (bin_indices == i)
        if np.sum(in_bin) > 0:
            picp_in_bin = calculate_picp(
                y_true[in_bin],
                y_pred_mean[in_bin],
                y_pred_std[in_bin],
                confidence_level,
            )
            observed_picp_per_bin.append(picp_in_bin / 100.0)  # proportion
            avg_uncertainty_per_bin.append(np.mean(y_pred_std[in_bin]))

    plt.figure(figsize=(8, 8))
    if len(avg_uncertainty_per_bin) > 0:
        plt.plot(
            [0, np.max(avg_uncertainty_per_bin)],
            [confidence_level, confidence_level],
            "k--",
            label="Perfect Calibration",
        )
        plt.plot(
            avg_uncertainty_per_bin,
            observed_picp_per_bin,
            "o-",
            label="BNN Calibration",
        )

    plt.xlabel("Average Prediction Uncertainty (std dev) in Bin")
    plt.ylabel("Observed Coverage (PICP) in Bin")
    plt.title(f"Calibration Plot ({confidence_level*100:.0f}% Prediction Interval)")
    plt.legend()
    plt.grid(True)
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig("fig_calibration.png", dpi=300, bbox_inches="tight")
    plt.show()


def main():
    # 1. DATA LOADING & SCALING
    print("--- Step 1: Loading & Scaling Data ---")

    df_train = pd.read_csv("final_train_data.csv")
    df_test = pd.read_csv("final_test_data.csv")

    target_col = "TGRSI_Target"

    X_train = df_train.drop(columns=[target_col]).values
    y_train = df_train[target_col].values

    X_test = df_test.drop(columns=[target_col]).values
    y_test = df_test[target_col].values

    y_train_scaled = y_train / 100.0
    y_test_scaled = y_test / 100.0  # not strictly needed but kept

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    print(f"   Train Features Shape: {X_train_t.shape}")
    print(f"   Train Target Shape:   {y_train_t.shape}")

    # 2. MCMC (4 CHAINS)
    print("\n--- Step 2: Running MCMC Sampling (4 chains) ---")
    pyro.clear_param_store()

    input_dim = X_train_t.shape[1]
    model = PyroBNN(in_dim=input_dim, hid_dim=128)

    kernel = NUTS(model, jit_compile=True)
    mcmc = MCMC(
        kernel,
        num_samples=500,
        warmup_steps=200,
        num_chains=4,
    )

    mcmc.run(X_train_t, y_train_t)
    print("   Sampling Complete.")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mcmc.summary()
    mcmc_summary_str = buf.getvalue()
    print(mcmc_summary_str)

    # 3. PREDICTIONS
    print("\n--- Step 3: Generating Predictions ---")

    posterior_samples = mcmc.get_samples(group_by_chain=False)
    predictive = Predictive(model, posterior_samples)
    preds = predictive(X_test_t)

    y_pred_scaled = preds["obs"].detach().numpy()
    y_pred_final = y_pred_scaled * 100.0

    predictions_mean = y_pred_final.mean(axis=0)
    predictions_std = y_pred_final.std(axis=0)

    # 4. METRICS
    print("\n--- Step 4: Final Metrics ---")
    final_rmse = np.sqrt(mean_squared_error(y_test, predictions_mean))
    final_mae = mean_absolute_error(y_test, predictions_mean)
    final_r2 = r2_score(y_test, predictions_mean)

    confidence_level = 0.90
    alpha = 1 - confidence_level
    z_score = norm.ppf(1 - alpha / 2)

    lower = predictions_mean - z_score * predictions_std
    upper = predictions_mean + z_score * predictions_std

    is_covered = (y_test >= lower) & (y_test <= upper)
    picp = np.mean(is_covered)

    print(f"   RMSE: {final_rmse:.4f}")
    print(f"   MAE:  {final_mae:.4f}")
    print(f"   R²:   {final_r2:.4f}")
    print(f"   PICP (90%): {picp*100:.2f}%")

    # 5. SAVE TEXT RESULTS
    results_txt = []
    results_txt.append("=== MCMC SUMMARY ===\n")
    results_txt.append(mcmc_summary_str)
    results_txt.append("\n=== METRICS ===\n")
    results_txt.append(f"RMSE: {final_rmse:.4f}\n")
    results_txt.append(f"MAE:  {final_mae:.4f}\n")
    results_txt.append(f"R^2:  {final_r2:.4f}\n")
    results_txt.append(f"PICP_90: {picp*100:.2f}%\n")

    with open("bnn_results.txt", "w") as f:
        f.writelines(results_txt)

    print('   Results written to "bnn_results.txt".')

    # 6. ORIGINAL UNCERTAINTY FIGURE (quadratic regplot)
    print("\n--- Step 5: Visualizing Uncertainty (Quadratic) ---")
    interval_widths = 2 * z_score * predictions_std
    df_viz = pd.DataFrame({"Pred": predictions_mean, "Width": interval_widths})
    df_viz = df_viz[df_viz["Width"] < 150]

    plt.figure(figsize=(10, 7))
    sns.set_theme(style="whitegrid")
    sns.regplot(
        x="Pred",
        y="Width",
        data=df_viz,
        scatter_kws={"alpha": 0.2, "color": "#2980b9", "s": 20},
        line_kws={"color": "#c0392b", "linestyle": "--", "linewidth": 2},
        order=2,
    )

    plt.title("BNN Diagnostics: Prediction vs. Uncertainty Interval Width", fontsize=15)
    plt.xlabel("Predicted TGRSI Score (0-100)", fontsize=12)
    plt.ylabel("Width of 90% Prediction Interval", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig_uncertainty.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 7. NEW VISUALIZATION: LOWESS interval width vs predicted TGRSI
    print("\n--- Step 6: LOWESS Plot of Interval Width vs Predicted TGRSI ---")
    plot_df = pd.DataFrame(
        {
            "predicted_tgrsi": predictions_mean,
            "interval_width": interval_widths,
        }
    )

    plt.figure(figsize=(10, 7))
    sns.set_style("whitegrid")
    sns.regplot(
        x="predicted_tgrsi",
        y="interval_width",
        data=plot_df,
        scatter_kws={"alpha": 0.3, "color": "blue"},
        line_kws={"color": "red", "linestyle": "--"},
        lowess=True,
    )

    plt.title("Prediction Interval Width vs. Predicted TGRSI Score", fontsize=16)
    plt.xlabel("Predicted TGRSI Score", fontsize=12)
    plt.ylabel("Width of 90% Prediction Interval", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("fig_width_lowess.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 8. OTHER DIAGNOSTIC PLOTS
    visualize_bnn_actual_vs_predicted(y_test, predictions_mean, final_r2)
    visualize_bnn_prediction_intervals(
        y_test, predictions_mean, lower, upper, final_r2, confidence_level=confidence_level
    )

    # 9. NEW CALIBRATION PLOT
    print("\n--- Step 7: Calibration Plot ---")
    plot_calibration(
        y_test,
        predictions_mean,
        predictions_std,
        n_bins=10,
        confidence_level=confidence_level,
    )


if __name__ == "__main__":
    main()
