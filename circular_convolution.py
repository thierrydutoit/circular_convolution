import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Linear vs. circular convolution", layout="centered")

st.title("Linear vs circular convolution")
st.markdown("How does linear and circular convolutions differ? Try it by yourself.")

# ============================================================
# Fixed signals
# ============================================================
N = 12
k_base = np.arange(N)

x = np.linspace(1.0, 0.0, N)                   # ramp from 0 to 1
h = np.concatenate((np.ones(7), np.zeros(5)))  # 7 ones followed by 5 zeros

# ============================================================
# Helper functions
# ============================================================
def stem(ax, n, y, color, label=None, marker_size=5, line_width=1.8):
    markerline, stemlines, baseline = ax.stem(
        n, y, linefmt="-", markerfmt="o", basefmt=" "
    )
    plt.setp(markerline, color=color, markersize=marker_size)
    plt.setp(stemlines, color=color, linewidth=line_width)
    if label is not None:
        markerline.set_label(label)
    return markerline, stemlines, baseline


def circular_convolution(x, h):
    N = len(x)
    y = np.zeros(N)
    for n in range(N):
        for k in range(N):
            y[n] += x[k] * h[(n - k) % N]
    return y


def h_linear_as_function_of_k(n0, h, k_axis):
    """
    Return h[n0-k] as a function of k over the provided axis.
    This explicitly shows the reversed-and-shifted sequence used
    in linear convolution.
    """
    out = np.zeros_like(k_axis, dtype=float)
    for i, k in enumerate(k_axis):
        idx = n0 - k
        if 0 <= idx < len(h):
            out[i] = h[idx]
    return out


def h_circular_as_function_of_k(n0, h, N):
    return np.array([h[(n0 - k) % N] for k in range(N)], dtype=float)


def plot_circle_overlay(n, ax, x_vals, h_vals, title, title_color="black"):
    N = len(x_vals)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, N, endpoint=False)

    max_abs = max(1.0, np.max(np.abs(np.concatenate([x_vals, h_vals]))))
    scale = 0.65 / max_abs
    base_radius = 1.0

    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), "--", color="0.82", linewidth=1)

    delta = 0.02
    angles_x = angles - delta
    angles_h = angles + delta

    ax.plot(0, 0, "ko", markersize=3)

    for k, ang in enumerate(angles):
        ax.plot([0, np.cos(ang)], [0, np.sin(ang)], color="0.92", linewidth=0.8)
        ax.text(
            1.18 * np.cos(ang),
            1.18 * np.sin(ang),
            f"{k}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    for val, ang in zip(x_vals, angles_x):
        r = base_radius + scale * val
        x0, y0 = base_radius * np.cos(ang), base_radius * np.sin(ang)
        x1, y1 = r * np.cos(ang), r * np.sin(ang)
        ax.plot([x0, x1], [y0, y1], color="tab:blue", linewidth=2)
        ax.plot(x1, y1, "o", color="tab:blue", markersize=6)

    for val, ang in zip(h_vals, angles_h):
        r = base_radius + scale * val
        x0, y0 = base_radius * np.cos(ang), base_radius * np.sin(ang)
        x1, y1 = r * np.cos(ang), r * np.sin(ang)
        ax.plot([x0, x1], [y0, y1], color="tab:orange", linewidth=2)
        ax.plot(x1, y1, "o", color="tab:orange", markersize=6)

    ax.plot([], [], "o-", color="tab:blue", label="x[k]")
    ax.plot([], [], "o-", color="tab:orange", label=f"h[({n}-k) mod 12]")   

    ax.set_title(title, color=title_color)
    ax.set_aspect("equal")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.axis("off")
    ax.legend(loc="upper right")


# ============================================================
# Convolutions
# ============================================================
y_linear = np.convolve(x, h, mode="full")   # length 23
y_circular = circular_convolution(x, h)     # length 12

# Periodic extension of circular convolution for display over 0..22
n_display = np.arange(23)
y_circular_extended = np.array([y_circular[n % N] for n in n_display])

# ============================================================
# Top plot: original input signals
# ============================================================
fig0, ax0 = plt.subplots(figsize=(8, 2.2))
ax0.plot(k_base, x, "o-", color="tab:blue", linewidth=2, markersize=5, label="x[n]")
ax0.plot(k_base, h, "o-", color="tab:orange", linewidth=2, markersize=5, label="h[n]")
ax0.set_title("Input sequences")
ax0.set_xlabel("n")
ax0.set_ylabel("Amplitude")
ax0.set_xticks(np.arange(N))
ax0.grid(True, alpha=0.3)
ax0.legend(loc="best")
fig0.tight_layout()
st.pyplot(fig0)

# ============================================================
# Slider below first plot
# ============================================================
n0 = st.slider("Selected output index n", 0, 22, 0, 1)

# Data for current selected n
k_linear_view = np.arange(-20, 21)
x_linear_view = np.array([x[k] if 0 <= k < N else 0.0 for k in k_linear_view])
h_linear_view = h_linear_as_function_of_k(n0, h, k_linear_view)
h_circular_view = h_circular_as_function_of_k(n0, h, N)

# ============================================================
# Middle row: 2 panes always visible
# ============================================================
col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots(figsize=(6.2, 6.2))
    stem(ax1, k_linear_view, x_linear_view, color="tab:blue", label="x[k]")
    stem(ax1, k_linear_view, h_linear_view, color="tab:orange", label=f"h[{n0}-k]")
    ax1.set_title(f"Linear convolution: x[k] and h[{n0}-k]", color="tab:green")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Amplitude")
    ax1.set_xlim(-20, 20)
    ax1.set_xticks(np.arange(-20, 21, 5))
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")
    fig1.tight_layout()
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(6.2, 6.2))
    plot_circle_overlay(
        n0,
        ax2,
        x,
        h_circular_view,
        title=f"Circular convolution: x[k] and h[({n0}-k) mod 12]",
        title_color="tab:red",
    )
    fig2.tight_layout()
    st.pyplot(fig2)

# ============================================================
# Bottom plot: linear and circular convolutions
# ============================================================
fig3, ax3 = plt.subplots(figsize=(8, 2.4))
ax3.plot(
    np.arange(len(y_linear)),
    y_linear,
    "o-",
    color="tab:green",
    linewidth=2,
    markersize=4.5,
    label="linear convolution",
)
ax3.plot(
    n_display,
    y_circular_extended,
    "o-",
    color="tab:red",
    linewidth=2,
    markersize=4.5,
    label="circular convolution",
)

# Highlight selected n
ax3.axvline(n0, color="0.4", linestyle="--", linewidth=1)
ax3.plot(n0, y_linear[n0], "o", color="tab:green", markersize=9)
ax3.plot(n0, y_circular_extended[n0], "o", color="tab:red", markersize=9)

ax3.set_title("Linear and circular convolution outputs")
ax3.set_xlabel("n")
ax3.set_ylabel("Output value")
ax3.set_xlim(0, 22)
ax3.set_xticks(np.arange(23))
ax3.grid(True, alpha=0.3)
ax3.legend(loc="best")
fig3.tight_layout()
st.pyplot(fig3)

with st.expander("Comments"):
    st.markdown(
        r"""
For **linear convolution**, the signal used at index $n$ is:

$$
h[n-k]
$$

This is a **reversed** version of $h$, shifted by $n$.
The output is

$$
y_{\mathrm{lin}}[n] = \sum_k x[k]\,h[n-k]
$$

For **circular convolution** of length $12$, the signal used is

$$
h[(n-k)\bmod 12]
$$

and the output is

$$
y_{\mathrm{circ}}[n] = \sum_{k=0}^{11} x[k]\,h[(n-k)\bmod 12]
$$

In circular convolution, the index wraps around modulo 12, which is why the circular pane
shows the orange sequence arranged around the same circle as $x[k]$.

"""
    )