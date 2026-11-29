import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import imageio_ffmpeg

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

np.random.seed(42)
N_PARTICLES = 3
N_STEPS = 601
DT = 0.05
BOX_LIMIT = 5.0
STEP_SKIP = 1
TARGET_SECONDS = 600.0
OUTPUT_FPS = 15
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, "brownian_closed_box_10min.mp4")

def simulate_brownian_in_box(n_particles, n_steps, dt, L):
    positions = np.zeros((n_steps, n_particles, 3), dtype=np.float64)
    sigma = np.sqrt(dt)
    steps = np.random.normal(loc=0.0, scale=sigma, size=(n_steps - 1, n_particles, 3))

    for t in range(1, n_steps):
        new_pos = positions[t - 1] + steps[t - 1]
        while np.any((new_pos > L) | (new_pos < -L)):
            new_pos = np.where(new_pos > L, 2 * L - new_pos, new_pos)
            new_pos = np.where(new_pos < -L, -2 * L - new_pos, new_pos)
        positions[t] = new_pos

    return positions

positions = simulate_brownian_in_box(N_PARTICLES, N_STEPS, DT, BOX_LIMIT)
assert np.all((positions >= -BOX_LIMIT) & (positions <= BOX_LIMIT))

fig = plt.figure(figsize=(10, 6), facecolor="white")
gs = GridSpec(3, 2, figure=fig, width_ratios=[2.3, 1], hspace=0.45, wspace=0.15)

ax3d = fig.add_subplot(gs[:, 0], projection="3d")
ax3d.set_xlim(-BOX_LIMIT, BOX_LIMIT)
ax3d.set_ylim(-BOX_LIMIT, BOX_LIMIT)
ax3d.set_zlim(-BOX_LIMIT, BOX_LIMIT)
ax3d.set_xlabel("x", fontsize=11, labelpad=4)
ax3d.set_ylabel("y", fontsize=11, labelpad=4)
ax3d.set_zlabel("z", fontsize=11, labelpad=4)
ax3d.set_xticks([-BOX_LIMIT, 0, BOX_LIMIT])
ax3d.set_yticks([-BOX_LIMIT, 0, BOX_LIMIT])
ax3d.set_zticks([-BOX_LIMIT, 0, BOX_LIMIT])
ax3d.tick_params(labelsize=8)
ax3d.set_box_aspect([1, 1, 1])

ax_xy = fig.add_subplot(gs[0, 1])
ax_yz = fig.add_subplot(gs[1, 1])
ax_xz = fig.add_subplot(gs[2, 1])

for ax_2d, title in [(ax_xy, "xy"), (ax_yz, "yz"), (ax_xz, "xz")]:
    ax_2d.set_xlim(-BOX_LIMIT, BOX_LIMIT)
    ax_2d.set_ylim(-BOX_LIMIT, BOX_LIMIT)
    ax_2d.set_xticks([-BOX_LIMIT, 0, BOX_LIMIT])
    ax_2d.set_yticks([-BOX_LIMIT, 0, BOX_LIMIT])
    ax_2d.set_xticks(np.arange(-BOX_LIMIT, BOX_LIMIT + 0.1, 2.5), minor=True)
    ax_2d.set_yticks(np.arange(-BOX_LIMIT, BOX_LIMIT + 0.1, 2.5), minor=True)
    ax_2d.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.7)
    ax_2d.set_aspect("equal", adjustable="box")
    ax_2d.set_title(title, fontsize=11, pad=4)

cmaps = ["Blues", "Reds", "Greens"]
dot_colors = ["#08306b", "#99000d", "#00441b"]
label_positions = [
    (0.03, 0.93),
    (0.03, 0.04),
    (0.55, 0.04),
]

coord_texts = []
for i in range(N_PARTICLES):
    lx, ly = label_positions[i]
    ax3d.text2D(lx, ly, "●", transform=ax3d.transAxes,
                color=dot_colors[i], fontsize=13, va="center")
    txt = ax3d.text2D(lx + 0.045, ly, "(0.00, 0.00, 0.00)", transform=ax3d.transAxes,
                      color="black", fontsize=11, va="center")
    coord_texts.append(txt)

frame_indices = np.arange(1, N_STEPS, STEP_SKIP)
input_fps = len(frame_indices) / TARGET_SECONDS
dynamic_artists = []

def update(frame_idx):
    step = frame_indices[frame_idx]
    for artist in dynamic_artists:
        artist.remove()
    dynamic_artists.clear()

    color_vals = np.linspace(0.15, 1.0, step + 1)

    for i in range(N_PARTICLES):
        x = positions[:step + 1, i, 0]
        y = positions[:step + 1, i, 1]
        z = positions[:step + 1, i, 2]

        sc3d = ax3d.scatter(
            x, y, z, c=color_vals, cmap=cmaps[i],
            vmin=0.0, vmax=1.0, s=20, depthshade=False
        )
        sc_xy = ax_xy.scatter(x, y, c=color_vals, cmap=cmaps[i], vmin=0.0, vmax=1.0, s=10)
        sc_yz = ax_yz.scatter(y, z, c=color_vals, cmap=cmaps[i], vmin=0.0, vmax=1.0, s=10)
        sc_xz = ax_xz.scatter(x, z, c=color_vals, cmap=cmaps[i], vmin=0.0, vmax=1.0, s=10)

        dynamic_artists.extend([sc3d, sc_xy, sc_yz, sc_xz])
        coord_texts[i].set_text(f"({x[-1]:.2f}, {y[-1]:.2f}, {z[-1]:.2f})")

    return dynamic_artists + coord_texts

t_start = time.time()

def on_progress(current_frame, total_frames):
    if (current_frame + 1) % 50 == 0 or (current_frame + 1) == total_frames:
        elapsed = time.time() - t_start
        pct = ((current_frame + 1) / total_frames) * 100.0
        print(f"Tien do: {current_frame + 1}/{total_frames} ({pct:.1f}%) - Da chay: {elapsed:.1f}s")

ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(frame_indices),
    interval=1000.0 / input_fps,
    blit=False
)

print(f"Dang xuat video cham dai {TARGET_SECONDS / 60:.1f} phut ({len(frame_indices)} frames)...")
writer = animation.FFMpegWriter(
    fps=input_fps,
    codec="libx264",
    bitrate=1200,
    extra_args=["-r", str(OUTPUT_FPS), "-pix_fmt", "yuv420p", "-preset", "ultrafast"],
    metadata=dict(artist="Brownian Motion")
)
ani.save(OUTPUT_FILE, writer=writer, dpi=120, progress_callback=on_progress)
plt.close(fig)
print(f"Hoan tat! File luu tai: {OUTPUT_FILE}")