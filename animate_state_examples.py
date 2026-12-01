"""
Build-up Animation of the Example Tracks
----------------------------------------
MP4 (1920 x 1080, H.264) for social media: the three zoomed regions of the
multi-zoom figure (1 Immobile, 2 Multimers, 3 Monomers) play the raw movie
around each representative molecule while its trajectory is drawn frame by
frame. Once the tracks are complete, each population's name, diffusion
coefficient and track length fade in above its panel and are held for a few
seconds before the clip fades out.

The tracks are picked exactly as in overlay_trajectories_multizoom.py
(examples=True; length-matched by default, 24 localizations), so the video
matches the published figure. All three panels are aligned on their first
localization and play in sync, slowed down `slowdown` times.

Needs an ffmpeg binary: on PATH, given with --ffmpeg, or from the
imageio-ffmpeg package.
"""

import os
import argparse
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401  used as matplotlib.patheffects
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from matplotlib.animation import FFMpegWriter
from PIL import Image

from common import (CATEGORIES, STATE_COLORS, PIXEL_SIZE_UM, FRAME_INTERVAL_S, LOC_ERROR_UM,
                    MIN_LENGTH, load_tracks, add_scale_bar)
from saspt_classify import classify_trajectories
from plot_state_examples import pick_examples, common_half_size

W_PX, H_PX, DPI = 1920, 1080, 100
PANEL_PX, GAP_PX = 580, 40
PANEL_BOTTOM_PX = 240          # panels span 240-820 px from the bottom; header above, timer below


def find_ffmpeg(path=None):
    if path:
        return path
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("No ffmpeg found: install it, pass --ffmpeg, or pip install imageio-ffmpeg")


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build_timeline(lead, last_rel, tail, fps, slowdown, fade_in_s, pause_s, reveal_s, hold_s, fade_out_s):
    """Per video frame: (movie time tau in frames since first localization,
    info-reveal alpha, black-overlay alpha)."""
    steps = []
    for i in range(int(round(fade_in_s * fps))):
        steps.append((-lead, 0.0, 1.0 - smoothstep(i / (fade_in_s * fps))))
    movie_fps = 1.0 / (FRAME_INTERVAL_S * slowdown)       # movie frames per second of video
    end = last_rel + tail + 1
    for tau in np.arange(-lead, end, movie_fps / fps):
        steps.append((tau, 0.0, 0.0))
    tau_end = end - 1e-6
    steps += [(tau_end, 0.0, 0.0)] * int(round(pause_s * fps))
    n = int(round(reveal_s * fps))
    steps += [(tau_end, smoothstep((i + 1) / n), 0.0) for i in range(n)]
    steps += [(tau_end, 1.0, 0.0)] * int(round(hold_s * fps))
    n = int(round(fade_out_s * fps))
    steps += [(tau_end, 1.0, smoothstep((i + 1) / n)) for i in range(n)]
    return steps


def animate_state_examples(
    tif_path: str,
    csv_path: str,
    saspt_csv: str,
    output_path: str = "spt_state_examples_buildup.mp4",
    traj_ids: list = None,       # [immobile, multimers, monomers]; picked as in the figure if None
    match_length: int = 24,      # None = the non-matched multi-zoom examples
    span_tol: int = 3,
    slowdown: float = 5.0,       # playback this many times slower than real time
    lead_frames: int = 4,        # movie frames shown before the first localization
    tail_frames: int = 4,        # ... and after the last one
    fps: int = 30,
    fade_in_s: float = 0.6,
    pause_s: float = 0.4,
    reveal_s: float = 0.8,
    hold_s: float = 4.0,
    fade_out_s: float = 0.8,
    title: str = "Single-particle tracking of EGFR",
    caption: str = None,
    pixel_size_um: float = PIXEL_SIZE_UM,
    loc_error_um: float = LOC_ERROR_UM,
    ffmpeg: str = None,
    crf: int = 16,
):
    img = Image.open(tif_path)
    width, height = img.size

    df = load_tracks(csv_path, MIN_LENGTH)
    states = classify_trajectories(df, saspt_csv, pixel_size_um=pixel_size_um, loc_error_um=loc_error_um)
    df = df[df['trajectory'].isin(states.index)].sort_values(['trajectory', 'frame'])
    if traj_ids is None:
        traj_ids = pick_examples(df, states, np.random.default_rng(0), 15, 40, 0.9, width, height,
                                 img=img, min_blink_snr=5.0, selection='representative',
                                 target_length=match_length, length_tol=0,
                                 span_tol=span_tol if match_length else None)
    tracks = [df[df['trajectory'] == t].sort_values('frame') for t in traj_ids]
    half = common_half_size(tracks)

    panels = []
    for tid, tr in zip(traj_ids, tracks):
        cat = int(states.at[tid, 'category'])
        xy = tr[['x', 'y']].values
        f0 = int(tr['frame'].values[0])
        rel = tr['frame'].values.astype(int) - f0
        xs, ys = int(round(xy[0, 0])), int(round(xy[0, 1]))
        cx0, cx1 = max(0, xs - half - 2), min(width, xs + half + 3)
        cy0, cy1 = max(0, ys - half - 2), min(height, ys + half + 3)
        crops = {}
        for k in range(-lead_frames, rel[-1] + tail_frames + 1):
            page = f0 + k - 1                      # CSV frames are 1-based
            if 0 <= page < img.n_frames:
                img.seek(page)
                crops[k] = np.array(img, dtype=np.float32)[cy0:cy1, cx0:cx1]
        # Fixed contrast per panel (no flicker): floor from the whole clip,
        # top from the first blink so it reads white, as in the figure
        stack = np.stack(list(crops.values()))
        c0 = crops[0]
        vmin = np.percentile(stack, 1)
        vmax = c0[ys - cy0 - 1:ys - cy0 + 2, xs - cx0 - 1:xs - cx0 + 2].max()
        panels.append(dict(tid=tid, cat=cat, xy=xy, rel=rel, f0=f0, crops=crops, vmin=vmin, vmax=vmax,
                           extent=(cx0 - 0.5, cx1 - 0.5, cy1 - 0.5, cy0 - 0.5),
                           D=states.at[tid, 'D_mean'],
                           duration=(rel[-1] + 1) * FRAME_INTERVAL_S))
        print(f"{CATEGORIES[cat]:9s} trajectory {tid}: {len(tr)} localizations, frames {f0}-{f0 + rel[-1]}, "
              f"D_mean {states.at[tid, 'D_mean']:.3f} um^2/s")
    print(f"Crop: {2 * half} x {2 * half} px ({2 * half * pixel_size_um:.2f} um)")

    # ---- Figure layout (pixel-exact 1920 x 1080) ----
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor='black')
    left0 = (W_PX - 3 * PANEL_PX - 2 * GAP_PX) / 2
    panel_top = PANEL_BOTTOM_PX + PANEL_PX
    fx = lambda px: px / W_PX
    fy = lambda px: px / H_PX
    grey = '#9AA0A6'

    for i, p in enumerate(panels):
        left = left0 + i * (PANEL_PX + GAP_PX)
        ax = fig.add_axes([fx(left), fy(PANEL_BOTTOM_PX), fx(PANEL_PX), fy(PANEL_PX)])
        x0, y0 = p['xy'][0]
        p['im'] = ax.imshow(p['crops'][-lead_frames], cmap='gray', vmin=p['vmin'], vmax=p['vmax'],
                            extent=p['extent'], origin='upper', interpolation='nearest')
        color = STATE_COLORS[p['cat']]
        p['line'], = ax.plot([], [], color=color, linewidth=3.2, alpha=0.95, zorder=5,
                             solid_capstyle='round', solid_joinstyle='round',
                             path_effects=[matplotlib.patheffects.withStroke(linewidth=5.5, foreground='black')])
        p['dots'], = ax.plot([], [], 'o', color=color, markersize=5, zorder=6,
                             markeredgecolor='black', markeredgewidth=0.8)
        p['ring'] = patches.Circle((x0, y0), 2.6, fill=False, edgecolor='white', linewidth=2.2,
                                   linestyle=(0, (3, 2)), zorder=7, visible=False)
        ax.add_patch(p['ring'])
        ax.set_xlim(x0 - half, x0 + half)
        ax.set_ylim(y0 + half, y0 - half)
        ax.set_xticks([])
        ax.set_yticks([])
        p['spines'] = list(ax.spines.values())
        for s in p['spines']:
            s.set_linewidth(4)
            s.set_edgecolor('white')
        ax.text(0.04, 0.96, str(i + 1), transform=ax.transAxes, ha='left', va='top', color='white',
                fontsize=30, fontweight='bold', zorder=10,
                path_effects=[matplotlib.patheffects.withStroke(linewidth=4, foreground='black')])
        if i == len(panels) - 1:
            add_scale_bar(ax, 1, pixel_size_um, fontsize=20, linewidth=6, margin_frac=0.05)

        # Category information above the panel (revealed at the end)
        n_loc, dur = len(p['rel']), p['duration']
        p['info'] = [
            fig.text(fx(left), fy(panel_top + 150), CATEGORIES[p['cat']], color=color,
                     fontsize=34, fontweight='bold', ha='left', va='bottom', alpha=0),
            fig.text(fx(left), fy(panel_top + 82), f"D = {p['D']:.3f} µm²/s", color='white',
                     fontsize=22, fontweight='bold', ha='left', va='bottom', alpha=0),
            fig.text(fx(left), fy(panel_top + 30), f"{n_loc} localizations · {dur:.2f} s", color=grey,
                     fontsize=19, ha='left', va='bottom', alpha=0),
        ]

    title_text = fig.text(0.5, fy(panel_top + 120), title, color='white', fontsize=36, fontweight='bold',
                          ha='center', va='center')
    timer = fig.text(fx(left0), fy(PANEL_BOTTOM_PX - 50), "", color='white', fontsize=24,
                     fontweight='bold', family='DejaVu Sans Mono', ha='left', va='center')
    if caption is None:
        caption = (f"EGFR-HaloTag + PA-JF549 in U2OS cells · TIRF · "
                   f"{FRAME_INTERVAL_S * 1000:.0f} ms/frame · playback slowed {slowdown:g}×")
    fig.text(0.5, fy(70), caption, color=grey, fontsize=17, ha='center', va='center')
    black = patches.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor='black',
                              edgecolor='none', zorder=100, alpha=1.0)
    fig.patches.append(black)

    def draw(tau, reveal, black_alpha):
        k = int(np.floor(tau))
        for p in panels:
            p['im'].set_data(p['crops'][int(np.clip(k, -lead_frames, max(p['crops'])))])
            rel, xy = p['rel'], p['xy']
            n_done = np.searchsorted(rel, k, side='left')           # localizations before frame k
            pts = list(xy[:n_done])
            dots = list(xy[:n_done])
            ring_at = None
            if n_done < len(rel) and rel[n_done] == k:              # molecule localized in this frame
                grow = smoothstep((tau - k) / 0.35)                  # segment grows over 35% of the frame
                head = xy[n_done] if n_done == 0 else xy[n_done - 1] + grow * (xy[n_done] - xy[n_done - 1])
                pts.append(head)
                if grow >= 1:
                    dots.append(xy[n_done])
                ring_at = head
            pts, dots = np.array(pts).reshape(-1, 2), np.array(dots).reshape(-1, 2)
            p['line'].set_data(pts[:, 0], pts[:, 1])
            p['dots'].set_data(dots[:, 0], dots[:, 1])
            p['ring'].set_visible(ring_at is not None)
            if ring_at is not None:
                p['ring'].center = tuple(ring_at)
            edge = np.array(mcolors.to_rgb('white')) * (1 - reveal) + np.array(mcolors.to_rgb(STATE_COLORS[p['cat']])) * reveal
            for s in p['spines']:
                s.set_edgecolor(edge)
            for t in p['info']:
                t.set_alpha(reveal)
        title_text.set_alpha(1 - reveal)
        t_clip = (min(tau, last_rel + tail_frames) + lead_frames) * FRAME_INTERVAL_S
        timer.set_text(f"t = {max(t_clip, 0):.2f} s")
        black.set_alpha(black_alpha)

    last_rel = max(p['rel'][-1] for p in panels)
    steps = build_timeline(lead_frames, last_rel, tail_frames, fps, slowdown,
                           fade_in_s, pause_s, reveal_s, hold_s, fade_out_s)

    matplotlib.rcParams['animation.ffmpeg_path'] = find_ffmpeg(ffmpeg)
    writer = FFMpegWriter(fps=fps, codec='libx264',
                          extra_args=['-pix_fmt', 'yuv420p', '-crf', str(crf), '-preset', 'slow',
                                      '-movflags', '+faststart'])
    output_abs = os.path.abspath(output_path)
    with writer.saving(fig, output_abs, dpi=DPI):
        for step in steps:
            draw(*step)
            writer.grab_frame(facecolor='black')
    plt.close(fig)
    print(f"Saved {len(steps)} frames ({len(steps) / fps:.1f} s) to: {output_abs}")
    return output_abs, traj_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MP4 of the three example tracks building up, then their population info")
    parser.add_argument("--tif", required=True, help="TIFF movie")
    parser.add_argument("--csv", required=True, help="Trajectory table (x, y, frame, trajectory)")
    parser.add_argument("--saspt-csv", required=True, help="saSPT distribution")
    parser.add_argument("--out", default="spt_state_examples_buildup.mp4")
    parser.add_argument("--traj-ids", type=int, nargs=3, metavar=("IMMOBILE", "MULTIMERS", "MONOMERS"),
                        help="Use these trajectory ids instead of picking them")
    parser.add_argument("--match-length", type=int, default=24,
                        help="Length-matched examples (0 = the non-matched multi-zoom examples)")
    parser.add_argument("--slowdown", type=float, default=5.0, help="Playback slow-down factor")
    parser.add_argument("--hold", type=float, default=4.0, help="Seconds the population info is held")
    parser.add_argument("--title", default="Single-particle tracking of EGFR")
    parser.add_argument("--ffmpeg", help="Path to the ffmpeg executable")
    args = parser.parse_args()

    animate_state_examples(args.tif, args.csv, args.saspt_csv, args.out, traj_ids=args.traj_ids,
                           match_length=args.match_length or None, slowdown=args.slowdown,
                           hold_s=args.hold, title=args.title, ffmpeg=args.ffmpeg)
