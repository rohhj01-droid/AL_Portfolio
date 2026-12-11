"""Animations for the slides: the same outbreak under different vaccine choices.

Usage:
    python make_animation.py --data data/hospital_lyon_contacts.dat.gz

Writes to results/ (GIF for slides and GitHub, MP4 too if ffmpeg is installed):
    anim_ward.gif, anim_ward.mp4
        The ward at the medium level. First the outbreak without vaccines, then
        the same outbreak after 5 vaccines picked by random, degree and greedy.
    anim_counterexample.gif, anim_counterexample.mp4
        The 4-person example from the proposal: the 2nd vaccine prevents more
        infections than the 1st, so f(S) is not submodular.

Key idea: once a live-edge world is fixed (every contact's coin is already
flipped), an outbreak is a breadth-first search (BFS) from the first case over
the live edges, skipping vaccinated people. A person's BFS distance from the
first case is the round in which they get infected.

Each animation is written as a list of scenes, like a storyboard:
(caption, panels that appear, panels whose outbreak plays, seconds to hold).
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from algorithms import degree_rule, greedy, random_rule
from data import load_ward, make_toy_ward
from make_plots import INK, MUTED, RESULTS, SURFACE    # importing make_plots also applies its plot style
from simulate import Worlds, calibrate_beta

HEALTHY, INFECTED, VACCINATED, OUTLINE, FADED = "#dcdbd5", "#e34948", "#2a78d6", "#a3a29b", "#c3c2b7"
ROLE_NAME = {"NUR": "nurse", "MED": "doctor", "ADM": "admin", "PAT": "patient"}
FPS = 15
GROW, ROUND = 12, 18          # frames: the lines of a round grow for GROW frames, one round takes ROUND frames
DASHED = (0, (2, 1.5))
WARD_STYLE = dict(node_size=60, contact_width=0.4, contact_alpha=0.12, line_width=1.6, lim=1.08)
TOY_STYLE = dict(node_size=700, contact_width=2.5, contact_alpha=0.5, line_width=4, lim=1.5)


class SmallGifWriter(animation.PillowWriter):
    """PillowWriter that gives every frame the same color palette. Pixels that do
    not change then stay identical between frames, so the GIF stays small (with
    a new palette per frame, the ward GIF was 11 MB). The palette comes from the
    first and last frames, and the octree method keeps rare colors such as the
    few blue vaccinated dots exact."""

    def finish(self):
        first, last = self._frames[0].convert("RGB"), self._frames[-1].convert("RGB")
        both = Image.new("RGB", (first.width, 2 * first.height))
        both.paste(first, (0, 0))
        both.paste(last, (0, first.height))
        palette = both.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        self._frames = [frame.convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE)
                        for frame in self._frames]
        super().finish()


# The outbreak in one world --------------------------------------------------

def infection_steps(n, u, v, vaccinated, first):
    """When each person gets infected, and by whom, in one live-edge world.

    u, v are the live edges of the world. Returns {person: round} for everyone
    who gets infected (the first case has round 0) and {person: who infected
    them}. If two people could pass it on in the same round, BFS keeps the
    first one it finds."""
    vaccinated = set(vaccinated)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((a, b) for a, b in zip(u.tolist(), v.tolist())
                     if a not in vaccinated and b not in vaccinated)
    return nx.single_source_shortest_path_length(G, first), dict(nx.bfs_predecessors(G, first))


def blocked_attempts(u, v, vaccinated, step):
    """Live contacts from an infected person to a vaccinated one: the infection
    would have passed here, but the vaccine stopped it. Returns a sorted list of
    (round, infected person, vaccinated person)."""
    vaccinated = set(vaccinated)
    pairs = list(zip(u.tolist(), v.tolist()))
    return sorted((step[a] + 1, a, b) for x, y in pairs for a, b in ((x, y), (y, x))
                  if a in step and b in vaccinated)


def outbreak(n, live, vaccinated, first):
    """Everything one panel shows: who is infected in which round and by whom,
    where vaccines stopped the infection, and how many rounds that takes."""
    step, parent = infection_steps(n, *live, vaccinated, first)
    blocked = blocked_attempts(*live, vaccinated, step)
    rounds = max([max(step.values())] + [r for r, _, _ in blocked])
    return dict(step=step, parent=parent, blocked=blocked, rounds=rounds, vaccinated=set(vaccinated))


# Choosing the vaccines and the example outbreak ------------------------------

def ward_choices(ward, beta, k):
    """The vaccine choices, picked exactly as in run_experiments.py (same seeds).
    Each choice is (name, how it picks, vaccinated people)."""
    sel = Worlds(ward, beta, 1000, seed=1)
    greedy_set, _ = greedy(sel.averted, ward.n, k)
    return [("No vaccine", "nobody is vaccinated", []),
            ("Random", f"{k} people picked at random", random_rule(ward.n, k, np.random.default_rng(0))),
            ("Degree", f"the {k} people who met the most others", degree_rule(ward.to_networkx(), k)),
            ("Greedy", "one by one, whoever prevents the most infections", greedy_set)]


def pick_scenario(ev, sets):
    """Pick the world and first case whose outbreak sizes (one per vaccine
    choice) are closest to the averages over all worlds, so the example is a
    typical one and not a lucky one. The first case must be unvaccinated in
    every panel."""
    candidates = [c for c in range(ev.n) if not any(c in S for S in sets)]
    distance = np.zeros((ev.R, len(candidates)))
    for S in sets:
        vaccinated = np.zeros(ev.n, dtype=bool)
        vaccinated[S] = True
        labels = ev._components(vaccinated)
        size = np.bincount(labels)[labels].reshape(ev.R, ev.n)   # outbreak size per (world, first case)
        distance += np.abs(size[:, candidates] - ev.outbreak_size(S))
    world, j = np.unravel_index(np.argmin(distance), distance.shape)
    return int(world), candidates[j]


# Drawing --------------------------------------------------------------------

def ring_layout(roles):
    """Patients on the outer ring, nurses in the middle, doctors and admin staff in the center."""
    pos = np.zeros((len(roles), 2))
    for ring, radius in [({"PAT"}, 1.0), ({"NUR"}, 0.68), ({"MED", "ADM"}, 0.36)]:
        members = sorted((v for v, r in enumerate(roles) if r in ring), key=lambda v: (roles[v], v))
        angle = np.pi / 2 - 2 * np.pi * np.arange(len(members)) / len(members)
        pos[members] = radius * np.column_stack([np.cos(angle), np.sin(angle)])
    return pos


def role_counts(roles, people):
    """For example '4 nurses, 1 doctor'."""
    count = Counter(roles[v] for v in people)
    return ", ".join(f"{count[r]} {ROLE_NAME[r]}{'s' if count[r] > 1 else ''}" for r in ROLE_NAME if count[r])


def make_figure(n_panels, title, footnote):
    """Figure with a title, a caption that changes per scene, a round counter,
    one axes per panel, the legend and a footnote."""
    fig, axes = plt.subplots(1, n_panels, figsize=(16, 6.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.19, wspace=0.06)
    fig.text(0.5, 0.955, title, ha="center", fontsize=15)
    caption = fig.text(0.5, 0.9, "", ha="center", fontsize=11.5)
    round_text = fig.text(0.985, 0.955, "", ha="right", fontsize=10, color=MUTED)

    def dot(color, label, edge=OUTLINE, width=0.6):
        return Line2D([], [], ls="", marker="o", markersize=8, markerfacecolor=color,
                      markeredgecolor=edge, markeredgewidth=width, label=label)
    fig.legend(handles=[dot(HEALTHY, "healthy"), dot(INFECTED, "infected"), dot(VACCINATED, "vaccinated"),
                        dot(INFECTED, "first case", INK, 2),
                        Line2D([], [], color=MUTED, lw=1, alpha=0.5, label="contact"),
                        Line2D([], [], color=INFECTED, lw=2, label="infection passed on"),
                        Line2D([], [], color=VACCINATED, lw=2, ls=DASHED, label="stopped by a vaccine")],
               loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012, footnote, ha="center", fontsize=8.5, color=MUTED)
    return fig, axes, caption, round_text


def setup_panel(ax, pos, contacts, title, desc, first, style):
    """Draw the fixed parts of one network panel and return the parts that change."""
    lim = style["lim"]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.add_collection(LineCollection(pos[contacts], colors=MUTED, linewidths=style["contact_width"],
                                     alpha=style["contact_alpha"], zorder=0))
    n = len(pos)
    return dict(
        title=ax.set_title(title, loc="center", fontsize=12, pad=38),
        desc=ax.text(0.5, 1.015, desc, transform=ax.transAxes, ha="center", va="bottom",
                     fontsize=8.5, color=MUTED, linespacing=1.4),
        spread=ax.add_collection(LineCollection([], colors=INFECTED, linewidths=style["line_width"], zorder=1)),
        stopped=ax.add_collection(LineCollection([], colors=VACCINATED, linewidths=style["line_width"],
                                                 linestyles=DASHED, zorder=1)),
        dots=ax.scatter(pos[:, 0], pos[:, 1], s=style["node_size"], c=[HEALTHY] * n, zorder=2,
                        edgecolors=[INK if v == first else OUTLINE for v in range(n)],
                        linewidths=[2 if v == first else 0.6 for v in range(n)]),
        count=ax.text(0.5, -0.02, "", transform=ax.transAxes, ha="center", va="top", fontsize=12, weight="bold"),
        note=ax.text(0.5, -0.11, "", transform=ax.transAxes, ha="center", va="top", fontsize=9, color=MUTED),
        veil=ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=SURFACE, alpha=0.82, zorder=5)),
    )


def update_panel(art, run, pos, first, shown, done, grow, note):
    """Redraw one panel after `done` rounds, with the next round's lines grown by `grow` (0 to 1).
    A panel that is not shown yet stays faded and shows no vaccines."""
    step, parent = run["step"], run["parent"]
    infected = [v for v, s in step.items() if s <= done]
    colors = np.array([VACCINATED if shown and v in run["vaccinated"] else HEALTHY for v in range(len(pos))])
    colors[infected] = INFECTED
    art["dots"].set_facecolor(colors)

    def line(a, b, fraction):                      # from a toward b, drawn up to the given fraction
        return [pos[a], pos[a] + fraction * (pos[b] - pos[a])]
    art["spread"].set_segments([line(parent[v], v, 1) for v in infected if v != first] +
                               [line(parent[v], v, grow) for v, s in step.items() if grow and s == done + 1])
    art["stopped"].set_segments([line(a, b, 1 if r <= done else grow) for r, a, b in run["blocked"]
                                 if r <= done or (grow and r == done + 1)])
    art["veil"].set_visible(not shown)
    art["title"].set_color(INK if shown else FADED)
    art["desc"].set_visible(shown)
    art["count"].set_text(f"{len(infected)} infected" if shown else "")
    art["note"].set_text(note)


# Timing ---------------------------------------------------------------------

def schedule(scenes, rounds):
    """Turn the scene list into frames. Returns the scene of every frame, and for
    every panel the frame where it appears and the frame where its outbreak starts.
    A scene lasts as long as its slowest outbreak plus its hold time."""
    scene_of_frame, show_at, start_at = [], {}, {}
    for k, (_, show, play, hold) in enumerate(scenes):
        now = len(scene_of_frame)
        for p in show + play:
            show_at.setdefault(p, now)
        for p in play:
            start_at[p] = now
        length = max((rounds[p] for p in play), default=0) * ROUND + int(hold * FPS)
        scene_of_frame += [k] * length
    return scene_of_frame, show_at, start_at


def round_state(t, rounds):
    """(rounds finished, how far the next round's lines have grown), t frames
    after the outbreak started. t < 0 means it has not started yet."""
    if t < 0:
        return 0, 0.0
    r, within = divmod(t, ROUND)
    if r >= rounds:
        return rounds, 0.0
    grow = (within + 1) / GROW
    return (r + 1, 0.0) if grow >= 1 else (r, grow)


def draw_panels(i, arts, runs, pos, first, show_at, start_at, notes):
    """Update every network panel for frame i. Returns the current round of
    each panel that is still playing (for the round counter)."""
    never = float("inf")
    playing = []
    for p, (art, run) in enumerate(zip(arts, runs)):
        t = i - start_at.get(p, never)
        done, grow = round_state(t, run["rounds"])
        finished = t >= run["rounds"] * ROUND
        update_panel(art, run, pos, first, i >= show_at.get(p, never), done, grow, notes[p] if finished else "")
        if t >= 0 and not finished:
            playing.append(done + (grow > 0))
    return playing


# The two animations ---------------------------------------------------------

def build_ward(ward, live, first, choices, averages, k, target):
    """The ward animation. Returns (figure, function that draws frame i, number of frames)."""
    pos = ring_layout(ward.roles)
    runs = [outbreak(ward.n, live, S, first) for _, _, S in choices]
    prevented = [len(runs[0]["step"]) - len(run["step"]) for run in runs]
    notes = [""] + [f"{p} prevented here, {a:.1f} on average" for p, a in zip(prevented[1:], averages[1:])]
    scenes = [   # (caption, panels that appear, panels whose outbreak plays, seconds to hold)
        (f"Each dot is a person. Gray lines show who met whom during the 4 days. "
         f"One {ROLE_NAME[ward.roles[first]]} is sick (black ring).", [0], [], 4),
        ("Without vaccines, the infection spreads along the contacts, round by round.", [], [0], 1),
        (f"Same outbreak, but first {k} people get the vaccine (blue). They cannot catch it or pass it on.",
         [1, 2, 3], [], 3),
        ("Dashed blue line: the infection reached a vaccinated person and stopped there.", [], [1, 2, 3], 1),
        (f"Same {k} vaccines: greedy prevented {prevented[3]} infections here, "
         f"degree {prevented[2]}, random {prevented[1]}.", [], [], 5),
    ]
    scene_of_frame, show_at, start_at = schedule(scenes, [run["rounds"] for run in runs])

    fig, axes, caption, round_text = make_figure(
        4, f"Who gets the {k} vaccines?",
        f"Outer ring: patients, middle: nurses, center: doctors and admin. Without vaccines, {target:.0%} of "
        f"the ward gets infected on average. One example outbreak, the one closest to the 10,000-run averages.")
    arts = [setup_panel(ax, pos, ward.edges, name,
                        f"{how}\nvaccinated: {role_counts(ward.roles, S)}" if S else how, first, WARD_STYLE)
            for ax, (name, how, S) in zip(axes, choices)]
    ring_labels = [axes[0].text(0, r, text, ha="center", va="center", fontsize=8.5, zorder=6,
                                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=OUTLINE, lw=0.6))
                   for r, text in [(1.0, "patients"), (0.68, "nurses"), (0.36, "doctors & admin")]]

    def draw(i):
        scene = scene_of_frame[i]
        caption.set_text(scenes[scene][0])
        playing = draw_panels(i, arts, runs, pos, first, show_at, start_at, notes)
        round_text.set_text(f"round {max(playing)}" if playing else "")
        for label in ring_labels:                  # how to read the rings, first scene only
            label.set_visible(scene == 0)
        sizes = np.full(ward.n, WARD_STYLE["node_size"], dtype=float)
        if scene == 0:                             # make the first case pulse
            sizes[first] *= 2.5 + 1.5 * np.sin(2 * np.pi * i / FPS)
        arts[0]["dots"].set_sizes(sizes)

    return fig, draw, len(scene_of_frame)


def build_counterexample():
    """The 4-person example. Returns (figure, function that draws frame i, number of frames)."""
    toy = make_toy_ward()
    w = Worlds(toy, beta=1.0, R=1)                 # every contact transmits
    s, a, t, b = range(4)
    pos = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=float)
    panels = [("No vaccine", []), ("Vaccinate nurse a", [a]), ("Vaccinate nurses a and b", [a, b])]
    runs = [outbreak(4, (w.u, w.v), S, s) for _, S in panels]
    infected = [len(run["step"]) for run in runs]
    gains = [infected[0] - infected[1], infected[1] - infected[2]]     # infections prevented by each vaccine
    notes = ["", f"{gains[0]} prevented", f"{gains[1]} more prevented"]
    scenes = [   # (caption, panels that appear, panels whose outbreak plays, seconds to hold)
        ("Patients s and t are both cared for by nurses a and b. Patient s is sick. "
         "To keep it simple, every contact passes the infection on.", [0], [], 4),
        (f"No vaccine: s infects both nurses, and they infect t. {infected[0]} people infected.", [], [0], 1),
        (f"1st vaccine, nurse a: the infection goes around through nurse b. {gains[0]} infection prevented.",
         [3], [1], 1.5),
        (f"2nd vaccine, nurse b: now patient t is safe too. {gains[1]} more infections prevented.", [], [2], 1.5),
        ("No diminishing returns: the theory behind greedy's 63% guarantee and CELF's shortcut "
         "does not apply here.", [], [], 5),
    ]
    scene_of_frame, show_at, start_at = schedule(scenes, [run["rounds"] for run in runs])

    fig, axes, caption, round_text = make_figure(4, "When the 2nd vaccine helps more than the 1st",
                                                 "The 4-person example from our project proposal.")
    arts = [setup_panel(ax, pos, toy.edges, name, "", s, TOY_STYLE) for ax, (name, _) in zip(axes, panels)]
    labels = {s: ("patient s", -0.27), a: ("nurse a", 0.22), t: ("patient t", -0.27), b: ("nurse b", -0.22)}
    for ax in axes[:3]:
        for v, (text, dy) in labels.items():       # just above or below the node, so panels do not collide
            ax.text(pos[v][0], pos[v][1] + dy, text, fontsize=10, zorder=4, ha="center",
                    va="bottom" if dy > 0 else "top")

    bar_ax = axes[3]                               # 4th panel: infections prevented by each vaccine
    bars = bar_ax.bar([0, 1], [0, 0], width=0.5, color=VACCINATED, zorder=2)
    values = [bar_ax.text(x, 0, "", ha="center", va="bottom", fontsize=12, weight="bold") for x in (0, 1)]
    bar_ax.set_xticks([0, 1], ["1st vaccine\nnurse a", "2nd vaccine\nnurse b"])
    bar_ax.set_xlim(-0.7, 1.7)
    bar_ax.set_ylim(0, max(gains) + 1.2)
    bar_ax.set_yticks(range(max(gains) + 1))
    bar_ax.grid(False, axis="x")
    bar_ax.set_title("Infections prevented by each vaccine", loc="center", fontsize=12, pad=38)
    bar_note = bar_ax.text(0.5, 0.97, "With diminishing returns,\nthe 2nd bar could never be taller.",
                           transform=bar_ax.transAxes, ha="center", va="top", fontsize=9, color=MUTED)

    def draw(i):
        scene = scene_of_frame[i]
        caption.set_text(scenes[scene][0])
        playing = draw_panels(i, arts, runs, pos, s, show_at, start_at, notes)
        round_text.set_text(f"round {max(playing)}" if playing else "")
        bar_ax.set_visible(i >= show_at[3])
        for j, (bar, value) in enumerate(zip(bars, values)):     # bar j grows when panel j + 1 is done
            grown = float(np.clip((i - start_at[j + 1] - runs[j + 1]["rounds"] * ROUND) / GROW, 0, 1))
            bar.set_height(gains[j] * grown)
            value.set_position((j, gains[j] * grown))
            value.set_text(str(gains[j]) if grown == 1 else "")
        bar_note.set_visible(scene == len(scenes) - 1)

    return fig, draw, len(scene_of_frame)


def save(name, fig, draw, frames):
    """Write results/<name>.gif, and results/<name>.mp4 if ffmpeg is installed."""
    anim = animation.FuncAnimation(fig, draw, frames=frames)
    out = RESULTS / name
    anim.save(f"{out}.gif", writer=SmallGifWriter(fps=FPS), dpi=200)    # 3200 x 1280, sharp on full-screen slides
    print(f"wrote {out}.gif")
    if animation.FFMpegWriter.isAvailable():
        anim.save(f"{out}.mp4", writer=animation.FFMpegWriter(fps=FPS), dpi=150)
        print(f"wrote {out}.mp4")
    else:
        print(f"ffmpeg not found: skipped {out}.mp4")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="SocioPatterns contact file")
    p.add_argument("--target", type=float, default=0.3, help="fraction infected without vaccine")
    p.add_argument("--k", type=int, default=5, help="number of vaccines")
    args = p.parse_args()

    ward = load_ward(args.data)
    beta = calibrate_beta(ward, args.target)
    choices = ward_choices(ward, beta, args.k)
    ev = Worlds(ward, beta, 10_000, seed=2)                   # the fresh worlds of run_experiments.py
    world, first = pick_scenario(ev, [S for _, _, S in choices])
    in_world = ev.u_all // ev.n == world
    live = (ev.u[in_world], ev.v[in_world])
    averages = [ev.sigma0 - ev.outbreak_size(S) for _, _, S in choices]   # infections prevented on average
    print(f"beta = {beta:.6f}, world {world}, first case {ward.ids[first]} ({ward.roles[first]})")
    for (name, _, S), average in zip(choices, averages):
        here = len(infection_steps(ward.n, *live, S, first)[0])
        print(f"  {name:10s} vaccinated {[ward.ids[v] for v in S]}: "
              f"{here} infected here, {average:.2f} prevented on average")

    save("anim_ward", *build_ward(ward, live, first, choices, averages, args.k, args.target))
    save("anim_counterexample", *build_counterexample())


if __name__ == "__main__":
    main()
