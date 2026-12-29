"""Draw a training run's log as a chart: saved as a PNG file, or redrawn live in a terminal that speaks the kitty graphics protocol."""

import argparse
import base64
import csv
import datetime
import fcntl
import io
import json
import os
import select
import struct
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter

from train import CONFIG_FILE, LOG_FILE, LOG_FORMATS, fail

# Colours of each theme: the background, the text, the grid, and the training and validation lines.
THEMES = {
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2e2e2e", "train": "#338ced", "val": "#e76624"},
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e8e8e8", "train": "#257de0", "val": "#f47230"},
}
# The small charts under the loss chart, each with its title.
SMALL_CHARTS = {"lr_scale": "learning rate scale", "grad_norm": "gradient size", "tokens_per_second": "tokens per second"}
# How many times taller the loss chart is than the small charts.
LOSS_HEIGHT = 2.2
# Losses above this share of the rows are cut off, so the first steps do not flatten the rest of the curve.
LOSS_QUANTILE = 0.95
# The settings train.py records that the chart needs.
CONFIG_KEYS = ("steps", "accumulate", "batch_size", "context_len")
# Tokens are counted in millions along the bottom.
TOKENS_UNIT = 1e6
TOKENS_LABEL = "tokens seen (millions)"
# Sizes in points: lines, markers and the ring around them, grid lines, and text.
LINE_WIDTH = 1.5
MARKER_SIZE = 5
MARKER_RING = 1.2
GRID_WIDTH = 0.5
# The title starts this far from the left edge, as a share of the width.
TITLE_LEFT = 0.01
TITLE_SIZE = 9
LABEL_SIZE = 7.5
TICK_SIZE = 6.5
# Dots per inch of the drawing, and the size of a saved file in pixels.
DPI = 200
FILE_PIXELS = (2000, 1200)
# A terminal reports its size in nominal pixels; drawing at a multiple keeps the picture sharp on dense screens.
SHARPNESS = 2

# The kitty graphics protocol wraps each message between these two sequences.
GRAPHICS_START = "\x1b_G"
GRAPHICS_END = "\x1b\\"
# Offers a one-pixel picture without showing it; a terminal with graphics answers OK.
GRAPHICS_QUERY = GRAPHICS_START + "i=31,s=1,v=1,a=q,t=d,f=24;AAAA" + GRAPHICS_END
GRAPHICS_OK = GRAPHICS_START + "i=31;OK"
# Every terminal answers this question, so its answer marks the end of the replies.
DEVICE_QUERY = "\x1b[c"
DEVICE_REPLY_END = "c"
QUERY_SECONDS = 2
# Shows a PNG as picture 1, scaled to fill these cells, replacing the last one, with no reply and the cursor left in place.
IMAGE_KEYS = "a=T,f=100,i=1,q=2,C=1,c={cols},r={rows},m={more}"
MORE_KEYS = "m={more}"
# A picture travels as base64 text in pieces of this many characters.
CHUNK = 4096
HOME = "\x1b[H"
CLEAR = "\x1b[2J"
# Removes every picture from the terminal, with no reply.
DELETE_IMAGES = GRAPHICS_START + "a=d,d=A,q=2" + GRAPHICS_END
# Shown while a run's files are gone, which happens when a new run of the same name starts.
WAITING = "waiting for {path}"
HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
# The terminal's size is four unsigned shorts: rows, columns, width and height in pixels.
WINSIZE = "HHHH"


def read(run):
    """Load the log's complete rows as one list per column, with None where a cell is blank."""
    text = (run / LOG_FILE).read_text()
    # Training may be halfway through writing the last line.
    rows = list(csv.DictReader(io.StringIO(text[: text.rfind("\n") + 1])))
    return {name: [float(row[name]) if row[name] else None for row in rows] for name in LOG_FORMATS}


def clock(seconds):
    return str(datetime.timedelta(seconds=round(seconds)))


def draw(run, pixels, theme):
    """Render the run's chart at this size and return it as PNG bytes."""
    colors = THEMES[theme]
    log = read(run)
    config = json.loads((run / CONFIG_FILE).read_text())
    steps = config["steps"]
    run_tokens = steps * config["accumulate"] * config["batch_size"] * config["context_len"] / TOKENS_UNIT
    tokens = [count / TOKENS_UNIT for count in log["tokens"]]

    figure = Figure(figsize=(pixels[0] / DPI, pixels[1] / DPI), dpi=DPI, facecolor=colors["surface"], layout="constrained")
    charts = figure.subplot_mosaic([["loss"] * len(SMALL_CHARTS), list(SMALL_CHARTS)], height_ratios=(LOSS_HEIGHT, 1))
    for chart in charts.values():
        chart.set_facecolor(colors["surface"])
        chart.grid(color=colors["grid"], linewidth=GRID_WIDTH)
        chart.set_axisbelow(True)
        chart.tick_params(colors=colors["muted"], labelsize=TICK_SIZE, length=0)
        chart.spines[:].set_visible(False)
        # The bottom edge spans the whole run, so the curve's reach shows how far the run has come.
        chart.set_xlim(0, run_tokens)

    loss = charts["loss"]
    title = f"{run.name}   waiting for the first row"
    if tokens:
        step, seconds = int(log["step"][-1]), log["seconds"][-1]
        title = f"{run.name}   step {step:,} of {steps:,} ({step / steps:.0%})   {clock(seconds)} trained, about {clock(seconds * (steps - step) / step)} left"
        loss.plot(tokens, log["train_loss"], color=colors["train"], linewidth=LINE_WIDTH, label=f"training {log['train_loss'][-1]:.3f}")
        checks = [(x, y) for x, y in zip(tokens, log["val_loss"]) if y is not None]
        if checks:
            # The last check sits on the right edge, where clipping would cut its marker in half.
            ring = {"markeredgecolor": colors["surface"], "markeredgewidth": MARKER_RING, "clip_on": False}
            loss.plot(*zip(*checks), color=colors["val"], linewidth=LINE_WIDTH, marker="o", markersize=MARKER_SIZE, label=f"validation {checks[-1][1]:.3f}", **ring)
        loss.set_ylim(top=np.quantile(log["train_loss"], LOSS_QUANTILE))
        loss.legend(frameon=False, labelcolor=colors["text"], fontsize=LABEL_SIZE)
        for name in SMALL_CHARTS:
            charts[name].plot(tokens, log[name], color=colors["train"], linewidth=LINE_WIDTH)
    figure.suptitle(title, color=colors["text"], fontsize=TITLE_SIZE, x=TITLE_LEFT, ha="left")
    figure.supxlabel(TOKENS_LABEL, color=colors["muted"], fontsize=LABEL_SIZE)
    loss.set_title("loss", color=colors["text"], fontsize=LABEL_SIZE, loc="left")
    for name, label in SMALL_CHARTS.items():
        charts[name].set_title(label, color=colors["text"], fontsize=LABEL_SIZE, loc="left")
    charts["tokens_per_second"].yaxis.set_major_formatter(EngFormatter(sep=""))

    png = io.BytesIO()
    figure.savefig(png, format="png")
    return png.getvalue()


def terminal_size(terminal):
    """The terminal's size in character cells and in pixels: columns, rows, width, height."""
    rows, cols, width, height = struct.unpack(WINSIZE, fcntl.ioctl(terminal, termios.TIOCGWINSZ, bytes(struct.calcsize(WINSIZE))))
    return cols, rows, width, height


def has_graphics(terminal):
    """Ask the terminal whether it can show pictures; one that cannot only answers the question after it."""
    saved = termios.tcgetattr(terminal)
    reply, deadline = "", time.monotonic() + QUERY_SECONDS
    try:
        tty.setraw(terminal)
        os.write(terminal, (GRAPHICS_QUERY + DEVICE_QUERY).encode())
        while not reply.endswith(DEVICE_REPLY_END) and time.monotonic() < deadline:
            if select.select([terminal], [], [], max(0, deadline - time.monotonic()))[0]:
                reply += os.read(terminal, CHUNK).decode(errors="replace")
    finally:
        termios.tcsetattr(terminal, termios.TCSANOW, saved)
    return GRAPHICS_OK in reply


def show(png, cols, rows):
    """Send the picture to the terminal, scaled to fill it, in place of the one sent before."""
    data = base64.standard_b64encode(png).decode()
    chunks = [data[start : start + CHUNK] for start in range(0, len(data), CHUNK)]
    messages = [HOME]
    for number, chunk in enumerate(chunks):
        keys = IMAGE_KEYS if number == 0 else MORE_KEYS
        messages.append(GRAPHICS_START + keys.format(cols=cols, rows=rows, more=int(number < len(chunks) - 1)) + ";" + chunk + GRAPHICS_END)
    sys.stdout.write("".join(messages))
    sys.stdout.flush()


def watch(run, theme, terminal, seconds):
    """Redraw the chart whenever the log or the terminal's size changes, until interrupted."""
    drawn = None
    sys.stdout.write(HIDE_CURSOR + CLEAR)
    try:
        while True:
            cols, rows, width, height = terminal_size(terminal)
            try:
                state = (cols, rows, width, height, (run / LOG_FILE).stat().st_mtime_ns)
                if state != drawn:
                    show(draw(run, (width * SHARPNESS, height * SHARPNESS), theme), cols, rows)
                    drawn = state
            except (FileNotFoundError, json.JSONDecodeError):
                # A restarted run deletes its files, or is halfway through writing them; say so and look again.
                if drawn != WAITING:
                    sys.stdout.write(DELETE_IMAGES + CLEAR + HOME + WAITING.format(path=run / LOG_FILE))
                    sys.stdout.flush()
                    drawn = WAITING
            time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW_CURSOR)
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help=f"directory with the {LOG_FILE} and {CONFIG_FILE} that train.py writes")
    parser.add_argument("--theme", choices=THEMES, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--png", type=Path, help="save the chart to this file and exit")
    target.add_argument("--watch", type=float, help="redraw the chart in this terminal, checking the log this often in seconds")
    args = parser.parse_args()

    log_path, config_path = args.run / LOG_FILE, args.run / CONFIG_FILE
    for path in (log_path, config_path):
        if not path.is_file():
            fail(f"{path} is missing")
    columns = ",".join(LOG_FORMATS)
    if log_path.read_text().partition("\n")[0] != columns:
        fail(f"{log_path} does not start with the columns train.py writes ({columns})")
    missing = [key for key in CONFIG_KEYS if key not in json.loads(config_path.read_text())]
    if missing:
        fail(f"{config_path} lacks {', '.join(missing)}")

    if args.png is not None:
        if args.png.suffix != ".png" or not args.png.parent.is_dir():
            fail(f"--png must be a .png file in a directory that exists, not {args.png}")
        args.png.write_bytes(draw(args.run, FILE_PIXELS, args.theme))
        return
    if args.watch <= 0:
        fail("--watch must be positive")
    if not sys.stdout.isatty():
        fail("--watch must run in a terminal")
    terminal = os.open(os.ttyname(sys.stdout.fileno()), os.O_RDWR)
    if not has_graphics(terminal):
        fail("this terminal did not answer the kitty graphics query")
    if 0 in terminal_size(terminal):
        fail("this terminal does not report its size in pixels")
    watch(args.run, args.theme, terminal, args.watch)


if __name__ == "__main__":
    main()
