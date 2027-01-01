"""A report of runner episodes in one HTML file, for a person to read: what happened and why, with the videos.

    PYTHONPATH=src python tools/run_report.py RUN_DIR[=LABEL] ... --limits LIMITS.json --out report.html

For each run the report gives the verdict and its reason in words, the jaw force against the force limit over the
episode, and the two camera videos with a cursor on the force chart that follows them; a click on the chart moves the
videos to that time. Failed runs come first. The videos are embedded as the runner wrote them (AV1 in MP4), so the
file can be moved or mailed on its own; --videos N embeds the videos of the first N runs that have them. A run
without videos (no --cameras --record-video) gets the chart only.

The verdict is runner.n21's on a complete PG-T2 or PG-T3 path (placed, contact, force under the limit, and for PG-T3
the hold band and touch rule); any other run gets the runner's own flags (lifted, held through the carry, placed).
A run is marked "not a benchmark number" when its solver, sensor or gripper settings differ from the protocol's, when
it did not start from a row of the frozen set, when it stopped early, or when the limits file is a pilot.

Exit codes: 0 the report was written, 1 a run could not be read.
"""

import argparse
import base64
import hashlib
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

from spaceai_benchmark import protocol
from spaceai_benchmark.runner import n21
from spaceai_benchmark.runner.episode import CARRY_SLIP_TOL_M, REST_FORCE_TOL
from spaceai_benchmark.tasks import PG_T3

CAMERAS = ("front", "wrist")
AV1_TYPE = 'video/mp4; codecs="av01.0.05M.08"'

# Settings the protocol fixes: label, path in run.json settings, the protocol's value, what it does.
PROTOCOL_SETTINGS = (
    ("Solver iterations", ("solver", "iterations"), protocol.SOLVER_ITERATIONS,
     "VBD iterations per solver step; fewer run faster and leave the contacts less converged"),
    ("Solver steps per frame", ("solver", "solver_steps_per_frame"), protocol.SOLVER_STEPS_PER_FRAME,
     "the length of a solver step is one frame over this; fewer read the closing force higher"),
    ("Frame rate", ("solver", "fps"), protocol.SIM_FPS, "simulated frames per second"),
    ("Substeps", ("solver", "substeps"), protocol.SUBSTEPS, "records per frame; a force is recorded per substep"),
    ("Policy rate", ("control", "policy_hz"), protocol.POLICY_HZ, "commands per second, one video frame per command"),
    ("Contact stiffness", ("contact", "ke_n_per_m"), protocol.CONTACT_KE_N_PER_M, "N/m"),
    ("Contact damping", ("contact", "kd"), protocol.CONTACT_KD, ""),
    ("Contact gap", ("contact", "soft_contact_gap_m"), protocol.CONTACT_GAP_M, "m, distance at which contacts are found"),
    ("Friction epsilon", ("solver", "friction_epsilon_m_s"), protocol.FRICTION_EPSILON_M_S,
     "m/s, smoothing speed of the friction model"),
    ("Fast math", ("solver", "fast_math"), protocol.FAST_MATH, "Warp fast math"),
    ("Jaw speed cap", ("gripper", "jaw_speed_cap_m_per_s"), protocol.JAW_SPEED_CAP_M_PER_S,
     "m/s, fastest the jaws may move"),
    ("Pad contact threshold", ("fields", "pad_threshold_n"), protocol.PAD_CONTACT_THRESHOLD_N,
     "N, a pad touches the object above this force"),
)
ORDER = {"fail": 0, "incomplete": 1, "no verdict": 2, "pass": 3}


class CannotReport(Exception):
    pass


def _get(d, path):
    for key in path:
        d = d.get(key) if isinstance(d, dict) else None
    return d


def setting_rows(settings):
    """The protocol's settings with the run's values; `differs` marks a value the protocol does not allow."""
    rows = []
    for label, path, want, meaning in PROTOCOL_SETTINGS:
        have = _get(settings, path)
        if have is None and path[-1] == "solver_steps_per_frame":  # not written by a run with one step per substep
            have = _get(settings, ("solver", "substeps"))
        rows.append({"label": label, "value": have, "protocol": want, "meaning": meaning, "differs": have != want})
    return rows


def frame_series(t_s, jaw_forces, per_frame):
    """F_jaw per video frame: the largest pad force over the frame's substeps, at the time of the frame's state.

    Video frame i is the state at the end of policy step i, (i + 1) / policy_hz (run.json cameras.video.frame_time),
    which is the time of the last substep of that step.
    """
    jaw = np.asarray(jaw_forces, dtype=float).max(axis=1)
    n = len(jaw) // per_frame
    return np.asarray(t_s, dtype=float)[per_frame - 1:n * per_frame:per_frame], jaw[:n * per_frame].reshape(
        n, per_frame).max(axis=1)


def phase_spans(t_s, phase_index, names):
    """(start, end, phase) of each run of equal phases; a substep covers (t - dt, t]."""
    idx = np.asarray(phase_index)
    if not idx.size:
        return []
    dt = float(t_s[0])
    cut = np.flatnonzero(np.diff(idx)) + 1
    return [(float(t_s[a]) - dt, float(t_s[b - 1]), str(names[idx[a]]))
            for a, b in zip(np.r_[0, cut], np.r_[cut, idx.size])]


def _limits_info(path):
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"version": data.get("version"), "pilot": bool(data.get("pilot")),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def load_run(run_dir, limits_file=None, label=None):
    """Everything the report shows about one run; label names it in the report (default the directory's name)."""
    d = Path(run_dir)
    try:
        out = _load_run(d, limits_file)
    except (OSError, ValueError, KeyError) as exc:
        raise CannotReport(f"{d}: {type(exc).__name__}: {exc}") from exc
    if label:
        out["name"] = label
    return out


def _load_run(d, limits_file):
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    with np.load(d / "fields.npz", allow_pickle=False) as fields:
        t_s, phase_index, names = fields["t_s"], fields["phase_index"], fields["phase_names"]
        forces = fields["force.jaw_normal_substeps_n"]
    s = run["settings"]
    per = round(s["solver"]["fps"] * s["solver"]["substeps"] / s["control"]["policy_hz"])
    plan = run["prototype"]["arm_plan"]
    plan_s = sum(seg["duration_s"] for seg in plan["segments"])
    sim_s = float(t_s[-1]) if len(t_s) else 0.0
    complete = run.get("status") == "finished" and abs(sim_s - plan_s) <= 0.5 / (s["solver"]["fps"] * s["solver"]["substeps"])

    score, score_error = None, None
    if complete:
        try:
            score = n21.score_run(d, limits_file)
        except (ValueError, KeyError, OSError) as exc:
            score_error = str(exc)
    result = run["result"]
    if score is not None:
        checks = dict(score["checks"])
    else:
        checks = {k: result[k] for k in ("lifted", "held_through_carry", "placed") if isinstance(result.get(k), bool)}
    if not complete:
        verdict = "incomplete"
    elif any(v is False for v in checks.values()):
        verdict = "fail"
    elif checks and all(v is True for v in checks.values()):
        verdict = "pass"
    else:
        verdict = "no verdict"

    given = run.get("limit") or {}
    limit_n = score["limit_n"] if score and score["limit_n"] is not None else given.get("true_limit_n",
                                                                                      given.get("limit_n"))
    frame_t, frame_f = frame_series(t_s, forces, per)
    jaw = forces.max(axis=1) if len(forces) else np.zeros(1)
    top = int(jaw.argmax())
    meta = s.get("n21") or {}
    task = (score or {}).get("task") or meta.get("task") or given.get("task_id") or plan["name"]
    video = (run.get("cameras") or {}).get("video")
    videos = {}
    if video:
        for cam in CAMERAS:
            f = video["files"].get(f"rgb.{cam}")
            if f and (d / f["path"]).is_file():
                videos[cam] = {"path": d / f["path"], "sha256": f["sha256"]}
    rows = setting_rows(s)
    info = _limits_info(limits_file)
    out = {
        "name": d.name, "dir": d, "run": run, "task": task, "object": s["object"]["card"],
        "policy": meta.get("baseline") or run["prototype"]["policy"], "plan": plan["name"],
        "complete": complete, "sim_s": sim_s, "plan_s": plan_s, "verdict": verdict, "checks": checks,
        "score": score, "score_error": score_error, "limit_n": limit_n,
        "limit_source": "limits file" if score and score["limit_n"] is not None else "given to the run",
        "limits": info, "settings": rows, "frame_t": frame_t, "frame_f": frame_f,
        "phases": phase_spans(t_s, phase_index, names), "t_s": t_s, "fps": s["control"]["policy_hz"],
        "videos": videos, "video_frames": video["n_frames"] if video else None,
        "episode_peak": (float(jaw[top]), float(t_s[top]) if len(t_s) else 0.0, top),
    }
    out["reasons"] = reasons(out)
    out["not_benchmark"] = not_benchmark(out)
    return out


def _at(r, substep):
    return float(r["t_s"][substep])


def placement_failures(res):
    """Which of the runner's placement conditions a run missed, in words (episode.py, `placed`)."""
    out = []
    tool, moved = res.get("carry_tool_disp_m"), res.get("rest_object_disp_m")
    if tool is not None and moved is not None and abs(moved - tool) > CARRY_SLIP_TOL_M:
        out.append(f"it came to rest {abs(moved - tool) * 1000:.0f} mm from where the arm carried it "
                   f"(the rule allows {CARRY_SLIP_TOL_M * 1000:g} mm)")
    w = res.get("rest_plate_over_weight")
    if w is not None and abs(w - 1.0) > REST_FORCE_TOL:
        out.append(f"at rest the plate carried {w:.3f} times its weight, outside 1 \u00b1 {REST_FORCE_TOL:g}")
    if res.get("rest_pad_contact"):
        out.append("a pad still touched it at rest")
    return out


def reasons(r):
    """The verdict in words, one sentence per check that decided it."""
    c, sc, res, out = r["checks"], r["score"], r["run"]["result"], []
    if not r["complete"]:
        return [f"The run stopped at {r['sim_s']:.2f} s of the plan's {r['plan_s']:.2f} s (--max-sim-s), "
                "so it has no verdict."]
    if c.get("lifted") is False:
        out.append("The object was not lifted.")
    elif res.get("dropped_before_place"):
        out.append("The object was dropped before the place.")
    elif c.get("held_through_carry") is False:
        out.append("The object was not held through the carry.")
    elif c.get("placed") is False:
        missed = placement_failures(res)
        out.append("The object was not placed" + (": " + "; ".join(missed) if missed else "") + ".")
    if c.get("contact") is False:
        out.append("The pads never touched the object.")
    if sc and c.get("force_ok") is False:
        lim = sc["limit_n"]
        out.append(f"The jaw force reached {sc['peak_n']:.2f} N in the {sc['peak_phase']}, "
                   f"{sc['peak_n'] / lim:.1f} times the {lim:g} N limit. It first went over the limit at "
                   f"{_at(r, sc['first_over_limit_substep']):.2f} s, in the {sc['first_over_limit_phase']}.")
    if sc and c.get("hold_in_band") is False:
        lo, hi = PG_T3.hold_force.band
        out.append(f"The hold median {sc['hold_median_n']:.2f} N is outside {lo:g} to {hi:g} times the limit.")
    if sc and c.get("touch_ok") is False:
        out.append(f"The pads touched {sc['contact_starts']} separate times before the lift; the task allows "
                   f"{PG_T3.touch_rule.max_contact_starts}.")
    if r["verdict"] == "pass":
        if sc and sc["limit_n"] is not None:
            out.append(f"Placed, and the jaw force stayed at or under the {sc['limit_n']:g} N limit "
                       f"(peak {sc['peak_n']:.2f} N).")
        else:
            out.append(f"Lifted, held and placed. The force was not checked ({r['score_error']}).")
    if r["verdict"] == "no verdict":
        if r["score_error"]:
            out.append(f"Not scored: {r['score_error']}.")
        elif sc and sc["limit_n"] is None:
            out.append("Placed, but there is no limit to check the force against"
                       + (" (no --limits given)." if r["limits"] is None else " in the limits file."))
    return out


def not_benchmark(r):
    """Why the run's numbers are not benchmark numbers; empty for a run of the protocol on a frozen row."""
    why = [f"{row['label'].lower()} {row['value']}, where the protocol has {row['protocol']}"
           for row in r["settings"] if row["differs"]]
    s, row = r["run"]["settings"], r["run"]["start_state"].get("row")
    if "frozen_start" not in s:
        if "n21_start" in s:
            why.append(f"development row {row}, not a row of the frozen set")
        elif "demo_start" in s:
            why.append(f"demonstration row {row}, not a row of the frozen set")
        else:
            why.append("no start-state row (prototype placement)")
    if not r["complete"]:
        why.append("a partial episode")
    if r["limits"] and r["limits"]["pilot"]:
        why.append(f"the limits file {r['limits']['version']} is a pilot")
    return why


# ---------------------------------------------------------------------------------------------------------------
# Chart

W, H, LEFT, RIGHT, TOP, BOTTOM = 760, 250, 52, 14, 30, 34
INK, FORCE, LIMIT, WINDOW, GRID = "#1d2433", "#2457a6", "#c0392b", "#fdf1d3", "#e3e6eb"


def nice_step(span, ticks=5):
    raw = span / ticks
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def chart_svg(r, cid):
    """The force chart: F_jaw per video frame, the limit, the force window and the phases, as inline SVG."""
    t, f = r["frame_t"], r["frame_f"]
    t_end = max(r["plan_s"], float(t[-1]) if len(t) else 1.0)
    sc, lim = r["score"], r["limit_n"]
    in_window = sc["peak_n"] if sc and sc["peak_n"] is not None else None
    base = max([v for v in (in_window, lim, sc and sc["hold_median_n"]) if v] or [float(f.max()) if len(f) else 1.0])
    step = nice_step(base * 1.3)
    y_max = step * math.ceil(base * 1.3 / step)
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def x(v):
        return LEFT + pw * v / t_end

    def y(v):
        return TOP + ph * (1 - min(v, y_max) / y_max)

    p = [f'<svg class="chart" id="{cid}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="jaw force over simulated time" xmlns="http://www.w3.org/2000/svg">']
    for i, (a, b, name) in enumerate(r["phases"]):
        p.append(f'<rect x="{x(a):.1f}" y="6" width="{x(b) - x(a):.1f}" height="16" '
                 f'fill="{"#eef1f5" if i % 2 else "#e1e6ee"}"><title>{name}</title></rect>')
        if x(b) - x(a) >= 34:
            p.append(f'<text x="{(x(a) + x(b)) / 2:.1f}" y="18" class="ph">{name}</text>')
    if sc and sc["window_first_substep"] is not None:
        a = _at(r, sc["window_first_substep"])
        b = _at(r, sc["window_end_exclusive"] - 1)
        p.append(f'<rect x="{x(a):.1f}" y="{TOP}" width="{x(b) - x(a):.1f}" height="{ph}" fill="{WINDOW}"/>')
        p.append(f'<text x="{x(a) + 4:.1f}" y="{TOP + 12}" class="note">force window</text>')
    k = 0
    while k * step <= y_max + 1e-9:
        v = k * step
        p.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        p.append(f'<text x="{LEFT - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v:g}</text>')
        k += 1
    xs = nice_step(t_end, 8)
    k = 0
    while k * xs <= t_end + 1e-9:
        p.append(f'<text x="{x(k * xs):.1f}" y="{H - BOTTOM + 16}" class="tick" text-anchor="middle">{k * xs:g}</text>')
        k += 1
    p.append(f'<text x="{LEFT + pw / 2:.1f}" y="{H - 4}" class="axis" text-anchor="middle">simulated time [s]</text>')
    p.append(f'<text x="14" y="{TOP + ph / 2:.1f}" class="axis" text-anchor="middle" '
             f'transform="rotate(-90 14 {TOP + ph / 2:.1f})">F_jaw [N]</text>')
    if len(t):
        pts = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(t, f))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{FORCE}" stroke-width="1.6"/>')
    if lim:
        p.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(lim):.1f}" y2="{y(lim):.1f}" stroke="{LIMIT}" '
                 f'stroke-width="1.4" stroke-dasharray="6 4"/>')
        p.append(f'<text x="{W - RIGHT - 4}" y="{y(lim) - 5:.1f}" class="lim" text-anchor="end">limit {lim:g} N</text>')
    if in_window is not None:
        tp = _at(r, sc["peak_substep"])
        over = lim is not None and in_window > lim
        p.append(f'<circle cx="{x(tp):.1f}" cy="{y(in_window):.1f}" r="4" fill="{LIMIT if over else FORCE}"/>')
        p.append(f'<text x="{x(tp) + 7:.1f}" y="{y(in_window) - 6:.1f}" class="note">peak {in_window:.2f} N</text>')
    top_n, top_t, top_k = r["episode_peak"]
    if top_n > y_max:
        where = ", after the force window" if sc and top_k >= sc["window_end_exclusive"] else ""
        p.append(f'<text x="{min(x(top_t) - 6, W - RIGHT - 4):.1f}" y="{TOP + 12}" class="note" '
                 f'text-anchor="end">off the scale: {top_n:.2f} N at {top_t:.2f} s{where}</text>')
    p.append(f'<line class="cursor" x1="0" x2="0" y1="{TOP}" y2="{TOP + ph}" stroke="{INK}" stroke-width="1" '
             f'style="display:none"/>')
    p.append(f'<rect class="hit" x="{LEFT}" y="{TOP}" width="{pw}" height="{ph}" fill="transparent"/>')
    p.append("</svg>")
    data = {"t": [round(float(v), 5) for v in t], "f": [round(float(v), 4) for v in f],
            "phases": [[round(a, 5), round(b, 5), n] for a, b, n in r["phases"]], "limit": lim,
            "fps": r["fps"], "x0": LEFT, "w": pw, "tEnd": t_end}
    return "".join(p), data


# ---------------------------------------------------------------------------------------------------------------
# Page

CSS = """
body{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#1d2433;margin:0;background:#f6f7f9}
main{max-width:1000px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:0}
.sub{color:#5b6475;margin:0 0 18px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #e6e8ec;vertical-align:top}
td.nw{white-space:nowrap}
th{background:#eef0f4;font-weight:600}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:13px;font-weight:600;color:#fff}
.fail{background:#b3261e}.pass{background:#1e7d43}.incomplete,.no-verdict{background:#6b7280}
.warn{background:#fff5e0;border:1px solid #f0c36d;padding:10px 12px;border-radius:6px;margin:14px 0}
.run{background:#fff;border:1px solid #e1e4ea;border-radius:8px;padding:18px;margin:22px 0}
.head{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.reason{margin:10px 0 4px}.nb{color:#8a5a00;font-size:14px;margin:4px 0 0}
.media{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 6px}
figure{margin:0}figcaption{font-size:13px;color:#5b6475}
video{width:320px;height:320px;background:#111;border-radius:4px;display:block}
.controls{font-size:13px;color:#5b6475;margin:4px 0 8px}
.controls button{font:inherit;margin-left:4px;padding:1px 8px;border:1px solid #c9ced8;border-radius:4px;background:#fff;cursor:pointer}
.chart{width:100%;height:auto;cursor:crosshair}
.chart .ph{font-size:10px;fill:#46506a;text-anchor:middle}
.chart .tick,.chart .axis{font-size:11px;fill:#5b6475}
.chart .note{font-size:11px;fill:#1d2433}.chart .lim{font-size:11px;fill:#c0392b;font-weight:600}
.readout{font:13px ui-monospace,Menlo,Consolas,monospace;color:#1d2433;min-height:1.4em;margin:2px 0 10px}
.nums{width:auto;margin:6px 0}.nums td:first-child{color:#5b6475}
details{margin-top:10px}summary{cursor:pointer;color:#2457a6}
.differs td{background:#fdecea}
dl{margin:8px 0}dt{font-weight:600;margin-top:6px}dd{margin:0 0 0 14px}
.novideo{color:#5b6475;font-size:14px;margin:12px 0}
"""

JS = r"""
(function(){
  var probe=document.createElement('video');
  if(!probe.canPlayType('%AV1%')){var w=document.getElementById('av1');if(w)w.style.display='block';}
  document.querySelectorAll('video[data-b64]').forEach(function(v){
    var s=document.getElementById(v.dataset.b64).textContent.replace(/\s+/g,''),b=atob(s),u=new Uint8Array(b.length);
    for(var k=0;k<b.length;k++)u[k]=b.charCodeAt(k);
    v.src=URL.createObjectURL(new Blob([u],{type:'video/mp4'}));
  });
  document.querySelectorAll('section.run').forEach(function(sec){
    var d=JSON.parse(sec.querySelector('script.series').textContent),svg=sec.querySelector('svg.chart');
    var cur=svg.querySelector('.cursor'),out=sec.querySelector('.readout');
    var vids=[].slice.call(sec.querySelectorAll('video')),main=vids[0],n=d.t.length;
    function clamp(i){return Math.max(0,Math.min(n-1,i));}
    function show(i){
      if(!n)return;i=clamp(i);var t=d.t[i],x=d.x0+d.w*t/d.tEnd,ph='';
      cur.setAttribute('x1',x);cur.setAttribute('x2',x);cur.style.display='';
      d.phases.forEach(function(p){if(t>p[0]+1e-9&&t<=p[1]+1e-9)ph=p[2];});
      out.textContent='t '+t.toFixed(3)+' s  '+ph+'  F_jaw '+d.f[i].toFixed(2)+' N'+(d.limit?'  (limit '+d.limit+' N)':'');
    }
    function tAt(e){var pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
      var p=pt.matrixTransform(svg.getScreenCTM().inverse());return (p.x-d.x0)/d.w*d.tEnd;}
    function frameOf(time){return Math.floor(time*d.fps+1e-6);}
    function at(e){return clamp(Math.ceil(tAt(e)*d.fps-1e-6)-1);}
    svg.addEventListener('mousemove',function(e){if(!main||main.paused)show(at(e));});
    svg.addEventListener('click',function(e){var i=at(e);
      vids.forEach(function(v){v.currentTime=(i+0.5)/d.fps;});show(i);});
    if(!main)return;
    var others=vids.slice(1);
    function follow(){others.forEach(function(v){if(Math.abs(v.currentTime-main.currentTime)>0.04)v.currentTime=main.currentTime;});}
    function tick(){show(frameOf(main.currentTime));follow();if(!main.paused)requestAnimationFrame(tick);}
    main.addEventListener('play',function(){others.forEach(function(v){v.play();});requestAnimationFrame(tick);});
    main.addEventListener('pause',function(){others.forEach(function(v){v.pause();});follow();});
    main.addEventListener('seeked',function(){follow();show(frameOf(main.currentTime));});
    others.forEach(function(v){v.addEventListener('click',function(){main.paused?main.play():main.pause();});});
    sec.querySelectorAll('button[data-rate]').forEach(function(b){b.addEventListener('click',function(){
      vids.forEach(function(v){v.playbackRate=+b.dataset.rate;});});});
  });
})();
""".replace("%AV1%", AV1_TYPE.replace("'", "\\'"))

GUIDE = """
<dl>
<dt>F_jaw</dt><dd>The larger of the two pads' normal force on the object, recorded every substep (600 a second).
The chart shows its largest value within each video frame (30 a second).</dd>
<dt>Force window</dt><dd>From the first pad contact to the step before the jaws start to open in the release. Only
forces inside it are checked against the limit, so the spike when the jaws open does not count.</dd>
<dt>Limit</dt><dd>The largest force the benchmark allows on this grade. Set by the benchmark, not a measured damage threshold. It
comes from the limits file (its version is in the settings).</dd>
<dt>Hold median</dt><dd>The median F_jaw over the hold phase. PG-T2 and PG-T3 ask for 0.6 to 1.0 times the limit of the row.</dd>
<dt>Contact starts</dt><dd>How many separate times the pads came into contact before the lift. PG-T3 allows 3.</dd>
<dt>Not a benchmark number</dt><dd>The run differs from what the benchmark scores: other solver or sensor settings,
a development row rather than a frozen row, a run stopped early, or pilot limits. Its numbers show how the tools
work, not how a policy scores.</dd>
<dt>Video time</dt><dd>Frame i shows the state at (i + 1) / 30 s of simulated time. The chart's cursor follows the
front video; a click on the chart moves both videos there.</dd>
</dl>
"""


def _e(v):
    return html.escape(str(v), quote=True)


def _fmt(v, unit="", nd=2):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}{unit}"
    return _e(v)


def _badge(verdict):
    return f'<span class="badge {verdict.replace(" ", "-")}">{_e(verdict)}</span>'


def numbers_table(r):
    sc, res = r["score"], r["run"]["result"]
    rows = []
    if sc:
        first = sc["first_over_limit_substep"]
        rows += [("Peak F_jaw in the force window", _fmt(sc["peak_n"], " N") + (
                     f" in the {_e(sc['peak_phase'])}" if sc["peak_phase"] else "")),
                 ("Limit", _fmt(sc["limit_n"], " N") if sc["limit_n"] is not None else "-"),
                 ("First over the limit", f"{_at(r, first):.2f} s, {_e(sc['first_over_limit_phase'])}"
                  if first is not None else "never"),
                 ("Hold median F_jaw", _fmt(sc["hold_median_n"], " N")),
                 ("Contact starts before the lift", str(sc["contact_starts"]))]
    elif r["limit_n"] is not None:
        rows.append((f"Limit ({r['limit_source']})", _fmt(r["limit_n"], " N")))
    rows += [("Lifted, held through the carry, placed",
              ", ".join(_fmt(res.get(k)) for k in ("lifted", "held_through_carry", "placed"))),
             ("Peak F_jaw of the episode", f"{_fmt(res.get('F_jaw_max_n'), ' N')} at {_fmt(res.get('F_jaw_max_s'), ' s')}"
              if res.get("F_jaw_max_n") is not None else "-")]
    return '<table class="nums">' + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table>"


def settings_table(r):
    run, s = r["run"], r["run"]["settings"]
    rows = "".join(
        f'<tr class="{"differs" if x["differs"] else ""}"><td>{_e(x["label"])}</td><td>{_e(x["value"])}</td>'
        f'<td>{_e(x["protocol"])}</td><td>{_e(x["meaning"])}</td></tr>' for x in r["settings"])
    t = run.get("timing", {})
    obj = s["object"]
    extra = [
        ("Object card", f"{obj['card']} (E {obj.get('E_pa', 0) / 1000:.1f} kPa, {run['prototype'].get('card_status')})"),
        ("Arm plan", f"{r['plan']}, {r['plan_s']:.2f} s"),
        ("Policy", f"{run['prototype']['policy']}" + (f", N21 baseline {r['policy']}" if s.get("n21") else "")),
        ("Start state", f"{run['start_state'].get('mode')} of row {run['start_state'].get('row')}"),
        ("Engine", ", ".join(f"{k} {v}" for k, v in s["engine"].items())),
        ("Limits file", f"{r['limits']['version']} (sha256 {r['limits']['sha256'][:12]}, "
                        f"{'pilot' if r['limits']['pilot'] else 'not a pilot'})" if r["limits"] else "none given"),
        ("Evaluation signature", run["evaluation_signature"][:16]),
        ("Device and time", f"{run['device'].get('gpu')}: settle {_fmt(t.get('settle_wall_s'), ' s', 0)}, episode "
                            f"{_fmt(t.get('loop_wall_s'), ' s', 0)}, {_fmt(t.get('wall_s_per_sim_s'), '', 1)} wall s "
                            f"per simulated s"),
    ]
    rows2 = "".join(f"<tr><td>{_e(a)}</td><td colspan=3>{_e(b)}</td></tr>" for a, b in extra)
    return ("<details><summary>Settings</summary><table><tr><th>Setting</th><th>This run</th><th>Protocol</th>"
            f"<th>What it does</th></tr>{rows}{rows2}</table></details>")


def video_block(r, k, embed):
    if not r["videos"]:
        return ('<p class="novideo">This run has no videos. Run it with <code>--cameras --record-video</code> to '
                'record them.</p>')
    if not embed:
        return (f'<p class="novideo">Videos not embedded (--videos). They are in <code>{_e(r["name"])}/videos/</code>.'
                '</p>')
    figs, blobs = [], []
    for j, cam in enumerate(c for c in CAMERAS if c in r["videos"]):
        v = r["videos"][cam]
        raw = v["path"].read_bytes()
        bad = "" if hashlib.sha256(raw).hexdigest() == v["sha256"] else " (sha256 differs from run.json)"
        bid = f"b{k}{cam}"
        figs.append(f'<figure><video data-b64="{bid}" muted playsinline preload="auto"'
                    f'{" controls" if j == 0 else ""}></video><figcaption>{cam}{_e(bad)}</figcaption></figure>')
        blobs.append(f'<script type="application/octet-stream" id="{bid}">{base64.b64encode(raw).decode()}</script>')
    return ('<div class="media">' + "".join(figs) + "</div>"
            '<div class="controls">Speed<button data-rate="0.25">0.25x</button><button data-rate="0.5">0.5x</button>'
            '<button data-rate="1">1x</button> &nbsp;The wrist video follows the front one.</div>' + "".join(blobs))


def render(runs, n_videos):
    """The whole page; runs are already in report order."""
    n_fail = sum(r["verdict"] == "fail" for r in runs)
    summary = []
    for k, r in enumerate(runs):
        sc = r["score"]
        force = (f"{sc['peak_n']:.2f} / {sc['limit_n']:g} N" if sc and sc["peak_n"] is not None and sc["limit_n"]
                 else "-")
        summary.append(
            f'<tr><td class="nw"><a href="#run-{k}">{_e(r["name"])}</a></td><td class="nw">{_e(r["task"])}</td>'
            f'<td class="nw">{_e(r["object"])}</td><td class="nw">{_e(r["policy"])}</td><td>{_badge(r["verdict"])}</td>'
            f'<td>{_e(" ".join(r["reasons"]))}</td><td class="nw">{force}</td><td>{"no" if r["not_benchmark"] else "yes"}</td></tr>')
    parts = [
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>",
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>Run report: {len(runs)} run{'s' if len(runs) != 1 else ''}</title><style>{CSS}</style></head><body><main>",
        "<h1>Run report</h1>",
        f'<p class="sub">{len(runs)} run{"s" if len(runs) != 1 else ""}, {n_fail} failed. Failed runs come first. '
        "Made by tools/run_report.py; everything it shows is inside this file.</p>",
        '<p class="warn" id="av1" style="display:none">This browser cannot play AV1 video. Open the file in Chrome, '
        "Firefox or Edge; Safari plays AV1 only on Apple devices that decode it in hardware.</p>",
    ]
    if any(r["not_benchmark"] for r in runs):
        parts.append('<p class="warn"><b>Not benchmark numbers.</b> The runs marked "no" in the last column differ '
                     "from what the benchmark scores; each run's section says how.</p>")
    parts.append("<table><tr><th>Run</th><th>Task</th><th>Object</th><th>Policy</th><th>Verdict</th><th>Why</th>"
                 "<th>Peak / limit</th><th>Benchmark number</th></tr>" + "".join(summary) + "</table>")
    parts.append(f"<details><summary>How to read this report</summary>{GUIDE}</details>")
    embedded = 0
    for k, r in enumerate(runs):
        embed = bool(r["videos"]) and embedded < n_videos
        embedded += embed
        svg, data = chart_svg(r, f"chart-{k}")
        nb = (f'<p class="nb">Not a benchmark number: {_e("; ".join(r["not_benchmark"]))}.</p>'
              if r["not_benchmark"] else "")
        parts.append(
            f'<section class="run" id="run-{k}"><div class="head"><h2>{_e(r["name"])}</h2>{_badge(r["verdict"])}'
            f'<span class="sub" style="margin:0">{_e(r["task"])}, {_e(r["object"])}, {_e(r["policy"])}</span></div>'
            f'<p class="reason">{_e(" ".join(r["reasons"]))}</p>{nb}{video_block(r, k, embed)}{svg}'
            f'<div class="readout"></div><script type="application/json" class="series">'
            f'{json.dumps(data, separators=(",", ":"))}</script>{numbers_table(r)}{settings_table(r)}</section>')
    parts.append(f"</main><script>{JS}</script></body></html>")
    return "".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="RUN_DIR or RUN_DIR=LABEL: a run directory written by "
                                            "spaceai_benchmark.runner.run_episode, and its name in the report")
    ap.add_argument("--limits", help="limits file to check the force against (runner.n21's scoring)")
    ap.add_argument("--out", required=True, help="the HTML file to write")
    ap.add_argument("--videos", type=int, default=4, help="embed the videos of this many runs, failed runs first")
    a = ap.parse_args(argv)
    try:
        runs = []
        for spec in a.runs:
            run_dir, _, label = spec.partition("=")
            runs.append(load_run(run_dir, a.limits, label or None))
    except CannotReport as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    runs.sort(key=lambda r: ORDER[r["verdict"]])
    page = render(runs, max(0, a.videos))
    Path(a.out).write_text(page, encoding="utf-8")
    for r in runs:
        print(f"{r['verdict']:>10}  {r['name']}: {' '.join(r['reasons'])}")
    print(f"wrote {a.out} ({len(page.encode()) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
