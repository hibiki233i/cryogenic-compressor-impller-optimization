"""CFX steady-state acceptance, review tier and bounded RES restart policy (no subprocesses).

Three outcomes, decided once when the solve finishes and recorded with the result:

* ``converged``: every required final RMS residual is below the strict threshold.
* ``review``: the whole restart budget was used, the run finished normally and every
  reported final RMS stays within ``ReviewPolicy.rms_limit``. The metrics are real
  CFX-Post values, but not an accepted result: they may train the surrogate with a
  reduced weight and never enter a Pareto front or the verified HV until a person
  accepts them.
* anything else is a numerical failure (``residual_unconverged``).
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import re
import statistics
import uuid

POLICY_VERSION = 1
REVIEW_POLICY_VERSION = 1
REQUIRED = {'U-Mom', 'V-Mom', 'W-Mom', 'P-Mass', 'H-Energy', 'K-TurbKE', 'O-TurbFreq'}
#: Loosest residual a person may be asked to accept. Results stuck in the 1e-4
#: decade still carry usable metrics; above 1e-3 the run is treated as failed.
REVIEW_RMS_MAX = 1e-3
#: Upper bound of the restart budget (the sibling blade project found that
#: unconverged runs reaching the target did so within about 1500-2000 iterations).
MAX_EXTRA_ITERATIONS = 2000
ITERATION = re.compile(r'^\s*OUTER\s+LOOP\s+ITERATION\s*=\s*(\d+)(?:\s*\(\s*(\d+)\s*\))?', re.M | re.I)
#: A normal stop on the iteration limit. CFX 2025 R1 prints the reason first
#: ("Run duration reached (Maximum number of outer iterations)"); older releases
#: describe the limit itself. A wall-clock or user stop matches neither.
LIMIT_STOP = (
    re.compile(r'maximum number of (?:time[- ]step |outer loop )?iterations.*?(?:reached|terminat)', re.I),
    re.compile(r'Run duration reached\s*\(\s*Maximum number of outer iterations\s*\)', re.I),
)


@dataclass(frozen=True)
class ReviewPolicy:
    """Which unconverged results are kept as provisional training labels.

    Not a physical input: it changes no computed value, only whether a finished,
    nearly converged result is discarded or kept for a person to judge.
    """
    enabled: bool = True
    rms_limit: float = REVIEW_RMS_MAX
    train_weight: float = 0.25
    history_window: int = 200

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError('cfx_review.enabled must be true or false')
        if (isinstance(self.rms_limit, bool) or not isinstance(self.rms_limit, (int, float))
                or not math.isfinite(self.rms_limit) or not 0 < self.rms_limit <= REVIEW_RMS_MAX):
            raise ValueError(f'cfx_review.rms_limit must be positive and <= {REVIEW_RMS_MAX:g}')
        if (isinstance(self.train_weight, bool) or not isinstance(self.train_weight, (int, float))
                or not math.isfinite(self.train_weight) or not 0 < self.train_weight <= 1):
            raise ValueError('cfx_review.train_weight must be in (0, 1]')
        if type(self.history_window) is not int or not 2 <= self.history_window <= 10000:
            raise ValueError('cfx_review.history_window must be an integer in [2, 10000]')

    @classmethod
    def from_value(cls, value) -> 'ReviewPolicy':
        """``None`` keeps the strict criterion: nothing is offered for review."""
        if value is None:
            return cls(enabled=False)
        if isinstance(value, ReviewPolicy):
            return value
        return cls(**dict(value))

    def to_dict(self) -> dict:
        return asdict(self)
NUMBER = re.compile(r'^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EDed][-+]?\d+)?$')
WALL = re.compile(r'A wall has been placed at portion\(s\) of an\s+(INLET|OUTLET)', re.I)
RATIO = re.compile(r'([\d.]+)%\s+of the faces,\s*([\d.]+)%\s+of the area', re.I)

def atomic_json(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_tail(path):
    with Path(path).open('rb') as stream:
        stream.seek(max(0, Path(path).stat().st_size - 1024 * 1024))
        return stream.read().decode('utf-8', errors='replace')

def solved_in_grams(out):
    """Whether the CCL echoed at the top of the OUT sets ``Mass Units = [g]``."""
    with Path(out).open('rb') as stream:
        head = stream.read(1024 * 1024).decode('utf-8', errors='replace')
    match = re.search(r'^\s*Mass Units\s*=\s*\[([^\]]+)\]', head, re.M)
    return match is not None and match[1].strip() == 'g'

def parse_iterations(text):
    starts = list(ITERATION.finditer(text)); blocks = []
    for i, match in enumerate(starts):
        chunk = text[match.end():starts[i+1].start() if i+1 < len(starts) else len(text)]
        rms, walls, pending, in_table = {}, {}, None, False
        for line in chunk.splitlines():
            if 'Equation' in line and 'RMS Res' in line:
                in_table = True
            if 'CFD Solver finished' in line or '======' in line:
                in_table = False
            cells = [c.strip() for c in line.split('|')]
            if in_table and len(cells) >= 7 and NUMBER.fullmatch(cells[2]):
                token = cells[3].replace('D', 'E').replace('d', 'e')
                try:
                    value = float(token)
                except ValueError:
                    value = float('nan')
                rms[cells[1]] = value if math.isfinite(value) else None
            if 'WARNING #' in line:
                pending = None
            boundary = WALL.search(line)
            if boundary:
                pending = boundary.group(1).lower()
            ratio = RATIO.search(line)
            if pending and ratio:
                walls[pending] = [float(ratio[1]), float(ratio[2])]
                pending = None
        blocks.append({'iteration':int(match[1]),
                       'run_iteration':int(match[2]) if match[2] else int(match[1]),
                       'rms':rms, 'walls':walls})
    return blocks

def _history(blocks, threshold, window):
    """Residual summary over the final ``window`` complete iterations (review warnings only)."""
    tables = [b['rms'] for b in blocks[-window:]
              if REQUIRED.issubset(b['rms']) and all(v is not None for v in b['rms'].values())]
    maxima = [max(table.values()) for table in tables]
    summary = {'requested_window': int(window), 'count': len(maxima)}
    if maxima:
        summary.update(max_rms={'min': min(maxima), 'median': statistics.median(maxima), 'max': max(maxima)},
                       above_threshold_count=sum(value >= threshold for value in maxima))
    return summary

def inspect_out(path, threshold=1e-4, wall_patience=3, history_window=200):
    text = read_tail(path)
    blocks = parse_iterations(text)
    last = blocks[-1] if blocks else {'iteration':None, 'run_iteration':None, 'rms':{}, 'walls':{}}
    complete = REQUIRED.issubset(last['rms']) and all(v is not None for v in last['rms'].values())
    maximum = max(last['rms'].values()) if complete else None
    tail = blocks[-wall_patience:]
    consecutive = len(tail) == wall_patience and all(b['iteration'] == tail[0]['iteration']+i for i,b in enumerate(tail))
    blocked = consecutive and any(all(b['walls'].get(side) == [100.,100.] for b in tail) for side in ('inlet','outlet'))
    finished = 'This run of the ANSYS CFX Solver has finished.' in text
    fatal = bool(re.search(r'FATAL OVERFLOW|floating point overflow|An error has occurred in cfx5solve',text,re.I))
    # The stop reason follows the final iteration; an earlier run's message must not count.
    starts = list(ITERATION.finditer(text))
    final = re.sub(r'\s+', ' ', text[starts[-1].end():] if starts else '')
    limit_stop = any(pattern.search(final) for pattern in LIMIT_STOP)
    return {**last, 'out':str(path), 'max_rms':maximum, 'complete':complete, 'finished':finished,
            'blocked':bool(blocked), 'fatal':fatal, 'threshold':threshold,
            'iteration_limit_stop':bool(limit_stop),
            'history':_history(blocks, threshold, int(history_window)),
            'accepted':bool(complete and finished and not blocked and not fatal and maximum < threshold)}

def review_evidence(evidence, policy):
    """Why an unconverged, budget-exhausted final table may still train the surrogate, or None.

    Every reported equation counts (turbulence included): the reviewer judges what
    the final table shows. A spike within the final history window does not block
    review; it is listed so the person sees it.
    """
    policy = ReviewPolicy.from_value(policy)
    if (not policy.enabled or evidence.get('accepted') or not evidence.get('complete')
            or not evidence.get('finished') or evidence.get('blocked') or evidence.get('fatal')):
        return None
    rms = evidence.get('rms') or {}
    threshold = float(evidence['threshold'])
    if not rms or any(value is None or not math.isfinite(value) for value in rms.values()):
        return None
    if max(rms.values()) > policy.rms_limit:
        return None
    above = {name: value for name, value in rms.items() if value >= threshold}
    warnings = ['Performance monitor history is not verified; final metrics alone do not prove stability.']
    history = evidence.get('history') or {}
    if history.get('max_rms', {}).get('max', 0) > policy.rms_limit:
        warnings.append('Residuals exceeded the review limit within the final history window.')
    if not evidence.get('iteration_limit_stop'):
        warnings.append('The final run did not report a normal iteration-limit stop.')
    if (evidence.get('walls') or {}):
        warnings.append('CFX placed temporary walls on an inlet/outlet boundary in the final iteration (backflow).')
    return {'policy_version': REVIEW_POLICY_VERSION, 'equations_above_threshold': above,
            'threshold': threshold, 'max_rms': max(rms.values()), 'warnings': warnings, **policy.to_dict()}

def latest_pair(directory):
    """The latest OUT must have its own RES. Never pair unrelated timestamps."""
    outs = sorted(Path(directory).glob('*.out'), key=lambda p:(p.stat().st_mtime_ns,p.name))
    if not outs:
        return None, None
    out = outs[-1]
    res = out.with_suffix('.res')
    return out, res if res.exists() else None

def legacy_restart_budget(directory):
    """Migrate the earlier DOE_resume script's explicit CCL iteration allocations."""
    attempts = []
    for out in sorted(Path(directory).glob('DOE_resume_*.out')):
        ccl = out.with_suffix('.ccl')
        if not ccl.exists():
            raise ValueError('Legacy restart OUT lacks its CCL budget: '+out.name)
        match = re.search(r'Maximum Number of Iterations\s*=\s*(\d+)',ccl.read_text(encoding='utf-8'),re.I)
        if not match:
            raise ValueError('Cannot recover legacy restart budget: '+out.name)
        attempts.append({'out':out.name,'iterations':int(match[1]),'migrated_from':'DOE_resume'})
    return {'policy_version':1,'extra_iterations_reserved':sum(a['iterations'] for a in attempts),'attempts':attempts}

def restart_ccl(out, iterations, threshold):
    with Path(out).open('r',encoding='utf-8',errors='replace') as stream:
        header = stream.read(2 * 1024 * 1024)
    flows = sorted(set(re.findall(r'^\s*FLOW:\s*(.+?)\s*$',header,re.M)))
    if len(flows) != 1:
        raise ValueError('Cannot uniquely identify FLOW in CFX OUT; refusing guessed restart CCL')
    return (f'FLOW: {flows[0]}\n  SOLVER CONTROL:\n    CONVERGENCE CONTROL:\n'
            f'      Maximum Number of Iterations = {int(iterations)}\n      Minimum Number of Iterations = 1\n'
            '    END\n    CONVERGENCE CRITERIA:\n      Residual Type = RMS\n'
            f'      Residual Target = {threshold * 0.1:.8g}\n    END\n  END\nEND\n')

def reject_result(directory, reason, evidence):
    """Preserve evidence but make previously extracted values unusable."""
    root = Path(directory)
    archive = root/'rejected_results'/uuid.uuid4().hex
    for name in ('CFX_Results.txt','CFX_Results.meta.json'):
        path = root/name
        if path.exists():
            archive.mkdir(parents=True,exist_ok=True)
            path.replace(archive/name)
    atomic_json(root/'CFX_INVALID.json', {'policy_version':POLICY_VERSION,'reason':reason,'evidence':evidence})
