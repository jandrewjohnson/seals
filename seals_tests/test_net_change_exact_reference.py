"""allocate_net_change against the exact best whole-pixel answer, found by trying every assignment of a tiny coarse cell.

One coarse cell of 3 x 3 pixels, 3 classes and at most 8 pixels that may change, so every assignment can be listed: each such pixel keeps
its class or becomes a class it may become. That is at most 3 ** 8 = 6561 assignments. The rules of the feasible set are the allocator's
own: only a class whose request is negative gives pixels, only a class whose request is positive takes them, a pixel outside valid stays,
and a pixel becomes only a class whose score there is a usable number (seals_utils.suitability_scores, not 0 and not the -999999999 flag).

Two references are computed on that set, and kept apart:
- best_l1_ha: the smallest sum over classes of |realized net hectares - requested net hectares|, over every assignment. This is the best any
  whole-pixel net allocation of this cell can do.
- best_l1_ha_at_counts: the same minimum over the assignments that also move exactly the pixel counts the allocator moved. It is a
  reference for the placement given those counts, and it is not a global optimum.

The tests check bookkeeping and lower bounds only: the map stays in the feasible set, the report's residuals are the map's, and no
allocation beats the exact minimum. They do not require the allocator to reach the minimum. Where it does not, exact_reference_rows reports
the avoidable gap. The areas are dyadic fractions, so every sum below is exact in floating point.
"""
import itertools

import numpy as np
import pytest

from seals import seals_utils

CLASS_IDS = np.array([1, 2, 3])
RULES = ('proportional', 'proportional_capacity', 'proportional_joint_rounding', 'historical_joint_rounding')
# Pooled gross transitions for historical_joint_rounding, row class to column class. Class 1 went mostly to 3, class 2 mostly to 1.
HISTORY_HA = np.array([[0.0, 1.0, 9.0], [6.0, 0.0, 2.0], [3.0, 3.0, 0.0]])
SUITABILITY = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4], [0.3, 0.2, 0.1]])

def case(name, start, request, ha=None, valid=None, forbidden=None):
    """One fixture. forbidden maps a class id to a 3 x 3 mask of pixels that may not become that class."""
    start = np.array(start, dtype=np.int64)
    return {'name': name, 'start': start, 'request': np.array(request, dtype=float), 'ha': np.ones((3, 3)) if ha is None else np.array(ha, float),
            'valid': np.ones((3, 3), np.int64) if valid is None else np.array(valid, np.int64), 'forbidden': forbidden or {}}

UNEQUAL = [[1.0, 2.0, 0.5], [1.5, 1.0, 0.25], [0.75, 1.0, 2.0]]
CASES = [
    case('equal_area_exact', [[1, 1, 1], [1, 2, 2], [3, 3, 3]], [-2.0, 2.0, 0.0]),
    case('unequal_area_exact', [[1, 1, 1], [1, 2, 2], [3, 3, 3]], [-2.5, 2.5, 0.0], ha=UNEQUAL),
    case('unequal_area_two_receivers', [[1, 1, 1], [1, 1, 2], [3, 3, 3]], [-3.5, 2.5, 1.0], ha=UNEQUAL),
    case('unequal_area_two_donors', [[1, 1, 1], [2, 2, 2], [3, 3, 3]], [-1.5, -1.25, 2.75], ha=UNEQUAL),
    case('impossible_whole_pixel', [[1, 1, 1], [1, 2, 2], [3, 3, 3]], [-1.5, 1.5, 0.0]),
    case('constrained_eligibility', [[1, 1, 1], [1, 2, 2], [3, 3, 3]], [-3.0, 3.0, 0.0], forbidden={2: np.array([[1, 1, 0], [0, 0, 0], [0, 0, 0]])}),
    case('constrained_two_receivers', [[1, 1, 1], [1, 1, 2], [3, 3, 3]], [-3.0, 2.0, 1.0], ha=UNEQUAL,
         forbidden={2: np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]]), 3: np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0]])}),
    case('protected_cells', [[1, 1, 1], [1, 2, 2], [3, 3, 3]], [-2.0, 2.0, 0.0], ha=UNEQUAL, valid=[[0, 0, 1], [1, 1, 1], [1, 1, 1]]),
    case('zero_request_class', [[1, 1, 2], [2, 2, 2], [3, 3, 3]], [-1.0, 0.0, 1.0], ha=UNEQUAL),
    case('loss_above_movable_stock', [[1, 1, 2], [2, 2, 2], [3, 3, 3]], [-4.0, 0.0, 4.0], valid=[[1, 0, 1], [1, 1, 1], [1, 1, 1]]),
]

def layers_for(fixture):
    """One additive suitability layer, then one multiplicative layer per class that zeroes that class's score on its forbidden pixels."""
    layers = [SUITABILITY] + [fixture['forbidden'].get(int(i), np.zeros((3, 3))).astype(float) for i in CLASS_IDS]
    coefficients = np.ones((3, 4))
    for k in range(3):
        coefficients[k, 1 + k] = 0.0
    return np.array(layers), coefficients, np.array([2, 1, 1, 1])

def allocate(fixture, rule):
    layers, coefficients, types = layers_for(fixture)
    history = HISTORY_HA if rule == 'historical_joint_rounding' else None
    return seals_utils.allocate_net_change(fixture['request'].reshape(3, 1, 1), fixture['start'], layers, coefficients, types, fixture['valid'],
                                           CLASS_IDS, fixture['ha'], rule, history_ha=history)

def options_per_pixel(fixture):
    """The classes each pixel may end as, in the feasible set the allocator works on. A pixel that may not change has only its own class."""
    layers, coefficients, types = layers_for(fixture)
    scores = seals_utils.suitability_scores(layers, coefficients, types)
    eligible = (scores != 0) & (scores > -999999999.0)
    request, start = fixture['request'], fixture['start']
    options = []
    for r, c in itertools.product(range(3), range(3)):
        own = int(start[r, c])
        k = int(np.flatnonzero(CLASS_IDS == own)[0])
        choices = [own]
        if fixture['valid'][r, c] == 1 and request[k] < 0:
            choices += [int(i) for j, i in enumerate(CLASS_IDS) if request[j] > 0 and eligible[j, r, c]]
        options.append(choices)
    return options

def residuals(fixture, final):
    """Realized minus requested net hectares, one per class, never summed with signs."""
    ha, start = fixture['ha'], fixture['start']
    return np.array([ha[final == i].sum() - ha[start == i].sum() for i in CLASS_IDS]) - fixture['request']

def pixel_count_changes(fixture, final):
    return tuple(int((final == i).sum() - (fixture['start'] == i).sum()) for i in CLASS_IDS)

def exact_minimum(fixture, counts=None):
    """Smallest sum of |residual| over every feasible assignment, or over those with these pixel count changes. Returns (l1, max, vector)."""
    options = options_per_pixel(fixture)
    assert sum(len(o) > 1 for o in options) <= 8 and np.prod([len(o) for o in options]) <= 3 ** 8
    best = None
    for choice in itertools.product(*options):
        final = np.array(choice).reshape(3, 3)
        if counts is not None and pixel_count_changes(fixture, final) != counts:
            continue
        vector = residuals(fixture, final)
        l1 = float(np.abs(vector).sum())
        if best is None or l1 < best[0]:
            best = (l1, float(np.abs(vector).max()), vector)
    return best

def in_feasible_set(fixture, final):
    options = options_per_pixel(fixture)
    return all(int(final.flat[k]) in options[k] for k in range(9))

def exact_reference_rows(cases=CASES, rules=RULES):
    """One row per case and rule: the allocator's residuals beside both exact references, and the avoidable gap. Used by the evidence table."""
    rows = []
    for fixture in cases:
        best = exact_minimum(fixture)
        for rule in rules:
            diagnostics = []
            layers, coefficients, types = layers_for(fixture)
            history = HISTORY_HA if rule == 'historical_joint_rounding' else None
            final, report = seals_utils.allocate_net_change(fixture['request'].reshape(3, 1, 1), fixture['start'], layers, coefficients, types,
                                                            fixture['valid'], CLASS_IDS, fixture['ha'], rule, history_ha=history, diagnostics=diagnostics)
            vector = residuals(fixture, final)
            at_counts = exact_minimum(fixture, pixel_count_changes(fixture, final))
            status = diagnostics[0].get('status', 'ok')
            rows.append({'case': fixture['name'], 'rule': rule, 'status': status, 'l1_ha': float(np.abs(vector).sum()),
                         'max_abs_ha': float(np.abs(vector).max()), 'residual_vector_ha': ' '.join('%g' % v for v in vector),
                         'best_l1_ha': best[0], 'best_max_abs_ha': best[1], 'best_residual_vector_ha': ' '.join('%g' % v for v in best[2]),
                         'best_l1_ha_at_counts': at_counts[0], 'avoidable_gap_ha': float(np.abs(vector).sum()) - best[0],
                         'placement_gap_at_counts_ha': float(np.abs(vector).sum()) - at_counts[0], 'all_met': bool(report['met'].all())})
    return rows

@pytest.mark.parametrize('rule', RULES)
@pytest.mark.parametrize('fixture', CASES, ids=[c['name'] for c in CASES])
def test_allocation_stays_feasible_and_never_beats_the_exact_minimum(fixture, rule):
    final, report = allocate(fixture, rule)
    assert in_feasible_set(fixture, final), 'a pixel changed that may not, or became a class it may not'
    vector = residuals(fixture, final)
    best = exact_minimum(fixture)
    at_counts = exact_minimum(fixture, pixel_count_changes(fixture, final))
    assert np.abs(vector).sum() >= best[0]
    assert at_counts is not None and best[0] <= at_counts[0] <= np.abs(vector).sum()
    # The report is the map's own bookkeeping, against the original request.
    assert np.array_equal(report['requested_ha'].to_numpy(), fixture['request'])
    assert np.allclose(report['residual_ha'].to_numpy(), vector, rtol=0, atol=1e-12)
    met = report['met'].to_numpy()
    assert np.all(np.abs(vector[met]) <= report['tolerance_ha'].to_numpy()[met] + 1e-6)
    assert (report.loc[~report['met'], 'reason'] != '').all()

@pytest.mark.parametrize('fixture', CASES, ids=[c['name'] for c in CASES])
def test_exact_minimum_is_attained_and_zero_where_hectares_allow(fixture):
    """The enumeration itself: the minimum is reached by an assignment, and it is 0 exactly where some subset of pixels gives the request."""
    best = exact_minimum(fixture)
    assert best[0] == pytest.approx(np.abs(best[2]).sum(), abs=0)
    expected_zero = fixture['name'] in ('equal_area_exact', 'unequal_area_exact', 'unequal_area_two_receivers', 'unequal_area_two_donors',
                                        'protected_cells', 'zero_request_class')
    assert (best[0] == 0.0) == expected_zero

def test_a_whole_pixel_target_that_cannot_be_met_has_a_known_minimum():
    """-1.5 / +1.5 hectares on 1-hectare pixels: the best whole-pixel answer misses each class by half a hectare."""
    fixture = next(c for c in CASES if c['name'] == 'impossible_whole_pixel')
    best = exact_minimum(fixture)
    assert best[0] == 1.0 and best[1] == 0.5

def test_eligibility_limits_the_exact_minimum():
    """Two of the four forest pixels may not become cropland, so at most two of the three requested hectares can move."""
    fixture = next(c for c in CASES if c['name'] == 'constrained_eligibility')
    assert exact_minimum(fixture)[0] == 2.0

@pytest.mark.parametrize('rule', RULES)
def test_a_zero_request_class_keeps_every_pixel(rule):
    fixture = next(c for c in CASES if c['name'] == 'zero_request_class')
    final, _ = allocate(fixture, rule)
    assert np.array_equal(final == 2, fixture['start'] == 2)

@pytest.mark.parametrize('rule', RULES)
def test_protected_pixels_never_change(rule):
    fixture = next(c for c in CASES if c['name'] == 'protected_cells')
    final, _ = allocate(fixture, rule)
    assert np.array_equal(final[fixture['valid'] == 0], fixture['start'][fixture['valid'] == 0])

@pytest.mark.parametrize('rule', ('proportional_joint_rounding', 'historical_joint_rounding'))
@pytest.mark.parametrize('fixture', CASES, ids=[c['name'] for c in CASES])
def test_a_refused_cell_is_unchanged_and_reports_every_nonzero_request(fixture, rule):
    diagnostics = []
    layers, coefficients, types = layers_for(fixture)
    history = HISTORY_HA if rule == 'historical_joint_rounding' else None
    final, report = seals_utils.allocate_net_change(fixture['request'].reshape(3, 1, 1), fixture['start'], layers, coefficients, types,
                                                    fixture['valid'], CLASS_IDS, fixture['ha'], rule, history_ha=history, diagnostics=diagnostics)
    if diagnostics[0]['status'] == 'ok':
        return
    assert np.array_equal(final, fixture['start'])
    nonzero = fixture['request'] != 0
    assert not report['met'].to_numpy()[nonzero].any()
    assert report['reason'].to_numpy()[nonzero].tolist() == [diagnostics[0]['status']] * int(nonzero.sum())

@pytest.mark.parametrize('seed', range(12))
@pytest.mark.parametrize('rule', RULES)
def test_random_small_cells_stay_feasible_and_above_the_exact_minimum(seed, rule):
    """Seeded random 3 x 3 cells with dyadic areas and random eligibility: bookkeeping and lower bound only."""
    fixture = random_case(seed)
    final, report = allocate(fixture, rule)
    assert in_feasible_set(fixture, final)
    vector = residuals(fixture, final)
    assert np.abs(vector).sum() >= exact_minimum(fixture)[0]
    assert np.allclose(report['residual_ha'].to_numpy(), vector, rtol=0, atol=1e-12)

def random_case(seed):
    """A random 3-class cell: dyadic pixel areas, one or two donors, a request in quarter hectares that balances, random forbidden pixels."""
    rng = np.random.default_rng(seed)
    start = rng.integers(1, 4, (3, 3))
    start.flat[:3] = [1, 2, 3]                       # every class present
    ha = rng.choice([0.25, 0.5, 1.0, 1.5, 2.0], (3, 3))
    valid = (rng.random((3, 3)) > 0.15).astype(np.int64)
    donors = [1] if rng.random() < 0.5 else [1, 2]
    receivers = [k for k in (2, 3) if k not in donors]
    request = np.zeros(3)
    for d in donors:
        stock = ha[start == d].sum()
        request[d - 1] = -np.floor(stock * rng.uniform(0.2, 0.8) * 4) / 4
    total = -request.sum()
    if len(receivers) == 2:
        first = np.floor(total * rng.uniform(0.2, 0.8) * 4) / 4
        request[receivers[0] - 1], request[receivers[1] - 1] = first, total - first
    else:
        request[receivers[0] - 1] = total
    forbidden = {i: (rng.random((3, 3)) < 0.2).astype(int) for i in receivers}
    return case('random_%d' % seed, start, request, ha=ha, valid=valid, forbidden=forbidden)
