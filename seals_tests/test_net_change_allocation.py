"""allocate_net_change: every class ends each coarse cell at its area plus its request, or the report says why not."""
import itertools

import numpy as np
import pytest

from seals import seals_cython_functions, seals_utils

RULES = ['proportional', 'proportional_capacity']


def allocate(request, lulc, layers, rule='proportional_capacity', coefficients=None, valid=None, ha=None, types=None):
    request = np.asarray(request, dtype=float)
    n = len(request)
    request = request.reshape(n, 1, 1) if request.ndim == 1 else request
    return seals_utils.allocate_net_change(
        request, lulc, layers, np.eye(n) if coefficients is None else coefficients, np.full(len(layers), 2) if types is None else types,
        np.ones(lulc.shape, np.int64) if valid is None else valid, np.arange(1, n + 1), np.ones(lulc.shape) if ha is None else ha, rule)


def areas(lulc, n, ha=None):
    ha = np.ones(lulc.shape) if ha is None else ha
    return np.array([ha[lulc == i].sum() for i in range(1, n + 1)])


def balanced_request(rng, lulc, n, ha, share=.4):
    """Gains and losses in whole cells of random classes, balanced, never above the stock."""
    stock = areas(lulc, n)
    losers = rng.permutation(n)[:n // 2]
    loss = np.zeros(n)
    loss[losers] = np.floor(stock[losers] * share)
    gainers = [k for k in range(n) if k not in losers]
    gain = np.zeros(n)
    gain[gainers] = rng.multinomial(int(loss.sum()), np.ones(len(gainers)) / len(gainers))
    return (gain - loss) * ha.mean()


@pytest.fixture
def square():
    return np.repeat([1, 2, 3, 4], 16).reshape(8, 8), np.random.default_rng(1).random((4, 8, 8)) + .01


@pytest.mark.parametrize('rule', RULES)
@pytest.mark.parametrize('seed', range(8))
def test_gains_and_losses_are_both_met(seed, rule):
    rng = np.random.default_rng(seed)
    n, lulc = 5, rng.integers(1, 6, (12, 12))
    layers = rng.random((n, 12, 12)) + .01
    cells = list(itertools.product(range(2), range(2)))
    request = np.stack([balanced_request(rng, lulc[r * 6:r * 6 + 6, c * 6:c * 6 + 6], n, np.ones(1)) for r, c in cells], axis=1).reshape(n, 2, 2)
    projected, report = allocate(request, lulc, layers, rule)
    for r, c in cells:
        block = np.s_[r * 6:r * 6 + 6, c * 6:c * 6 + 6]
        assert np.array_equal(areas(projected[block], n) - areas(lulc[block], n), request[:, r, c])
    assert report.met.all() and (report.reason == '').all() and len(report) == 4 * n


def test_two_losing_classes_each_pay_their_own_request(square):
    lulc, layers = square
    projected, _ = allocate([0, 3, -1, -2], lulc, layers)
    assert (projected[lulc == 3] != 3).sum() == 1 and (projected[lulc == 4] != 4).sum() == 2


def test_a_class_with_no_request_is_left_alone_however_suitable_its_cells(square):
    lulc, layers = square
    layers[1, 0:2] = 100
    projected, _ = allocate([0, 4, -4, 0], lulc, layers)
    assert (projected[(lulc == 1) | (lulc == 4)] == lulc[(lulc == 1) | (lulc == 4)]).all()


def test_a_class_that_gains_gives_up_no_land(square):
    lulc, layers = square
    layers[1, lulc == 1] = 100
    projected, report = allocate([4, 4, -8, 0], lulc, layers)
    assert (projected[lulc == 1] == 1).all() and (projected[lulc == 2] == 2).all() and report.met.all()


def test_competing_gains_share_the_cells_of_one_class(square):
    lulc, layers = square
    projected, report = allocate([8, 8, -16, 0], lulc, layers)
    assert report.met.all() and not (projected == 3).any()


def test_zero_request_changes_nothing(square):
    lulc, layers = square
    projected, report = allocate([0, 0, 0, 0], lulc, layers)
    assert np.array_equal(projected, lulc) and report.met.all()


@pytest.mark.parametrize('rule', RULES)
def test_unequal_cell_areas_end_within_one_cell(rule):
    """Cell area falls by 40 percent down the tile, so counts from the mean area miss the hectares by far more than a cell."""
    rng = np.random.default_rng(4)
    n, size = 4, 40
    ha = np.repeat(np.linspace(1.0, .6, size), size).reshape(size, size)
    lulc = rng.integers(1, n + 1, (size, size))
    layers = np.repeat(np.linspace(0, 1, size), size).reshape(1, size, size) * np.ones((n, 1, 1)) + rng.random((n, size, size)) * .1 + .01
    request = np.array([120., 60., -100., -80.])
    projected, report = allocate(request, lulc, layers, rule, ha=ha)
    assert report.met.all()
    assert np.abs(areas(projected, n, ha) - areas(lulc, n, ha) - request).max() <= ha.max()


def test_an_unbalanced_request_places_the_smaller_total_and_is_reported(square):
    lulc, layers = square
    projected, report = allocate([6, 0, -4, 0], lulc, layers)
    assert (projected != lulc).sum() == 4
    assert set(report.loc[~report.met, 'reason']) == {'request does not balance'} and report.loc[report.class_id == 1, 'residual_ha'].item() == -2


def test_a_loss_above_the_stock_is_reported_and_the_stock_is_not_exceeded(square):
    lulc, layers = square
    projected, report = allocate([20, 0, -20, 0], lulc, layers)
    assert (projected == 3).sum() == 0 and (projected != lulc).sum() == 16
    unmet = report[~report.met].set_index('class_id').reason.to_dict()
    assert unmet == {1: 'impossible with these scores and requests', 3: 'loss exceeds the land that may change'}


def test_protected_land_gives_nothing_and_does_not_count_as_stock(square):
    lulc, layers = square
    valid = np.ones(lulc.shape, np.int64)
    valid[4] = 0
    projected, report = allocate([10, 0, -10, 0], lulc, layers, valid=valid)
    assert (projected[4] == lulc[4]).all() and (projected != lulc).sum() == 8
    unmet = report[~report.met].set_index('class_id').reason.to_dict()
    assert unmet == {1: 'impossible with these scores and requests', 3: 'loss exceeds the land that may change'}


def test_scores_that_allow_nothing_are_told_apart_from_a_split_that_fails(square):
    """Class 1 may only take class 3, and class 2 may only take class 4. The proportional split asks for the other pairs too."""
    lulc, layers = square
    layers[0][lulc != 3], layers[1][lulc != 4] = 0, 0
    request = [4, 4, -4, -4]
    _, report = allocate(request, lulc, layers, 'proportional')
    assert set(report.loc[~report.met, 'reason']) == {'not placed by this split, not shown impossible'}
    projected, report = allocate(request, lulc, layers, 'proportional_capacity')
    assert report.met.all() and (projected[lulc == 3] == 1).sum() == 4 and (projected[lulc == 4] == 2).sum() == 4

    layers[0] = 0
    _, report = allocate(request, lulc, layers, 'proportional_capacity')
    unmet = report[~report.met].set_index('class_id').reason.to_dict()
    assert unmet == {1: 'impossible with these scores and requests', 3: 'impossible with these scores and requests'}


def test_multiplicative_constraints_limit_what_a_split_may_ask(square):
    lulc, layers = square
    blocked = np.concatenate([layers, (lulc == 3)[None].astype(float)])
    coefficients = np.hstack([np.eye(4), np.array([[0.], [1.], [1.], [1.]])])
    projected, report = allocate([4, 4, -4, -4], lulc, blocked, coefficients=coefficients, types=np.array([2, 2, 2, 2, 1]))
    assert report.met.all() and not ((projected == 1) & (lulc == 3)).any()


def can_be_met_in_whole_cells(request, lulc, eligible, ha, tolerance, only=None):
    """Exact answer by integer programming: some choice of whole cells, taken only from losing classes by gaining ones, meets every class.

    With only, the other classes may be missed, but may not move further than their request plus the tolerance.
    """
    from scipy.optimize import LinearConstraint, milp
    n = len(request)
    moves = [(i, j, p) for i in range(n) for j in range(n) if request[i] < 0 < request[j] for p in np.flatnonzero(((lulc == i + 1) & eligible[j]).ravel())]
    if not moves:
        return bool((np.abs(request) <= tolerance).all())
    net, once = np.zeros((n, len(moves))), np.zeros((lulc.size, len(moves)))
    for v, (i, j, p) in enumerate(moves):
        net[i, v], net[j, v], once[p, v] = -ha.ravel()[p], ha.ravel()[p], 1
    used = once[once.any(axis=1)]
    low, high = request - tolerance, request + tolerance
    if only is not None:
        free = np.arange(n) != only
        low, high = np.where(free & (request > 0), -np.inf, low), np.where(free & (request < 0), np.inf, high)
    return milp(np.zeros(len(moves)), constraints=[LinearConstraint(net, low, high), LinearConstraint(used, 0, 1)],
                integrality=np.ones(len(moves)), bounds=(0, 1)).status == 0


@pytest.mark.parametrize('rule', RULES)
@pytest.mark.parametrize('share', [.15, .3, .5])
def test_reasons_agree_with_an_exact_solver(rule, share):
    """Nothing called impossible can be met, nothing reported as met is missed, and both kinds of case occur."""
    rng = np.random.default_rng(int(share * 100))
    seen = {'impossible': 0, 'possible': 0}
    for _ in range(40):
        n, lulc = 4, rng.integers(1, 5, (6, 6))
        ha = np.round(rng.uniform(.5, 1, (6, 6)), 2)
        layers = rng.random((n, 6, 6)) * (rng.random((n, 6, 6)) < share)
        request = balanced_request(rng, lulc, n, np.ones(1), share=.7) * .75
        _, report = allocate(request, lulc, layers, rule, ha=ha)
        possible = can_be_met_in_whole_cells(request, lulc, layers > 0, ha, report.tolerance_ha.iloc[0])
        if report.met.all():
            assert possible
        if report.reason.str.startswith(('impossible', 'loss exceeds')).any():
            assert not possible
            seen['impossible'] += 1
        seen['possible'] += possible
    assert seen['impossible'] > 0 or seen['possible'] == 40
    assert seen['possible'] > 0 or share == .15


def test_a_class_reported_impossible_cannot_be_met_even_when_the_others_are_missed():
    rng = np.random.default_rng(2)
    n_checked = 0
    for _ in range(60):
        lulc = rng.integers(1, 5, (5, 5))
        ha = np.round(rng.uniform(.5, 1, (5, 5)), 2)
        layers = rng.random((4, 5, 5)) * (rng.random((4, 5, 5)) < .25)
        request = balanced_request(rng, lulc, 4, np.ones(1), share=.8) * .75
        _, report = allocate(request, lulc, layers, ha=ha)
        for row in report[report.reason == 'impossible with these scores and requests'].itertuples():
            assert not can_be_met_in_whole_cells(request, lulc, layers > 0, ha, row.tolerance_ha, only=row.class_id - 1)
            n_checked += 1
    assert n_checked > 20


AREA_STEP = np.vstack([np.ones((10, 20)), np.full((10, 20), .6)])


@pytest.fixture
def two_areas():
    """Class 1 and 2 and 4 on 1.0 ha cells, class 3 on 0.6 ha cells, as in the audit that found the two cases below."""
    lulc = np.ones((20, 20), dtype=np.int64)
    lulc[5], lulc[6:10], lulc[10:] = 2, 4, 3
    return lulc


@pytest.mark.parametrize('rule', RULES)
def test_a_request_too_small_to_place_does_not_stop_the_hectares_of_the_others(two_areas, rule):
    """Class 2 scores zero everywhere and asks for less than one cell. 100 cells of class 3 to class 1 meet every class."""
    coefficients = np.zeros((4, 4))
    coefficients[[0, 2, 3], 0] = 1
    projected, report = allocate([60., .8, -60.8, 0.], two_areas, np.ones((4, 20, 20)), rule, coefficients, ha=AREA_STEP)
    assert report.met.all() and ((projected == 1) & (two_areas == 3)).sum() == 100


@pytest.mark.parametrize('rule', RULES)
def test_a_small_class_that_cannot_pay_does_not_stop_the_hectares_of_the_others(two_areas, rule):
    """Class 4 has 2 ha that may change and is asked for 5. Class 3 still loses its 60 and only the shortfall is reported."""
    valid = np.ones((20, 20), np.int64)
    valid[6:10] = 0
    valid[6, :2] = 1
    layers = np.random.default_rng(0).uniform(.1, 1, (4, 20, 20))
    _, report = allocate([65., 0., -60., -5.], two_areas, layers, rule, valid=valid, ha=AREA_STEP)
    by_class = report.set_index('class_id')
    assert by_class.residual_ha[3] == pytest.approx(0, abs=1) and by_class.residual_ha[1] == pytest.approx(-3, abs=1)
    assert by_class.reason.to_dict() == {1: 'impossible with these scores and requests', 2: '', 3: '', 4: 'loss exceeds the land that may change'}


def test_a_real_impossibility_next_to_a_minor_one_is_not_confused(two_areas):
    """Class 2 may take nothing at all: its own request is impossible, and so is the part of class 3 that only class 2 could take."""
    coefficients = np.zeros((4, 4))
    coefficients[[0, 2, 3], 0] = 1
    _, report = allocate([40., 20., -60., 0.], two_areas, np.ones((4, 20, 20)), 'proportional_capacity', coefficients, ha=AREA_STEP)
    by_class = report.set_index('class_id')
    assert by_class.met.to_dict() == {1: True, 2: False, 3: False, 4: True}
    assert set(by_class.reason[[2, 3]]) == {'impossible with these scores and requests'}


def test_requests_that_are_met_alone_but_not_together():
    """Two classes may only take the same 8 cells, and each asks for 6 of them."""
    lulc = np.repeat([1, 2, 3, 4], 16).reshape(8, 8)
    layers = np.zeros((4, 8, 8))
    layers[:2, 4] = [[1.], [2.]]
    _, report = allocate([6., 6., -12., 0.], lulc, layers)
    assert report.set_index('class_id').reason.to_dict() == {
        1: '', 2: 'impossible together with the other requests', 3: 'impossible with these scores and requests', 4: ''}


@pytest.mark.parametrize('seed', range(6))
def test_renaming_the_classes_does_not_change_the_map(seed):
    """Proportional rule, requests with different sizes. Equal remainders are settled by class order, see below."""
    rng = np.random.default_rng(seed)
    n, lulc = 4, rng.integers(1, 5, (20, 20))
    layers = rng.random((n, 20, 20)) + .01
    request = np.array([31., 17., -29., -19.])
    coefficients = np.eye(n)
    order = rng.permutation(n)
    renamed_lulc = np.argsort(order)[lulc - 1] + 1
    projected, _ = allocate(request, lulc, layers, 'proportional', coefficients)
    renamed, _ = allocate(request[order], renamed_lulc, layers, 'proportional', coefficients[order])
    assert np.array_equal(order[renamed - 1] + 1, projected)


def test_splits_keep_both_totals_and_ties_follow_class_order():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = rng.integers(2, 8)
        losers = rng.random(n) < .5
        loss = rng.integers(0, 40, n) * losers
        gain = np.zeros(n, dtype=int)
        if loss.sum() and (~losers).any():
            gain[~losers] = rng.multinomial(loss.sum(), np.ones((~losers).sum()) / (~losers).sum())
            flows = seals_utils.split_losses_among_gains(loss, gain)
            assert (flows >= 0).all() and np.array_equal(flows.sum(axis=1), loss) and np.array_equal(flows.sum(axis=0), gain)
            assert np.abs(flows - np.outer(loss, gain) / loss.sum()).max() < n + 1
    assert seals_utils.split_losses_among_gains([0, 0, 1, 1], [1, 1, 0, 0]).tolist() == [[0] * 4, [0] * 4, [1, 0, 0, 0], [0, 1, 0, 0]]
    with pytest.raises(NameError):
        seals_utils.split_losses_among_gains([2, 0], [1, 1])


def test_whole_cells_sum_to_the_total_and_follow_the_largest_remainder():
    assert seals_utils.apportion_whole_cells([5.6, 2.3, 2.1], 10).tolist() == [6, 2, 2]
    assert seals_utils.apportion_whole_cells([1, 1, 1], 4).tolist() == [2, 1, 1]
    assert seals_utils.apportion_whole_cells([0, 0], 0).tolist() == [0, 0]


def test_calls_are_repeatable_and_leave_inputs_alone(square):
    lulc, layers = square
    request = np.array([4., 4., -5., -3.])
    before = [a.copy() for a in (request, lulc, layers)]
    first, _ = allocate(request, lulc, layers)
    assert np.array_equal(first, allocate(request, lulc, layers)[0])
    assert all(np.array_equal(a, b) for a, b in zip((request, lulc, layers), before))


def test_calibration_scores_the_same_map(square):
    """The counts the split gives, passed to the calibration wrapper, reproduce the prediction cell by cell."""
    lulc, layers = square
    request = np.array([5., 3., -6., -2.])
    projected, _ = allocate(request, lulc, layers, 'proportional')
    flows = seals_utils.split_losses_among_gains(np.maximum(-request, 0), np.maximum(request, 0))
    _, fitted, *_ = seals_cython_functions.calibrate_from_change_matrix(
        flows[None, None].astype(float), lulc.astype(np.int64), layers, np.eye(4), np.full(4, 2, np.int64), np.ones((8, 8), np.int64), np.arange(1, 5),
        projected, np.ones((8, 8)), '', 0.0, np.float64(7.0), '')
    assert np.array_equal(fitted, projected)


def test_unknown_rules_mismatched_shapes_and_nan_requests_raise(square):
    lulc, layers = square
    with pytest.raises(NameError):
        allocate([1, -1, 0, 0], lulc, layers, rule='any')
    with pytest.raises(NameError):
        allocate([np.nan, -1, 0, 0], lulc, layers)
    with pytest.raises(NameError):
        allocate([1, -1, 0], lulc, layers)


@pytest.mark.parametrize('limit', ['stock', 'protection'])
def test_gains_shrink_in_proportion_when_the_losing_class_cannot_pay(square, limit):
    lulc, layers = square
    valid = np.ones(lulc.shape, np.int64)
    if limit == 'protection':
        valid[4] = 0
    projected, _ = allocate([24, 8, -32, 0], lulc, layers, 'proportional', valid=valid)
    assert (projected[lulc == 3] == 1).sum() == (12 if limit == 'stock' else 6) and (projected[lulc == 3] == 2).sum() == (4 if limit == 'stock' else 2)


def make_uneven_case(seed, lowest, highest):
    """Random map, strongly unequal cell areas and patchy scores. Classes 3 and 4 lose lowest to highest of their land to classes 1 and 2."""
    rng = np.random.default_rng(seed)
    size = 6 if seed % 2 else 10
    lulc, ha = rng.integers(1, 5, (size, size)), np.round(rng.uniform(.1, 1, (size, size)), 2)
    layers = rng.random((4, size, size)) * (rng.random((4, size, size)) < rng.choice([.3, .6, 1]))
    request = np.zeros(4)
    request[2:] = -areas(lulc, 4, ha)[2:] * rng.uniform(lowest, highest, 2)
    request[:2] = -request.sum() * rng.dirichlet([1, 1])
    return request, lulc, layers, ha


def test_more_passes_never_give_a_larger_error():
    n_improved = 0
    for seed in range(60):
        request, lulc, layers, ha = make_uneven_case(seed, .1, .9)
        errors = []
        for max_passes in range(1, 8):
            _, report = seals_utils.allocate_net_change(request[:, None, None], lulc, layers, np.eye(4), np.full(4, 2), np.ones(lulc.shape, np.int64),
                                                        np.arange(1, 5), ha, 'proportional', max_passes)
            errors.append(report.residual_ha.abs().max())
        assert np.all(np.diff(errors) <= 1e-9), seed
        n_improved += errors[-1] < errors[0] - 1e-9
    assert n_improved > 10


def test_requests_near_the_whole_stock_are_mostly_met_and_never_called_impossible_when_they_are_not():
    """Whole cells of unequal size near the whole stock are a packing problem, which the procedure does not solve exactly. A miss must say so."""
    n_possible, n_met = 0, 0
    for seed in range(150):
        request, lulc, layers, ha = make_uneven_case(seed, .85, 1.02)
        _, report = allocate(request, lulc, layers, ha=ha)
        if can_be_met_in_whole_cells(request, lulc, layers > 0, ha, report.tolerance_ha.iloc[0]):
            n_possible += 1
            n_met += report.met.all()
            assert report.loc[~report.met, 'reason'].str.endswith('not shown impossible').all(), seed
    assert n_possible > 10 and n_met >= .9 * n_possible


def test_unknown_layer_types_raise(square):
    lulc, layers = square
    with pytest.raises(NameError):
        allocate([1, -1, 0, 0], lulc, layers, types=np.array([2, 2, 2, 3]))


# Experimental prior-based rules: 'proportional_joint_rounding' (arm B) and 'historical_joint_rounding' (arm C). Tests below that call them by their
# earlier names, 'controlled_proportional_repaired' and 'historical_repaired', also cover those names as aliases.
# The old rules (arm A) are left as they are, so these tests compare B and C with each other and only label differences from A.

PRIOR_RULES = list(seals_utils.PRIOR_FROM_TO_RULES)


def allocate_with(request, lulc, layers, rule, history=None, valid=None, ha=None, numerics=None):
    """allocate_net_change with identity coefficients, additive layers and unit cells unless given, returning the map, report and diagnostics."""
    request = np.asarray(request, dtype=float)
    n = len(request)
    request = request.reshape(n, 1, 1) if request.ndim == 1 else request
    diagnostics = []
    projected, report = seals_utils.allocate_net_change(
        request, lulc, layers, np.eye(n), np.full(n, 2), np.ones(lulc.shape, np.int64) if valid is None else valid, np.arange(1, n + 1),
        np.ones(lulc.shape) if ha is None else ha, rule, history_ha=history, numerics=numerics, diagnostics=diagnostics)
    return projected, report, diagnostics


def layers_allowing(lulc, n, forbidden=()):
    """One additive layer per class, positive everywhere except where a (from_class, to_class) pair in forbidden makes it 0."""
    layers = np.random.default_rng(3).random((n, *lulc.shape)) + .01
    for source, destination in forbidden:
        layers[destination - 1][lulc == source] = 0.0
    return layers


def test_the_two_by_two_fit_matches_the_hand_derived_kullback_leibler_solution():
    support = np.zeros((4, 4), bool)
    support[:2, 2:] = True
    history = np.zeros((4, 4))
    history[0, 2:], history[1, 2:] = [.9, .1], [.2, .8]
    loss, gain = np.array([60., 40, 0, 0]), np.array([0, 0, 70., 30])
    prior, fallback, unsupported = seals_utils.transition_prior(loss, gain, support, history, 0.05)
    assert np.allclose(prior[:2, 2:], [[53.4, 6.6], [9, 31]]) and not fallback.any() and not unsupported.any()
    fitted, _, residual, converged = seals_utils.fit_to_margins(prior, loss, gain, support, 1e-9)
    theta = prior[0, 2] * prior[1, 3] / (prior[0, 3] * prior[1, 2])
    # The fit keeps the prior's cross-ratio: x (L2 - G1 + x) = theta (L1 - x) (G1 - x), the root inside (0, min(L1, G1)).
    a, b, c = theta - 1, -(theta * (60 + 70) + (40 - 70)), theta * 60 * 70
    x = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert converged and residual <= 1e-9 and abs(fitted[0, 2] - x) < 1e-6 and abs(x - 56.18081) < 1e-5
    assert abs(fitted[0, 2] * fitted[1, 3] / (fitted[0, 3] * fitted[1, 2]) - theta) < 1e-6
    # The generalized KL objective along the one free parameter is smallest at the fit.
    grid = np.linspace(x - 1, x + 1, 2001)
    objective = [sum(f * np.log(f / q) - f + q for f, q in zip([t, 60 - t, 70 - t, t - 30], prior[[0, 0, 1, 1], [2, 3, 2, 3]])) for t in grid]
    assert abs(grid[int(np.argmin(objective))] - x) < 2e-3


def test_alpha_one_and_empty_history_give_the_proportional_prior_bit_for_bit():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(3, 8))
        losers = rng.random(n) < .5
        losers[0], losers[-1] = True, False
        loss, gain = np.where(losers, rng.random(n) * 50, 0.0), np.where(losers, 0.0, rng.random(n) * 50)
        support = rng.random((n, n)) < .8
        history = rng.random((n, n)) * 100
        proportional, _, unsupported = seals_utils.transition_prior(loss, gain, support)
        assert np.array_equal(proportional, seals_utils.transition_prior(loss, gain, support, history, 1.0)[0])
        empty, fallback, _ = seals_utils.transition_prior(loss, gain, support, np.zeros((n, n)), 0.05)
        assert np.array_equal(proportional, empty) and np.array_equal(fallback, (loss > 0) & ~unsupported)


def test_a_donor_without_history_on_its_current_receivers_falls_back_and_is_flagged():
    support = np.ones((3, 3), bool)
    history = np.zeros((3, 3))
    history[0, 1], history[1, 2] = 5.0, 5.0   # class 1's only history is toward class 2, which does not gain now
    prior, fallback, _ = seals_utils.transition_prior(np.array([0., 4, 6]), np.array([10., 0, 0]), support, history, 0.05)
    assert fallback.tolist() == [False, True, True] and np.allclose(prior[1:, 0], [4, 6])


def test_alpha_zero_on_an_all_positive_history_that_already_has_the_margins_returns_the_history():
    history = np.array([[0, 0, 20., 40], [0, 0, 50, 10], [0] * 4, [0] * 4])
    loss, gain = history.sum(axis=1), history.sum(axis=0)
    prior, _, _ = seals_utils.transition_prior(loss, gain, history > 0, history, 0.0)
    fitted, _, _, converged = seals_utils.fit_to_margins(prior, loss, gain, history > 0, 1e-9)
    assert converged and np.allclose(fitted, history, atol=1e-8)


def test_restricted_support_changes_the_proportional_split_and_scaling_does_not_change_the_fit():
    support = np.array([[False, False, True, True], [False, False, False, True], [False] * 4, [False] * 4])
    loss, gain = np.array([6., 4, 0, 0]), np.array([0, 0, 5., 5])
    prior, _, _ = seals_utils.transition_prior(loss, gain, support)
    fitted, _, _, converged = seals_utils.fit_to_margins(prior, loss, gain, support, 1e-9)
    assert converged and np.allclose(fitted[:2, 2:], [[5, 1], [0, 4]])
    # The old outer product would ask for 2 cells from class 1 to class 3, which the support forbids.
    assert seals_utils.split_losses_among_gains(loss.astype(int), gain.astype(int))[1, 2] == 2
    for scale in (1e-6, 1e3, 1e9):
        refit, _, _, _ = seals_utils.fit_to_margins(prior * scale, loss, gain, support, 1e-9)
        assert np.allclose(refit, fitted, atol=1e-8)


def test_an_edge_forced_to_zero_by_the_margins_is_removed_before_the_fit():
    support = np.zeros((3, 3), bool)
    for pair in [(0, 0), (0, 1), (1, 0), (2, 1), (2, 2)]:
        support[pair] = True
    row, column = np.array([1., 1, 2]), np.array([2., 1, 1])
    slow = seals_utils.fit_to_margins(support.astype(float), row, column, support, 1e-9, 10000)
    assert not slow[3]   # on the full support the scaling only approaches the boundary
    feasibility = seals_utils.support_feasibility(row, column, support)
    assert feasibility['status'] == 'feasible' and feasibility['forced_zero'] == [(0, 1)]
    fitted, iterations, _, converged = seals_utils.fit_to_margins(support.astype(float), row, column, feasibility['reduced_support'], 1e-9)
    assert converged and iterations <= 2 and np.allclose(fitted, [[1, 0, 0], [1, 0, 0], [0, 1, 1]])


@pytest.mark.parametrize('epsilon', [1e-10, 1e-8, 1e-7, 1e-4])
def test_a_tiny_positive_edge_is_kept_and_its_largest_flow_is_exact(epsilon):
    # The only feasible matrix is [[1 - epsilon, epsilon], [0, 1 + epsilon]], so edge (0, 1) carries epsilon and must not be removed.
    support = np.array([[True, True], [False, True]])
    feasibility = seals_utils.support_feasibility(np.array([1., 1]), np.array([1 - epsilon, 1 + epsilon]), support)
    assert feasibility['status'] == 'feasible' and feasibility['forced_zero'] == [] and feasibility['reduced_support'][0, 1]
    assert feasibility['largest_share'][(0, 1)] == pytest.approx(epsilon / 2, rel=1e-6)
    exact = seals_utils.support_feasibility(np.array([1., 1]), np.array([1., 1]), support)
    assert exact['forced_zero'] == [(0, 1)] and exact['largest_share'][(0, 1)] == 0


def test_a_near_boundary_hectare_split_is_refused_as_a_numerical_failure_not_placed_without_the_edge():
    # Classes 1 and 2 lose 1 ha each. Class 1 may become 3 or 4, class 2 only 4. Class 3 gains 1 - epsilon, so class 1 -> 4 must carry epsilon.
    lulc = np.repeat([1, 2, 3, 4], 4).reshape(4, 4)
    layers = layers_allowing(lulc, 4, [(2, 3)])
    epsilon = 1e-10
    projected, report, diagnostics = allocate_with([-1, -1, 1 - epsilon, 1 + epsilon], lulc, layers, 'historical_repaired', np.ones((4, 4)))
    record = diagnostics[0]
    assert record['forced_zero_ha'] == [] and record['largest_share_ha'][(0, 3)] == pytest.approx(epsilon / 2, rel=1e-6)
    assert record['status'].startswith('refused: numerical failure: hectare fit did not converge')
    assert np.array_equal(projected, lulc) and (report.reason[~report.met] == record['status']).all()


def test_a_request_only_unseen_pairs_could_meet_is_refused_as_infeasible_at_weight_zero():
    # History only ever sent classes 1 and 2 to class 3, which gains 2 ha. Class 4's 2 ha would need a pair it never saw.
    lulc, layers = four_class_square()
    history = np.zeros((4, 4))
    history[[0, 1], 2] = 1.0
    request = [-2.0, -2.0, 2.0, 2.0]
    projected, report, diagnostics = allocate_with(request, lulc, layers, 'historical_joint_rounding', history, numerics={'alpha': 0.0})
    status = diagnostics[0]['status']
    assert status.startswith('refused: hectare margins infeasible on historical prior support: no flow meets the margins') and 'short by 2)' in status
    assert np.array_equal(projected, lulc)
    assert_refusal_reported(report, request, status)
    smoothed, report, _ = allocate_with(request, lulc, layers, 'historical_joint_rounding', history)
    assert report.met.all() and not np.array_equal(smoothed, lulc)


def test_whole_cells_only_unseen_pairs_could_meet_are_infeasible_and_a_slow_fit_is_not():
    support = np.array([[False, False, True, True], [False, False, True, True], [False] * 4, [False] * 4])
    loss, gain = np.array([2, 2, 0, 0]), np.array([0, 0, 2, 2])
    unseen = np.where(support, [0.0, 0.0, 1.0, 0.0], 0.0)
    cells, info = seals_utils.preferred_flows_from_prior(unseen, loss, gain, support, seals_utils.PRIOR_SHARE_NUMERICS)
    assert cells is None and info['status'].startswith('count margins infeasible on historical prior support: no flow meets the margins')
    uneven = np.where(support, [[0, 0, 1.0, 1e-3], [0, 0, 1.0, 1.0], [0] * 4, [0] * 4], 0.0)
    cells, info = seals_utils.preferred_flows_from_prior(uneven, loss, gain, support, dict(seals_utils.PRIOR_SHARE_NUMERICS, max_iterations=1))
    assert cells is None and info['status'].startswith('numerical failure: count fit did not converge')


def test_count_margins_keep_a_one_cell_edge_at_any_total():
    for total in (10, 10 ** 6, 10 ** 12):
        feasibility = seals_utils.support_feasibility(np.array([1, total], np.int64), np.array([total, 1], np.int64), np.ones((2, 2), bool))
        assert feasibility['status'] == 'feasible' and feasibility['forced_zero'] == [] and feasibility['reduced_support'].all()


def test_exact_edge_maxima_agree_with_a_linear_program():
    from scipy.optimize import linprog
    rng = np.random.default_rng(0)
    for _ in range(200):
        support = rng.random((int(rng.integers(1, 6)), int(rng.integers(1, 6)))) < .5
        cells = np.where(support, rng.integers(0, 4, support.shape), 0)
        row, column = cells.sum(axis=1), cells.sum(axis=0)
        feasibility = seals_utils.support_feasibility(row, column, support)
        assert feasibility['status'] == 'feasible'
        edges = [tuple(e) for e in np.argwhere(support & (row[:, None] > 0) & (column[None, :] > 0))]
        equal = np.array([[float(e[0] == i) for e in edges] for i in np.flatnonzero(row > 0)]
                         + [[float(e[1] == j) for e in edges] for j in np.flatnonzero(column > 0)])
        for k, edge in enumerate(edges):
            cost = np.zeros(len(edges))
            cost[k] = -1
            largest = -linprog(cost, A_eq=equal, b_eq=np.concatenate([row[row > 0], column[column > 0]]), bounds=(0, None), method='highs').fun
            assert abs(largest / row.sum() - feasibility['largest_share'][edge]) < 1e-9
            assert (edge in feasibility['forced_zero']) == (largest < .5)


def test_margins_the_support_cannot_carry_are_infeasible():
    support = np.array([[False, True], [False, True]])
    assert seals_utils.support_feasibility(np.array([6., 4]), np.array([5., 5]), support)['status'] == 'infeasible'
    assert seals_utils.support_feasibility(np.array([6., 4]), np.array([5., 4]), np.ones((2, 2), bool))['status'] == 'infeasible'
    assert seals_utils.support_feasibility(np.zeros(2), np.zeros(2), support)['status'] == 'feasible'


def test_no_cells_to_move_gives_a_zero_matrix_without_dividing():
    with np.errstate(all='raise'):
        cells, info = seals_utils.preferred_flows_from_prior(np.zeros((3, 3)), np.zeros(3, np.int64), np.zeros(3, np.int64), np.ones((3, 3), bool),
                                                             seals_utils.PRIOR_SHARE_NUMERICS)
        fitted = seals_utils.fit_to_margins(np.ones((3, 3)), np.zeros(3), np.zeros(3), np.ones((3, 3), bool), 1e-9)
    assert info['status'] == 'ok' and not cells.any() and cells.dtype == np.int64 and not fitted[0].any() and fitted[3]


def oracle_rounding(exact, row, column, support):
    """Every floor-or-ceiling whole matrix with these margins, and the one the declared order picks: the inclusion vector, read in that order, largest."""
    floors = np.floor(exact).astype(np.int64)
    remainder = exact - floors
    order = sorted((p for p in range(exact.size) if support.flat[p] and remainder.flat[p] > 0),
                   key=lambda p: (-np.round(remainder.flat[p], 9), -exact.flat[p], p))
    assert 2 ** len(order) <= 65536
    valid = []
    for bits in itertools.product((1, 0), repeat=len(order)):
        cells = floors.copy()
        for p, bit in zip(order, bits):
            cells.flat[p] += bit
        if np.array_equal(cells.sum(axis=1), row) and np.array_equal(cells.sum(axis=0), column):
            valid.append(cells)
    return valid


def test_controlled_rounding_agrees_with_an_exhaustive_oracle():
    rng = np.random.default_rng(7)
    checked = 0
    while checked < 150:
        n_rows, n_columns = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        support = rng.random((n_rows, n_columns)) < .75
        if not support.any():
            continue
        prior = np.where(support, rng.random((n_rows, n_columns)), 0)
        cells = rng.multinomial(int(rng.integers(0, 15)), prior.ravel() / prior.sum()).reshape(n_rows, n_columns)
        row, column = cells.sum(axis=1), cells.sum(axis=0)
        feasibility = seals_utils.support_feasibility(row, column, support)
        exact, _, _, converged = seals_utils.fit_to_margins(prior, row, column, feasibility['reduced_support'], 1e-9)
        if not converged or (np.floor(exact) != exact).sum() > 16:
            continue
        rounded, status = seals_utils.round_to_margins(exact, row, column, feasibility['reduced_support'])
        valid = oracle_rounding(np.where(np.abs(exact - np.round(exact)) <= 1e-8, np.round(exact), exact), row, column, feasibility['reduced_support'])
        assert status == 'snapped' and valid and any(np.array_equal(rounded, v) for v in valid)
        assert np.array_equal(rounded, valid[0])   # product((1, 0)) lists the declared order's preferred choice first
        checked += 1


def test_controlled_rounding_finds_a_completion_where_a_plain_greedy_stops():
    exact = np.array([[.5, 0, .5], [.5, .5, 0], [2, 2.5, 2.5]])
    rounded, status = seals_utils.round_to_margins(exact, [1, 1, 7], [3, 3, 3], np.ones((3, 3), bool))
    assert rounded.tolist() == [[0, 0, 1], [1, 0, 0], [2, 3, 2]] and status == 'snapped'


def test_the_all_two_thirds_case_shows_that_arms_a_and_b_can_round_differently():
    old = seals_utils.split_losses_among_gains([2, 2, 2, 0, 0, 0], [0, 0, 0, 2, 2, 2])[:3, 3:]
    new, _ = seals_utils.round_to_margins(np.full((3, 3), 2 / 3), [2, 2, 2], [2, 2, 2], np.ones((3, 3), bool))
    # Both keep every row and column total. The old greedy gives one pair 2 cells, above the ceiling of 2/3, which controlled rounding cannot.
    assert old.tolist() == [[1, 1, 0], [1, 1, 0], [0, 0, 2]] and new.tolist() == [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    assert np.array_equal(new, seals_utils.round_to_margins(np.full((3, 3), 2 / 3), [2, 2, 2], [2, 2, 2], np.ones((3, 3), bool))[0])


def test_rounding_handles_zero_rows_whole_values_and_both_sides_of_a_whole_number():
    support = np.ones((3, 2), bool)
    exact = np.array([[0., 0], [2, 1], [1, 3]])
    assert seals_utils.round_to_margins(exact, [0, 3, 4], [3, 4], support)[0].tolist() == exact.tolist()
    for error in (-5e-9, 5e-9):
        near = np.array([[1 + error, 1 - error], [2 - error, 1 + error]])
        rounded, status = seals_utils.round_to_margins(near, [2, 3], [3, 2], np.ones((2, 2), bool))
        assert rounded.tolist() == [[1, 1], [2, 1]] and status == 'snapped'
    # Outside the snapping tolerance the value keeps its fraction and is rounded by remainder.
    rounded, _ = seals_utils.round_to_margins(np.array([[1.4, .6], [.6, 1.4]]), [2, 2], [2, 2], np.ones((2, 2), bool))
    assert rounded.tolist() == [[1, 1], [1, 1]]


def four_class_square(forbidden=()):
    lulc = np.repeat([1, 2, 3, 4], 16).reshape(8, 8)
    return lulc, layers_allowing(lulc, 4, forbidden)


@pytest.mark.parametrize('seed', range(6))
def test_experimental_maps_meet_requests_and_respect_sources_protection_and_forbidden_pairs(seed):
    rng = np.random.default_rng(seed)
    n, size = 7, 16
    lulc = rng.integers(1, n + 1, (size, size))
    forbidden = [(1, 5), (2, 6)]
    layers = layers_allowing(lulc, n, forbidden)
    valid = np.ones(lulc.shape, np.int64)
    valid[:4, :4] = 0
    stock = np.array([((lulc == i) & (valid == 1)).sum() for i in range(1, n + 1)])
    loss = np.zeros(n)
    loss[:3] = np.floor(stock[:3] * .3)
    gain = np.zeros(n)
    gain[3:] = rng.multinomial(int(loss.sum()), np.ones(4) / 4)
    history = rng.random((n, n)) * 10
    for rule, history_ha in (('controlled_proportional_repaired', None), ('historical_repaired', history)):
        projected, report, diagnostics = allocate_with(gain - loss, lulc, layers, rule, history_ha, valid)
        changed = projected != lulc
        assert diagnostics[0]['status'] == 'ok' and report.met.all()
        assert np.array_equal(projected[valid == 0], lulc[valid == 0])
        assert np.isin(lulc[changed], [1, 2, 3]).all() and np.isin(projected[changed], [4, 5, 6, 7]).all()
        assert not ((lulc == 1) & (projected == 5)).any() and not ((lulc == 2) & (projected == 6)).any()
        assert np.array_equal(areas(projected, n) - areas(lulc, n), gain - loss)


def test_historical_with_alpha_one_or_no_history_equals_controlled_proportional_in_flows_and_maps():
    rng = np.random.default_rng(11)
    n = 6
    lulc = rng.integers(1, n + 1, (16, 16))
    layers = layers_allowing(lulc, n, [(1, 4)])
    stock = areas(lulc, n)
    request = np.zeros(n)
    request[:3] = -np.floor(stock[:3] * .25)
    request[3:] = rng.multinomial(int(-request.sum()), [.2, .3, .5])
    reference = allocate_with(request, lulc, layers, 'controlled_proportional_repaired')
    history = rng.random((n, n)) * 50
    for history_ha, numerics in ((history, {'alpha': 1.0}), (np.zeros((n, n)), None)):
        projected, report, diagnostics = allocate_with(request, lulc, layers, 'historical_repaired', history_ha, numerics=numerics)
        assert np.array_equal(projected, reference[0]) and report.equals(reference[1])
        assert all(np.array_equal(a['flows'], b['flows']) for a, b in zip(diagnostics[0]['passes'], reference[2][0]['passes']))
    learned = allocate_with(request, lulc, layers, 'historical_repaired', history)
    assert learned[2][0]['status'] == 'ok' and learned[1].met.all()


def test_count_margins_the_support_cannot_carry_are_refused_even_when_the_hectares_could_be():
    # Class 1 may only become class 4. Whole cells give class 1 two cells to lose but class 4 only one to gain.
    lulc, layers = four_class_square([(1, 3)])
    request = [-1.5, -1.5, 1.5, 1.5]
    projected, report, diagnostics = allocate_with(request, lulc, layers, 'historical_repaired', np.ones((4, 4)))
    record = diagnostics[0]
    assert 'forced_zero_ha' in record and record['status'].startswith('refused: count margins infeasible on pair support')
    assert np.array_equal(projected, lulc) and (report.reason[~report.met] == record['status']).all()
    # The old rule still places the request in its own way; it is not affected by the refusal.
    assert not np.array_equal(allocate(request, lulc, layers, 'proportional_capacity')[0], lulc)


def test_a_losing_class_with_no_permitted_receiver_is_refused():
    lulc, layers = four_class_square([(1, 3), (1, 4)])
    projected, report, diagnostics = allocate_with([-3, -3, 3, 3], lulc, layers, 'controlled_proportional_repaired')
    assert diagnostics[0]['status'] == 'refused: positive donor with no permissible recipient, classes [1]'
    assert np.array_equal(projected, lulc) and not report.met.all()


def test_zero_total_demand_leaves_the_map_unchanged_whatever_the_history():
    lulc, layers = four_class_square()
    history = np.array([[0, 5, 0, 0], [5, 0, 0, 0], [0, 0, 0, 5], [0, 0, 5, 0.]])
    projected, report, diagnostics = allocate_with([0, 0, 0, 0], lulc, layers, 'historical_repaired', history)
    assert np.array_equal(projected, lulc) and report.met.all() and diagnostics[0]['status'] == 'ok' and diagnostics[0]['passes'] == []


def test_shared_group_capacity_is_reported_as_a_shortfall_and_the_repair_distance_is_recorded():
    # Class 1 loses 4 cells to classes 3 (1 cell) and 4 (3 cells). Only one class-1 cell may become class 4, so pair support allows the split
    # but the shared cells cannot carry it.
    lulc = np.repeat([1, 2, 3, 4], 4).reshape(4, 4)
    layers = layers_allowing(lulc, 4, [(1, 4)])
    layers[3][0, 0] = .5
    projected, report, diagnostics = allocate_with([-4, 0, 1, 3], lulc, layers, 'controlled_proportional_repaired')
    first = diagnostics[0]['passes'][0]
    assert diagnostics[0]['status'] == 'ok' and first['largest_placeable'] < first['loss_cells'].sum()
    assert first['preferred'][0, 3] == 3 and first['flows'][0, 3] <= 1 and np.abs(first['flows'] - first['preferred']).sum() > 0
    assert not report.met.all() and ((lulc == 1) & (projected == 4)).sum() <= 1


def test_plain_proportional_splits_expose_kernel_short_placement():
    lulc = np.repeat([1, 2, 3, 4], 4).reshape(4, 4)
    layers = layers_allowing(lulc, 4, [(1, 4)])
    diagnostics = []
    projected, report = seals_utils.allocate_net_change(np.array([-2., -2, 2, 2])[:, None, None], lulc, layers, np.eye(4), np.full(4, 2),
                                                        np.ones(lulc.shape, np.int64), np.arange(1, 5), np.ones(lulc.shape), 'proportional',
                                                        diagnostics=diagnostics)
    first = diagnostics[0]['passes'][0]
    assert first['flows'][0, 3] > 0 and first['placed_cells'] < first['flows'].sum()


def test_unequal_cell_areas_are_audited_against_the_original_request():
    rng = np.random.default_rng(5)
    lulc = rng.integers(1, 5, (12, 12))
    ha = np.linspace(.7, 1.3, 12)[:, None] * np.ones((1, 12))
    layers = layers_allowing(lulc, 4)
    request = np.array([-9.3, -6.1, 7.4, 8.0])
    for rule, history in (('controlled_proportional_repaired', None), ('historical_repaired', rng.random((4, 4)))):
        projected, report, diagnostics = allocate_with(request, lulc, layers, rule, history, ha=ha)
        final = np.array([ha[projected == i].sum() for i in range(1, 5)]) - np.array([ha[lulc == i].sum() for i in range(1, 5)])
        assert np.allclose(report.residual_ha, final - request) and np.allclose(report.requested_ha, request)
        assert (report.met == (np.abs(final - request) <= report.tolerance_ha + 1e-6)).all() and diagnostics[0]['status'] == 'ok'


def test_working_hectare_margins_left_unequal_by_the_stock_cap_are_labelled_not_refused():
    lulc = np.repeat([1, 2, 3, 4], 4).reshape(4, 4)
    ha = np.where(lulc == 1, .65, 1.0)
    layers = layers_allowing(lulc, 4)
    projected, report, diagnostics = allocate_with([-3.0, 0, 1.5, 1.5], lulc, layers, 'historical_repaired', np.ones((4, 4)), ha=ha)
    record = diagnostics[0]
    assert record['working_loss_ha'][0] == pytest.approx(2.6) and record['requested_ha'][0] == -3.0
    assert 'hectare fit not run' in record['hectare_fit_note'] and not record['status'].startswith('refused')


def test_experimental_rules_are_repeatable_and_need_the_right_arguments(square):
    lulc, layers = square
    history = np.random.default_rng(2).random((4, 4))
    first = allocate_with([4., 4., -5., -3.], lulc, layers, 'historical_repaired', history)
    second = allocate_with([4., 4., -5., -3.], lulc, layers, 'historical_repaired', history)
    assert np.array_equal(first[0], second[0]) and first[1].equals(second[1])
    with pytest.raises(NameError):
        allocate_with([4., 4., -5., -3.], lulc, layers, 'historical_repaired')
    with pytest.raises(NameError):
        allocate_with([4., 4., -5., -3.], lulc, layers, 'controlled_proportional_repaired', history)
    with pytest.raises(NameError):
        seals_utils.transition_prior(np.ones(2), np.ones(2), np.ones((2, 2), bool), -np.ones((2, 2)), .5)


def assert_refusal_reported(report, request, status):
    """Every class with a nonzero request is unmet with the refusal as its reason, however small the request. Zero requests stay met."""
    nonzero = np.asarray(request) != 0
    assert status.startswith('refused: ')
    assert not report.met[nonzero].any() and (report.reason[nonzero] == status).all()
    assert report.met[~nonzero].all() and (report.reason[~nonzero] == '').all()


@pytest.mark.parametrize('rule', PRIOR_RULES)
@pytest.mark.parametrize('forbidden, signed_ha', [([(1, 3), (1, 4)], [-1.0, -1.0, 1.0, 1.0]), ([(1, 3), (1, 4)], [-1.0, -2.0, 1.5, 1.5]),
                                                ([(1, 3), (1, 4)], [-1.0, -1.0, 2.0, 0.0])])
def test_a_refused_cell_reports_every_nonzero_request_unmet_even_within_one_cell(rule, forbidden, signed_ha):
    # Class 1 may become nothing that gains, so the cell is refused. Every request is within the one-hectare tolerance of a cell.
    lulc, layers = four_class_square(forbidden)
    projected, report, diagnostics = allocate_with(signed_ha, lulc, layers, rule, np.ones((4, 4)) if rule == 'historical_joint_rounding' else None)
    assert np.array_equal(projected, lulc)
    assert_refusal_reported(report, signed_ha, diagnostics[0]['status'])


@pytest.mark.parametrize('rule', PRIOR_RULES)
def test_a_count_infeasible_refusal_is_reported_when_requests_are_within_the_largest_cell(rule):
    lulc, layers = four_class_square([(1, 3)])
    ha = np.ones(lulc.shape)
    ha[7, 7] = 2.0
    request = [-1.5, -1.5, 1.5, 1.5]
    projected, report, diagnostics = allocate_with(request, lulc, layers, rule, np.ones((4, 4)) if rule == 'historical_joint_rounding' else None, ha=ha)
    assert diagnostics[0]['status'].startswith('refused: count margins infeasible')
    assert np.array_equal(projected, lulc)
    assert_refusal_reported(report, request, diagnostics[0]['status'])


@pytest.mark.parametrize('rule', PRIOR_RULES)
def test_a_refusal_in_a_later_pass_leaves_the_cell_unchanged_and_reported(rule):
    # Pass 1 places 3 cells. The unequal areas then ask pass 2 for two cells out of class 2, which may become only class 1, which gains one.
    lulc = np.array([[3, 1, 1, 4], [4, 2, 3, 1], [3, 1, 4, 4], [3, 1, 1, 2]])
    ha = np.array([[3., 1, 1, 1], [2, 1, 3, 3], [3, 3, 1, 1], [1, 3, 3, 1]])
    layers = layers_allowing(lulc, 4, [(2, 4), (1, 4), (2, 3)])
    request = [1.25, -3.75, -2.25, 4.75]
    projected, report, diagnostics = allocate_with(request, lulc, layers, rule, np.ones((4, 4)) if rule == 'historical_joint_rounding' else None, ha=ha)
    passes = diagnostics[0]['passes']
    assert len(passes) == 2 and passes[0]['placed_cells'] == 3
    assert passes[1]['loss_cells'].tolist() == [0, 2, 1, 0] and passes[1]['gain_cells'].tolist() == [1, 0, 0, 2]
    assert diagnostics[0]['status'].startswith('refused: count margins infeasible')
    assert np.array_equal(projected, lulc)
    assert_refusal_reported(report, request, diagnostics[0]['status'])


def test_rounding_falls_back_to_unsnapped_values_when_snapping_leaves_no_completion():
    exact = np.array([[.35, .35, .30], [.65, .65, .70]])
    cells, status = seals_utils.round_to_margins(exact, [1, 2], [1, 1, 1], np.ones((2, 3), bool), snap_tolerance=.4)
    assert status == 'unsnapped' and cells.tolist() == [[0, 1, 0], [1, 0, 1]]


def test_hectare_margins_short_of_a_tight_cut_only_by_rounding_are_a_numerical_failure():
    # Each class may only become its own partner, so row 0 must equal column 0. In floating point 0.1 + 0.2 misses 0.3 by one rounding step.
    diagonal = np.array([[True, False], [False, True]])
    rounded = seals_utils.support_feasibility(np.array([.1 + .2, 1.]), np.array([.3, 1.]), diagonal)
    assert rounded['status'] == 'numerical failure' and rounded['forced_zero'] == []
    assert seals_utils.support_feasibility(np.array([1., 1]), np.array([1.5, .5]), diagonal)['status'] == 'infeasible'
    assert seals_utils.support_feasibility(np.array([3, 1], np.int64), np.array([2, 2], np.int64), diagonal)['status'] == 'infeasible'


def test_a_rounding_shortfall_in_the_hectare_check_is_refused_as_a_numerical_failure():
    lulc, layers = four_class_square([(1, 4), (2, 3)])
    request = [-(.1 + .2), -1.0, .3, 1.0]
    projected, report, diagnostics = allocate_with(request, lulc, layers, 'historical_repaired', np.ones((4, 4)))
    assert diagnostics[0]['status'].startswith('refused: numerical failure in hectare support check')
    assert np.array_equal(projected, lulc)
    assert_refusal_reported(report, request, diagnostics[0]['status'])


@pytest.mark.parametrize('loss_ha, gain_ha', [([-1.0, -1.0], [1.0, 1.0]), ([-2.0, 0.0], [1.0, 1.0])], ids=['two_donors', 'one_donor'])
@pytest.mark.parametrize('relative_gap', [3e-10, -3e-10, 1.5e-10, -1.5e-10, 0.0])
def test_hectare_totals_within_the_equal_total_tolerance_are_fitted_on_the_margins_the_support_check_judged(loss_ha, gain_ha, relative_gap):
    # Gains exceed (or fall short of) losses by less than equal_total_tolerance but more than the fit tolerance per donor. Every pair is allowed.
    lulc, layers = four_class_square()
    request = loss_ha + [g * (1 + relative_gap) for g in gain_ha]
    projected, report, diagnostics = allocate_with(request, lulc, layers, 'historical_repaired', np.ones((4, 4)))
    record = diagnostics[0]
    assert record['status'] == 'ok' and record['hectare_fit_iterations'] <= 2
    assert record['hectare_fit_gain_ha'].sum() == pytest.approx(record['working_loss_ha'].sum(), rel=1e-15)
    assert record['hectare_fit_gap_to_working_ha'] == pytest.approx(abs(record['working_gain_ha'].sum() - record['working_loss_ha'].sum()) / 2,
                                                                     rel=1e-3, abs=1e-15)
    assert np.array_equal(record['requested_ha'], np.array(request)) and np.array_equal(record['working_gain_ha'], np.maximum(request, 0))
    assert report.met.all() and int((projected != lulc).sum()) == 2


def test_a_whole_cell_imbalance_is_infeasible_at_any_total():
    diagonal = np.array([[True, False], [False, True]])
    for n in (10, 10 ** 9, 10 ** 12):
        short = seals_utils.preferred_flows_from_prior(np.ones((2, 2)), np.array([n + 1, n], np.int64), np.array([n, n + 1], np.int64), diagonal,
                                                       seals_utils.PRIOR_SHARE_NUMERICS)
        assert short[0] is None and short[1]['status'].startswith('count margins infeasible') and 'short by 1' in short[1]['status']
        unequal = seals_utils.preferred_flows_from_prior(np.ones((2, 2)), np.array([n, n], np.int64), np.array([n, n + 1], np.int64),
                                                         np.ones((2, 2), bool), seals_utils.PRIOR_SHARE_NUMERICS)
        assert unequal[0] is None and unequal[1]['status'].endswith('row and column totals differ')
        balanced = seals_utils.preferred_flows_from_prior(np.ones((2, 2)), np.array([n + 1, n], np.int64), np.array([n, n + 1], np.int64),
                                                          np.ones((2, 2), bool), seals_utils.PRIOR_SHARE_NUMERICS)
        assert balanced[1]['status'] == 'ok' and balanced[0].sum(axis=1).tolist() == [n + 1, n] and balanced[0].sum(axis=0).tolist() == [n, n + 1]
