"""allocate_net_change: every class ends each coarse cell at its area plus its request, or the report says why not."""
import itertools

import numpy as np
import pytest

from seals import seals_cython_functions, seals_utils

RULES = ['proportional', 'proportional_repaired']


def allocate(request, lulc, layers, rule='proportional_repaired', coefficients=None, valid=None, ha=None, types=None):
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
    projected, report = allocate(request, lulc, layers, 'proportional_repaired')
    assert report.met.all() and (projected[lulc == 3] == 1).sum() == 4 and (projected[lulc == 4] == 2).sum() == 4

    layers[0] = 0
    _, report = allocate(request, lulc, layers, 'proportional_repaired')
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
    _, report = allocate([40., 20., -60., 0.], two_areas, np.ones((4, 20, 20)), 'proportional_repaired', coefficients, ha=AREA_STEP)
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
