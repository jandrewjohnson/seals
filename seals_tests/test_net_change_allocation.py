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
    assert set(report.loc[~report.met, 'reason']) == {'loss exceeds the land that may change'}


def test_protected_land_gives_nothing_and_does_not_count_as_stock(square):
    lulc, layers = square
    valid = np.ones(lulc.shape, np.int64)
    valid[4] = 0
    projected, report = allocate([10, 0, -10, 0], lulc, layers, valid=valid)
    assert (projected[4] == lulc[4]).all() and (projected != lulc).sum() == 8
    assert set(report.loc[~report.met, 'reason']) == {'loss exceeds the land that may change'}


def test_scores_that_allow_nothing_are_told_apart_from_a_split_that_fails(square):
    """Class 1 may only take class 3, and class 2 may only take class 4. The proportional split asks for the other pairs too."""
    lulc, layers = square
    layers[0][lulc != 3], layers[1][lulc != 4] = 0, 0
    request = [4, 4, -4, -4]
    _, report = allocate(request, lulc, layers, 'proportional')
    assert set(report.loc[~report.met, 'reason']) == {'this split does not place it, another one would'}
    projected, report = allocate(request, lulc, layers, 'proportional_repaired')
    assert report.met.all() and (projected[lulc == 3] == 1).sum() == 4 and (projected[lulc == 4] == 2).sum() == 4

    layers[0] = 0
    _, report = allocate(request, lulc, layers, 'proportional_repaired')
    assert set(report.loc[~report.met, 'reason']) == {'no assignment places the request with these scores'}


def test_multiplicative_constraints_limit_what_a_split_may_ask(square):
    lulc, layers = square
    blocked = np.concatenate([layers, (lulc == 3)[None].astype(float)])
    coefficients = np.hstack([np.eye(4), np.array([[0.], [1.], [1.], [1.]])])
    projected, report = allocate([4, 4, -4, -4], lulc, blocked, coefficients=coefficients, types=np.array([2, 2, 2, 2, 1]))
    assert report.met.all() and not ((projected == 1) & (lulc == 3)).any()


@pytest.mark.parametrize('rule', RULES)
def test_the_largest_possible_number_of_cells_is_placed_after_repair(rule):
    """Random eligibility: repaired must reach the most cells any assignment of the totals could, and the report must agree."""
    rng = np.random.default_rng(9)
    n_short, n_repaired = 0, 0
    for _ in range(60):
        n, lulc = 4, rng.integers(1, 5, (6, 6))
        layers = rng.random((n, 6, 6)) * (rng.random((n, 6, 6)) < .5)
        request = balanced_request(rng, lulc, n, np.ones(1), share=.7)
        projected, report = allocate(request, lulc, layers, rule)
        flows = np.array([[((lulc == i) & (projected == j)).sum() for j in range(1, n + 1)] for i in range(1, n + 1)]) * (1 - np.eye(n, dtype=int))
        assert (flows.sum(axis=1) <= np.maximum(-request, 0)).all() and (flows.sum(axis=0) <= np.maximum(request, 0)).all()
        unmet = not report.met.all()
        n_short += unmet
        if unmet and rule == 'proportional_repaired':
            assert set(report.loc[~report.met, 'reason']) == {'no assignment places the request with these scores'}
        if rule == 'proportional' and 'this split does not place it, another one would' in set(report.reason):
            n_repaired += 1
    assert n_short > 0 and (rule == 'proportional_repaired' or n_repaired > 0)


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
