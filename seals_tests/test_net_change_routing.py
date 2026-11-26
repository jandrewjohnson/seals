"""The net-change allocator in the regional chain: stock check, adjacent routing, allocation and the transition audit, through ProjectFlow.

Same fixture as test_capacity_routing. Region 1 asks cropland +8 and OtherNat -8 over two coarse cells, and its top cell holds no OtherNat.
Allocation is a stand-in for allocation_zones that calls seals_utils.allocate_net_change_for_tile on the inputs allocation reads, as the
gridded tests call the kernel. Both from-to rules are run apart. The proportional split and net-only placement are mechanical
assumptions here, not a donor rule for any project."""
import os

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_utils
import test_capacity_routing as routing
import test_donor_restrictions as donor
from test_regional_demand_feasibility import IDS, LABELS, NDV, write_raster

RULES = ['proportional', 'proportional_repaired']
REPORT = ('allocation_zones', '0_0', 'allocation', 'net_change_allocation_report.csv')


def net_allocation(rule):
    def task(p):
        """Stand-in for allocation_zones and allocation with allocation_method 'net_change', on one tile."""
        if p.run_this:
            lulc = hb.as_array(p.lulc_simplified_paths[p.key_base_year]).astype(np.int64)
            df = seals_utils.prepare_allocation_coefficients(p, pd.read_csv(p.calibration_parameters_source), p.calibration_parameters_source)
            columns = dict(zip(seals_utils.coefficient_class_labels(df), seals_utils.coefficient_class_columns(df)))
            layers = np.array([hb.as_array(path).astype(np.float64) for path in df['data_location']])
            coefficients = df[[columns[label] for label in p.changing_class_labels]].to_numpy(np.float64).T
            types = np.array([{'multiplicative': 1, 'additive': 2}[t] for t in df['type']], dtype=np.int64)
            change = np.array([hb.as_array(path) for path in seals_utils.projected_coarse_change_paths(p)], dtype=np.float64)
            tile_dir = os.path.join(p.cur_dir_parent_dir, *REPORT[:3])
            hb.create_directories(tile_dir)
            after, _, changed = seals_utils.allocate_net_change_for_tile(
                change, lulc, layers, coefficients, types, (lulc != p.lulc_ndv).astype(np.int64), np.array(IDS, dtype=np.int64), list(LABELS),
                hb.as_array(p.aoi_ha_per_cell_fine_path).astype(np.float64), rule, os.path.join(tile_dir, REPORT[3]))
            write_raster(os.path.join(tile_dir, 'lulc_esa_seals7_ssp2_rcp45_luh2-message_bau_%d.tif' % int(p.year)), after.astype(np.int32), 0.25,
                         NDV, gdal.GDT_Int32)
            write_raster(os.path.join(tile_dir, 'cumulative_change_happened.tif'), changed.astype(np.int32), 0.25, -9999, gdal.GDT_Int32)
        return p
    return task


@pytest.fixture
def run_net(monkeypatch):
    def run(root, rule, **kwargs):
        monkeypatch.setattr(donor, 'kernel_allocation', net_allocation(rule))
        transitions, summary, _ = routing.run(root, **kwargs)
        report = pd.read_csv(os.path.join(root, *routing.YEAR_DIR, *REPORT), encoding='utf-8-sig')
        return transitions, summary, report
    return run


def hectare_table(summary):
    """Per class of region 1: GTAP target, routed coarse budget, realized gain, loss and net, residual against the target, and tolerance."""
    rows = summary.loc[1]
    return rows[['intended_net_ha', 'routed_net_ha', 'gross_gain_ha', 'gross_loss_ha', 'realized_net_ha', 'realized_minus_intended_ha',
                 'tolerance_ha', 'target_met', 'unchanged_ha']]


@pytest.mark.parametrize('rule', RULES)
def test_routed_budgets_are_met_and_othernat_pays_even_where_forest_ranks_first(tmp_path, run_net, rule):
    """With forest ranked first in the receiving cell the gridded allocator takes forest (test_capacity_routing). Net change takes the budget's donor."""
    transitions, summary, report = run_net(str(tmp_path), rule, routed=True, bottom_forest=True)
    table = hectare_table(summary)
    assert table['target_met'].all() and (table['realized_minus_intended_ha'].fillna(0).abs() == 0).all()
    assert routing.flow(transitions, 'othernat', 'cropland') == 8.0 and routing.flow(transitions, 'forest', 'cropland') == 0.0
    assert report['met'].all() and table.loc['cropland', 'routed_net_ha'] == 8.0


@pytest.mark.parametrize('rule', RULES)
def test_an_unrouted_budget_the_cell_cannot_pay_is_reported_in_the_cell_and_in_the_region(tmp_path, run_net, rule):
    """Without routing the top cell is asked for OtherNat it does not hold. Nothing else pays for it, and both reports say so."""
    transitions, summary, report = run_net(str(tmp_path), rule, routed=False)
    unmet = report[~report['met']].set_index('class_label')['reason'].to_dict()
    assert unmet == {'othernat': 'loss exceeds the land that may change', 'cropland': 'impossible with these scores and requests'}
    table = hectare_table(summary)
    assert table.loc['cropland', 'realized_minus_intended_ha'] == -4.0 and table.loc['othernat', 'realized_minus_intended_ha'] == 4.0
    assert not table.loc['cropland', 'target_met'] and not table.loc['othernat', 'target_met']
    assert routing.flow(transitions, 'forest', 'cropland') == 0.0


def test_a_missed_regional_target_stops_the_run_when_asked(tmp_path, run_net, monkeypatch):
    from seals import seals_main
    audit = seals_main.regional_transitions

    def strict(p):
        p.regional_targets_must_be_met = True
        return audit(p)
    strict.__name__ = 'regional_transitions'
    monkeypatch.setattr(seals_main, 'regional_transitions', strict)
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run_net(str(tmp_path), 'proportional', routed=False)



@pytest.fixture
def audit_mode(monkeypatch):
    """Sets regional_targets_must_be_met on every audit call from mode['strict'], so one test can switch it between runs."""
    from seals import seals_main
    audit = seals_main.regional_transitions
    mode = {'strict': True}

    def wrapped(p):
        p.regional_targets_must_be_met = mode['strict']
        return audit(p)
    wrapped.__name__ = 'regional_transitions'
    monkeypatch.setattr(seals_main, 'regional_transitions', wrapped)
    return mode


def audit_summary(root):
    return os.path.join(root, *routing.YEAR_DIR, 'regional_transitions', 'regional_transitions_summary.csv')


def test_a_strict_rerun_rejects_the_same_cached_failure_again(tmp_path, run_net, audit_mode):
    """The first strict run saves its tables and provenance, then raises. Rerunning unchanged reuses those tables and must raise again."""
    root = str(tmp_path)
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run_net(root, 'proportional', routed=False)
    stamp = os.stat(audit_summary(root)).st_mtime_ns
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run_net(root, 'proportional', routed=False)
    assert os.stat(audit_summary(root)).st_mtime_ns == stamp          # judged again from the cached table, not recomputed


def test_a_strict_run_rejects_a_failure_a_permissive_run_cached(tmp_path, run_net, audit_mode):
    root = str(tmp_path)
    audit_mode['strict'] = False
    _, summary, _ = run_net(root, 'proportional', routed=False)
    assert not summary['target_met'].all()
    stamp = os.stat(audit_summary(root)).st_mtime_ns
    audit_mode['strict'] = True
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run_net(root, 'proportional', routed=False)
    assert os.stat(audit_summary(root)).st_mtime_ns == stamp


def test_a_cached_success_is_reused_and_still_passes_strict(tmp_path, run_net, audit_mode):
    root = str(tmp_path)
    run_net(root, 'proportional', routed=True)
    stamp = os.stat(audit_summary(root)).st_mtime_ns
    _, summary, _ = run_net(root, 'proportional', routed=True)
    assert os.stat(audit_summary(root)).st_mtime_ns == stamp and summary['target_met'].all()


def test_strict_mode_refuses_a_summary_it_cannot_check():
    """A table without the one-pixel tolerance (an older version's) passes with a warning when permissive and raises when strict."""
    old = pd.DataFrame({'region_id': [1], 'class_label': ['cropland'], 'realized_minus_intended_ha': [0.0]})
    seals_utils.check_regional_targets(old, 2018, False, 1e-6)
    with pytest.raises(NameError, match='lacks tolerance_ha, so its targets cannot be checked'):
        seals_utils.check_regional_targets(old, 2018, True, 1e-6)

@pytest.mark.parametrize('rule', RULES)
def test_protected_othernat_is_left_unchanged(tmp_path, run_net, rule):
    lulc, layer = routing.protected_top_othernat()
    _, summary, _ = run_net(str(tmp_path), rule, routed=True, lulc=lulc, layer=layer)
    after = hb.as_array(os.path.join(str(tmp_path), *routing.YEAR_DIR, *REPORT[:3], 'lulc_esa_seals7_ssp2_rcp45_luh2-message_bau_2018.tif'))
    assert (after[2, 0:4] == 5).all() and hectare_table(summary)['target_met'].all()


@pytest.mark.parametrize('rule', RULES)
def test_unequal_pixel_areas_meet_each_region_within_one_pixel(tmp_path, run_net, rule):
    ha = np.repeat((1.0 + 0.25 * (np.arange(8) % 4))[:, None], 8, axis=1)
    _, summary, report = run_net(str(tmp_path), rule, routed=True, ha=ha)
    table = hectare_table(summary)
    assert table['target_met'].all() and table['tolerance_ha'].max() == ha.max()
    assert report['met'].all()


def test_land_is_conserved_and_region_2_is_untouched(tmp_path, run_net):
    transitions, summary, _ = run_net(str(tmp_path), 'proportional', routed=True)
    for region_id in (1, 2):
        rows = summary.loc[region_id]
        assert rows['before_ha'].sum() == rows['after_ha'].sum()
    assert (summary.loc[2, 'gross_gain_ha'] == 0).all() and (summary.loc[2, 'gross_loss_ha'] == 0).all()


def test_the_tile_function_needs_a_rule_and_returns_what_allocation_writes(tmp_path):
    lulc = np.repeat([1, 2], 8).reshape(4, 4).astype(np.int64)
    args = (np.array([3., -3.]).reshape(2, 1, 1), lulc, np.ones((1, 4, 4)), np.ones((2, 1)), np.array([2]), np.ones((4, 4), np.int64),
            np.array([1, 2]), ['a', 'b'], np.ones((4, 4)))
    with pytest.raises(NameError, match='net_change_from_to_rule'):
        seals_utils.allocate_net_change_for_tile(*args, None, str(tmp_path / 'r.csv'))
    after, placed, changed = seals_utils.allocate_net_change_for_tile(*args, 'proportional', str(tmp_path / 'r.csv'))
    assert changed.sum() == 3 and placed[0].sum() == 3 and placed[1].sum() == 0 and np.array_equal(changed, after != lulc)
    assert list(pd.read_csv(tmp_path / 'r.csv', encoding='utf-8-sig')['class_label']) == ['a', 'b']


@pytest.mark.parametrize('rule', RULES)
def test_fractional_requests_every_cell_may_round_away_are_refused_for_the_region(rule):
    """40 coarse cells each ask cropland +0.3 ha from OtherNat on 1 ha pixels. Each cell is within its own one-pixel tolerance and placing
    nothing, so every cell reports met, yet the region asked 12 ha and got none. The regional check judges the summed residual and refuses.
    The sums here come from the allocator's own report, not from regional_transitions over a 40-cell region."""
    start = np.full((4, 40), 2, dtype=np.int64)
    signed = np.stack([np.full((2, 20), 0.3), np.full((2, 20), -0.3)])
    after, report = seals_utils.allocate_net_change(signed, start, np.ones((1, 4, 40)), np.ones((2, 1)), np.array([2]), np.ones((4, 40), dtype=np.int64),
                                                    np.array([1, 2]), np.ones((4, 40)), rule)
    assert report['met'].all() and int((after == 1).sum()) == 0
    residual = report.groupby('class_id')['residual_ha'].sum()
    summary = pd.DataFrame({'region_id': [1, 1], 'class_label': ['cropland', 'othernat'], 'realized_minus_intended_ha': [residual[1], residual[2]],
                            'tolerance_ha': [1.0, 1.0]})
    assert residual[1] == pytest.approx(-12.0)
    with pytest.raises(NameError, match='region 1 cropland -12.000 ha'):
        seals_utils.check_regional_targets(summary, 2018, True, 1e-6)
