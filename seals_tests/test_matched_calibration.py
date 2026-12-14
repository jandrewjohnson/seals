"""Projection-matched calibration: option contract, request derivation, start-year predictors, task parity, legacy identity,
provenance and stale-cache refusal. Runs the real calibration and allocation task functions on a tiny synthetic world.

These tests establish implementation consistency only. They say nothing about predictive skill or hectare closure.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import hazelbean as hb

from seals import seals_utils

import matched_calibration_fixture as fx


def calibrate_in(root, method=None, protected=None, protected_coefficient=1.0, **settings):
    """Fresh root: build the world, run the real calibration tasks, return (p, paths, zones_dir)."""
    paths = fx.build_world(str(root), protected)
    p = fx.base_project(str(root), paths, fx.END_YEAR)
    if method is not None:
        p.calibration_allocation_method = method
    for key, value in settings.items():
        setattr(p, key, value)
    p.local_data_regressors_starting_values_path = fx.write_starting_coefficients(
        p, os.path.join(str(root), 'regressors', 'starting.csv'), paths['protected'], protected_coefficient)
    zones_dir = fx.run_calibration(p)
    return p, paths, zones_dir


def outputs(zones_dir):
    """Trained coefficients (without data_location) and the calibration's final map."""
    coefficients = pd.read_csv(os.path.join(zones_dir, 'trained_coefficients_zone_0_0.csv')).drop(columns=['data_location'])
    return coefficients, hb.as_array(os.path.join(zones_dir, 'lulc_projected.tif'))


def provenance(zones_dir):
    with open(os.path.join(zones_dir, 'trained_coefficients_zone_0_0_provenance.json')) as f:
        return json.load(f)


# ---------------------------------------------------------------- option contract

@pytest.mark.parametrize('value', [None, '', '  ', float('nan')])
def test_blank_or_absent_option_resolves_to_the_change_matrix_default(value):
    class P:
        pass
    p = P()
    if value is not None:
        p.calibration_allocation_method = value
    assert seals_utils.resolve_calibration_allocation_method(p) == 'change_matrix'


def test_unknown_option_and_unsupported_allocator_fail_clearly():
    class P:
        pass
    p = P()
    p.calibration_allocation_method = 'gridded'
    with pytest.raises(NameError, match='must be one of'):
        seals_utils.resolve_calibration_allocation_method(p)
    p.calibration_allocation_method, p.allocation_method = 'projection', 'net_change'
    with pytest.raises(NameError, match='only the gridded'):
        seals_utils.resolve_calibration_allocation_method(p)
    p.allocation_method = 'gridded'
    assert seals_utils.resolve_calibration_allocation_method(p) == 'projection'


# ---------------------------------------------------------------- legacy identity

def test_omitted_and_explicit_change_matrix_give_identical_outputs_and_record_the_method(tmp_path):
    _, _, omitted = calibrate_in(tmp_path / 'omitted')
    _, _, explicit = calibrate_in(tmp_path / 'explicit', 'change_matrix')
    (coef_a, map_a), (coef_b, map_b) = outputs(omitted), outputs(explicit)
    pd.testing.assert_frame_equal(coef_a, coef_b)
    np.testing.assert_array_equal(map_a, map_b)
    assert provenance(omitted)['settings']['allocator'] == 'seals_allocation_from_change_matrix'
    assert not os.path.exists(os.path.join(omitted, 'observed_net_requests_ha.csv'))


# ---------------------------------------------------------------- requests

def test_requests_are_the_exact_class_area_differences_with_unequal_pixel_areas(tmp_path):
    p, paths, zones_dir = calibrate_in(tmp_path / 'r', 'projection')
    table = pd.read_csv(os.path.join(zones_dir, 'observed_net_requests_ha.csv'))
    ha = fx.hectares_per_fine_cell()
    valid = (fx.START != fx.NDV) & (fx.END != fx.NDV)
    uniform = ha.reshape(2, 4, 2, 4).sum(axis=(1, 3)) / 16.0  # the legacy prepare step's per-pixel area
    uniform_differs = False
    for row in table.itertuples():
        block = (slice(4 * row.coarse_row, 4 * row.coarse_row + 4), slice(4 * row.coarse_col, 4 * row.coarse_col + 4))
        end = (ha[block] * ((fx.END[block] == row.class_id) & valid[block])).sum()
        start = (ha[block] * ((fx.START[block] == row.class_id) & valid[block])).sum()
        assert row.observed_net_ha == pytest.approx(end - start, abs=1e-9)
        assert row.request_passed_ha == (row.observed_net_ha if row.changing else 0.0)
        count = ((fx.END[block] == row.class_id) & valid[block]).sum() - ((fx.START[block] == row.class_id) & valid[block]).sum()
        uniform_differs |= abs(count * uniform[row.coarse_row, row.coarse_col] - row.observed_net_ha) > 1e-6
    assert uniform_differs  # the fixture would catch a uniform-area request
    assert (table.observed_net_ha < 0).any() and (table.observed_net_ha == 0).any()
    non_changing = table[~table.changing]
    assert (non_changing.observed_net_ha != 0).any() and (non_changing.request_passed_ha == 0).all()  # water/other reported, not passed


def test_an_infeasible_request_is_kept_and_its_residual_reported(tmp_path):
    _, _, zones_dir = calibrate_in(tmp_path / 'inf', 'projection', protected=fx.protection_mask(), protected_coefficient=0.0)
    table = pd.read_csv(os.path.join(zones_dir, 'observed_net_requests_ha.csv'))
    cell = table[(table.class_label == 'cropland') & (table.coarse_row == 1) & (table.coarse_col == 1)].iloc[0]
    assert cell.request_passed_ha > 0 and cell.realised_net_ha == 0.0
    assert cell.residual_ha == pytest.approx(cell.request_passed_ha)


# ---------------------------------------------------------------- start-year predictors

def test_projection_mode_reads_start_year_products_and_end_year_products_cannot_leak(tmp_path):
    p, paths, zones_dir = calibrate_in(tmp_path / 'clean', 'projection')
    records = provenance(zones_dir)['predictors']
    dated = [r for r in records if r['kind'] != 'static']
    assert dated and all(r['year'] == fx.START_YEAR and '/%d/' % fx.START_YEAR in r['used'] for r in dated)
    assert all('/%d/' % fx.END_YEAR in r['listed'] for r in dated)
    assert {r['spatial_regressor_name'] for r in records if r['kind'] == 'static'} == {'soil', 'protected'}
    # Poison every end-year product: a projection-mode fit must not change.
    root = tmp_path / 'poisoned'
    poisoned_paths = fx.build_world(str(root))
    for directory, _, files in os.walk(os.path.join(poisoned_paths['fine_processed_inputs_dir'])):
        if os.sep + str(fx.END_YEAR) in directory:
            for name in files:
                fx.write_raster(os.path.join(directory, name), np.random.default_rng(0).random((8, 8)) * 100, fx.FINE)
    q = fx.base_project(str(root), poisoned_paths, fx.END_YEAR)
    q.calibration_allocation_method = 'projection'
    q.local_data_regressors_starting_values_path = fx.write_starting_coefficients(
        q, os.path.join(str(root), 'regressors', 'starting.csv'), poisoned_paths['protected'])
    poisoned_dir = fx.run_calibration(q)
    (coef_a, map_a), (coef_b, map_b) = outputs(zones_dir), outputs(poisoned_dir)
    pd.testing.assert_frame_equal(coef_a, coef_b)
    np.testing.assert_array_equal(map_a, map_b)


def test_a_missing_start_year_product_or_an_undatable_row_is_refused(tmp_path):
    paths = fx.build_world(str(tmp_path / 'm'))
    p = fx.base_project(str(tmp_path / 'm'), paths, fx.END_YEAR)
    start = fx.write_starting_coefficients(p, os.path.join(str(tmp_path / 'm'), 'regressors', 'starting.csv'), paths['protected'])
    df = pd.read_csv(start)
    missing = seals_utils.lulc_derived_regressor_path(p, 'presence', 'forest', fx.START_YEAR)
    kept = open(missing, 'rb').read()
    os.remove(missing)
    with pytest.raises(NameError, match='has no 2000 product'):
        seals_utils.date_lulc_derived_regressors(p, df, fx.START_YEAR)
    with open(missing, 'wb') as f:
        f.write(kept)
    df.loc[df.spatial_regressor_name == 'urban_presence', 'data_location'] = '/somewhere/else/urban.tif'
    with pytest.raises(NameError, match='Cannot date regressor urban_presence'):
        seals_utils.date_lulc_derived_regressors(p, df, fx.START_YEAR)


# ---------------------------------------------------------------- task-level parity and search provenance

def test_projection_mode_candidate_equals_the_production_projection_task(tmp_path):
    """The calibration's selected map equals the real allocation() map for the same coefficients, start map, start-year
    predictors, requests and settings, in a case with competing receivers, nodata, protected cells, zero and negative
    requests, unequal areas and an infeasible request."""
    p, paths, zones_dir = calibrate_in(tmp_path / 'cal', 'projection', protected=fx.protection_mask(), protected_coefficient=0.0)
    record = provenance(zones_dir)
    trained = pd.read_csv(os.path.join(zones_dir, 'trained_coefficients_zone_0_0.csv'))
    used = {r['spatial_regressor_name']: r['used'] for r in record['predictors']}
    trained['data_location'] = trained['spatial_regressor_name'].map(used)
    coefficients_path = os.path.join(str(tmp_path), 'selected_with_start_year_predictors.csv')
    trained.to_csv(coefficients_path, index=False)
    for label, values in record['selected_coefficients'].items():
        np.testing.assert_allclose(trained['class_' + label].values, values)
    # round_trip: the default parser can move the last bit, and an observed request that equals a sum of pixel areas
    # sits exactly on the allocator's goal_left > 0 edge, so one bit decides whether one more pixel is placed.
    table = pd.read_csv(os.path.join(zones_dir, 'observed_net_requests_ha.csv'), float_precision='round_trip')
    requests = {label: table[table.class_label == label].sort_values(['coarse_row', 'coarse_col']).request_passed_ha.values.reshape(2, 2)
                for label in fx.CHANGING_LABELS}
    assert any((v < 0).any() for v in requests.values()) and any((v == 0).any() for v in requests.values())
    assert sum((v > 0).any() for v in requests.values()) >= 2  # competing receiving classes
    q = fx.base_project(str(tmp_path / 'cal'), paths, fx.START_YEAR)
    q.allow_contracting = p.allow_contracting
    projected_path = fx.run_projection(q, coefficients_path, requests, fx.END_YEAR, fx.START_YEAR, prepare=True)
    projected = hb.as_array(projected_path).astype(np.int64)
    calibrated = hb.as_array(os.path.join(zones_dir, 'lulc_projected.tif')).astype(np.int64)
    valid = (fx.START != fx.NDV) & (fx.END != fx.NDV)
    np.testing.assert_array_equal(projected[valid], calibrated[valid])
    np.testing.assert_array_equal(projected[~valid], fx.START[~valid])
    assert (projected[fx.protection_mask() == 1] == fx.START[fx.protection_mask() == 1]).all()  # protected cells unchanged


def test_the_bounded_search_is_repeatable_and_its_selection_is_recorded(tmp_path):
    _, _, first = calibrate_in(tmp_path / 'a', 'projection')
    _, _, second = calibrate_in(tmp_path / 'b', 'projection')
    (coef_a, map_a), (coef_b, map_b) = outputs(first), outputs(second)
    pd.testing.assert_frame_equal(coef_a, coef_b)
    np.testing.assert_array_equal(map_a, map_b)
    start = pd.read_csv(os.path.join(str(tmp_path / 'a'), 'regressors', 'local_data_regressors_starting_values.csv'))
    moved = [label for label in fx.CHANGING_LABELS if not np.allclose(coef_a['class_' + label].values, start['class_' + label].values)]
    assert moved  # the search selected a candidate other than the start
    settings = provenance(first)['settings']
    assert settings['calibration_allocation_method'] == 'projection' and settings['allocator'] == 'seals_allocation_gridded_input'
    assert settings['objective'].startswith('total_change / (overall_similarity_score + 1)')


# ---------------------------------------------------------------- provenance and stale caches

@pytest.mark.parametrize('first, second', [('change_matrix', 'projection'), ('projection', 'change_matrix')])
def test_a_tile_made_under_one_method_is_refused_under_the_other(tmp_path, first, second):
    """The method is resolved once per ProjectFlow (calibration_allocation_method_resolved), so the other method comes
    from a new ProjectFlow on the same root, as a second run would."""
    p, paths, zones_dir = calibrate_in(tmp_path, first)

    def rerun(method):
        q = fx.base_project(str(tmp_path), paths, fx.END_YEAR)
        q.calibration_allocation_method = method
        q.local_data_regressors_starting_values_path = p.local_data_regressors_starting_values_path
        return fx.run_calibration(q)
    with pytest.raises(NameError, match='calibration_allocation_method stored'):
        rerun(second)
    rerun(first)  # same settings: reused, no error


def test_the_resolved_method_cannot_be_switched_on_the_same_projectflow(tmp_path):
    p, paths, zones_dir = calibrate_in(tmp_path, 'projection')
    p.calibration_allocation_method = 'change_matrix'  # e.g. a later scenario row re-hydrating p
    assert seals_utils.resolve_calibration_allocation_method(p) == 'projection'


def test_a_changed_projection_setting_is_refused_and_a_sidecarless_tile_only_passes_as_legacy(tmp_path):
    p, paths, zones_dir = calibrate_in(tmp_path, 'projection')
    p.allow_contracting = 1
    with pytest.raises(NameError, match='allow_contracting stored 0 now 1'):
        fx.run_calibration(p)
    os.remove(os.path.join(zones_dir, 'trained_coefficients_zone_0_0_provenance.json'))
    p.allow_contracting = 0
    with pytest.raises(NameError, match='no provenance'):
        fx.run_calibration(p)
    q = fx.base_project(str(tmp_path), paths, fx.END_YEAR)
    q.local_data_regressors_starting_values_path = p.local_data_regressors_starting_values_path
    assert seals_utils.check_calibration_cache(q, os.path.join(zones_dir, 'trained_coefficients_zone_0_0.csv'))
