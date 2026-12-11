"""Projection-matched calibration through the real task chain.

The world, the run and the projection path are in
matched_calibration_pipeline.py: real scenario loading and initializer, real binaries, convolutions, starting values,
calibration iterator with pruning, combined table, prepare_allocation_coefficients and allocation.

These establish implementation consistency on a synthetic world only: nothing about predictive skill, hectare closure
or production adoption.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
from osgeo import gdal

import hazelbean as hb

import matched_calibration_pipeline as mp

W, X, U = mp.W, mp.X, mp.U


@pytest.fixture(scope='module')
def projection_run(tmp_path_factory):
    return mp.run(tmp_path_factory.mktemp('projection'))


@pytest.fixture(scope='module')
def legacy_run(tmp_path_factory):
    return mp.run(tmp_path_factory.mktemp('legacy'), methods=('',))


def zones_dir(p, tile):
    return os.path.join(p.intermediate_dir, 'calibration', tile, 'calibration_zones')


def provenance(p, tile):
    with open(os.path.join(zones_dir(p, tile), 'trained_coefficients_zone_' + tile + '_provenance.json')) as f:
        return json.load(f)


def calibrated_map(p, tile):
    return hb.as_array(os.path.join(zones_dir(p, tile), 'lulc_projected.tif')).astype(np.int64)


# ---------------------------------------------------------------- start-year convolutions

def test_projection_generates_and_reads_start_year_convolutions_legacy_does_not(projection_run, legacy_run):
    p, _ = projection_run
    q, _ = legacy_run
    for year in (mp.START_YEAR, mp.END_YEAR):
        assert os.path.exists(os.path.join(p.fine_processed_inputs_dir, 'lulc', 'esa', 'seals7', 'convolutions', str(year),
                                           'convolution_esa_seals7_%d_cropland_gaussian_1.tif' % year))
    assert not os.path.exists(os.path.join(q.fine_processed_inputs_dir, 'lulc', 'esa', 'seals7', 'convolutions', str(mp.START_YEAR)))
    for tile in mp.calibration_tiles(p):
        dated = [r for r in provenance(p, tile)['predictors'] if r['kind'] != 'static']
        assert dated and all(r['year'] == mp.START_YEAR and os.sep + str(mp.START_YEAR) + os.sep in r['used'] for r in dated)


# ---------------------------------------------------------------- pruning by per-pixel net hectares

def test_count_neutral_tile_is_kept_by_projection_and_pruned_by_legacy(projection_run, legacy_run):
    p, _ = projection_run
    q, _ = legacy_run
    swap, unchanged = mp.tile_id(p, 0, 1), mp.tile_id(p, 1, 0)
    assert swap in mp.calibration_tiles(p) and unchanged not in mp.calibration_tiles(p)
    assert swap not in mp.calibration_tiles(q) and unchanged not in mp.calibration_tiles(q)  # legacy pruning unchanged
    table = pd.read_csv(os.path.join(zones_dir(p, swap), 'observed_net_requests_ha.csv'))
    cropland = table[table.class_label == 'cropland'].observed_net_ha.values[0]
    assert cropland == pytest.approx(mp.hectares_per_fine_cell()[0, 20] - mp.hectares_per_fine_cell()[11, 15])


# ---------------------------------------------------------------- presence constraints in the search

def test_constraint_rows_are_imposed_before_the_search_and_never_move(projection_run):
    """Every multiplicative row of each trained tile equals apply_presence_constraints of the starting table, the same
    function prepare_allocation_coefficients applies before projection: the search never perturbs them."""
    from seals import seals_utils
    p, _ = projection_run
    start = pd.read_csv(p.local_data_regressors_starting_values_path)
    expected = seals_utils.apply_presence_constraints(start, p.all_class_labels, p.changing_class_labels,
                                                      seals_utils.resolve_additional_protected_class_labels(p))
    columns = ['class_' + c for c in mp.CHANGING_LABELS]
    multiplicative = expected.type == 'multiplicative'
    assert (expected.loc[expected.spatial_regressor_name.isin(['water_presence_constraint', 'other_presence_constraint']), columns].values == 0).all()
    for tile, path in mp.calibration_tiles(p).items():
        trained = pd.read_csv(path)
        np.testing.assert_array_equal(trained.loc[multiplicative, columns].values, expected.loc[multiplicative, columns].values)


@pytest.mark.parametrize('settings', [{}, {'additional_protected_class_labels': ['urban']}, {'allow_contracting': 1}])
def test_calibrated_maps_never_place_on_protected_classes(tmp_path, settings):
    """Water, other (and urban when declared protected) carry the highest soil score: without the constraints the fit
    places on them."""
    p, _ = mp.run(tmp_path, **settings)
    start, _ = mp.maps()
    protected = [W, X] + ([U] if settings.get('additional_protected_class_labels') else [])
    for tile in mp.calibration_tiles(p):
        rows, cols = mp.tile_slice(*[int(i) for i in _coarse_of(p, tile)])
        calibrated = calibrated_map(p, tile)
        mask = np.isin(start[rows, cols], protected)
        np.testing.assert_array_equal(calibrated[mask], start[rows, cols][mask])
        table = pd.read_csv(os.path.join(zones_dir(p, tile), 'observed_net_requests_ha.csv'))
        if settings.get('allow_contracting'):
            # No -1 wraparound onto the last changing class: nothing realises more than a pixel beyond its request.
            changing = table[table.changing & (table.request_passed_ha > 0)]
            assert (changing.realised_net_ha - changing.request_passed_ha < mp.hectares_per_fine_cell().max()).all()


def _coarse_of(p, tile):
    for r in range(2):
        for c in range(2):
            if mp.tile_id(p, r, c) == tile:
                return r, c
    raise KeyError(tile)


# ---------------------------------------------------------------- task parity through the real chain

@pytest.mark.parametrize('settings', [{}, {'allow_contracting': 1}, {'additional_protected_class_labels': ['urban']}])
def test_calibrated_map_equals_real_allocation_with_float64_requests(tmp_path, settings):
    """Combined table -> prepare_allocation_coefficients -> allocation() from the start map, with the tile's observed
    requests written as Float64 GeoTIFFs, reproduces every cell of the calibration's final map, including cells missing
    at the start only and cells missing in both years."""
    p, _ = mp.run(tmp_path, **settings)
    for tile in mp.calibration_tiles(p):
        projected = mp.project_tile(p, tile, mp.tile_requests(zones_dir(p, tile)))
        np.testing.assert_array_equal(projected, calibrated_map(p, tile))


def test_float32_quantized_requests_differ_only_at_knife_edge_cells(projection_run):
    """SEALS writes projection demand rasters as Float64 (the parity test above). Requests quantized elsewhere, for
    example supplied as Float32 GeoTIFFs, are rounded: an observed request equals a sum of pixel areas, so the allocator's
    goal_left > 0 test sits on its edge and rounding can add or drop one pixel. Reported, not corrected."""
    p, _ = projection_run
    report = {}
    for tile in mp.calibration_tiles(p):
        requests = mp.tile_requests(zones_dir(p, tile))
        projected = mp.project_tile(p, tile, requests, data_type=gdal.GDT_Float32, root_name='allocation_float32')
        calibrated = calibrated_map(p, tile)
        rounded = [label for label, v in requests.items() if np.any(v.astype(np.float32).astype(np.float64) != v)]
        n_diff = int((projected != calibrated).sum())
        report[tile] = {'differing_pixels': n_diff, 'requests_changed_by_float32': rounded}
        assert n_diff <= 2 * len(rounded)  # at most one pixel placed or dropped per rounded request, plus its displacement
    print('float32 quantized request report', report)


# ---------------------------------------------------------------- end-only missing observations

def test_end_only_missing_observation_is_refused(tmp_path):
    def drop_end_observation(end):
        end[13, 13] = mp.NDV  # observed othernat in START_YEAR
        return end
    with pytest.raises(NameError, match='end-only missing observations'):
        mp.run(tmp_path, end_override=drop_end_observation)


def test_end_only_missing_observation_in_an_otherwise_unchanged_tile_is_refused(tmp_path):
    """The no-change tile (1, 0) would be pruned; a cell missing at the end keeps it, so the refusal is reached."""
    def drop_end_observation(end):
        end[14, 2] = mp.NDV  # observed in START_YEAR, tile (1, 0)
        return end
    with pytest.raises(NameError, match='end-only missing observations'):
        mp.run(tmp_path, end_override=drop_end_observation)


def test_an_end_map_changed_after_pruning_refuses_the_cached_tile_selection(tmp_path):
    """The block-list cache itself refuses, before any active tile's provenance is consulted: a tile pruned as
    unchanged has no provenance of its own."""
    p, paths = mp.run(tmp_path)
    start, end = mp.maps()
    end[14, 2] = mp.NDV  # in the pruned tile (1, 0)
    mp.write_raster(paths['lulc'][mp.END_YEAR], end, mp.FINE, mp.NDV, gdal.GDT_Byte)
    q = mp.make_project(str(tmp_path), paths, ('projection',))
    with pytest.raises(NameError, match=r'Cached calibration block lists .* selected from different inputs or settings \(lulc_end\)'):
        q.execute()


def test_a_changed_block_subset_refuses_the_cached_tile_selection(tmp_path):
    p, paths = mp.run(tmp_path)
    q = mp.make_project(str(tmp_path), paths, ('projection',), subset_of_blocks_to_run=[0])
    with pytest.raises(NameError, match=r'selected from different inputs or settings \(subset_of_blocks_to_run\)'):
        q.execute()


def test_no_tile_with_observed_change_is_refused_by_name_and_caches_nothing(tmp_path):
    start, _ = mp.maps()
    with pytest.raises(NameError, match='No calibration tile has observed net change'):
        mp.run(tmp_path, end_override=lambda end: start.copy())
    assert not os.path.exists(os.path.join(str(tmp_path), 'project', 'intermediate', 'calibration', 'fine_blocks_list.csv'))


def test_start_only_missing_cell_is_not_placeable_and_requests_count_only_start_observed_cells(projection_run):
    p, _ = projection_run
    tile = mp.tile_id(p, 1, 1)
    assert calibrated_map(p, tile)[4, 6] == mp.NDV  # (16, 18) in the world
    record = provenance(p, tile)
    assert record['pixels_missing_at_start_observed_at_end'] == 1
    table = pd.read_csv(os.path.join(zones_dir(p, tile), 'observed_net_requests_ha.csv'))
    start, end = mp.maps()
    ha = mp.hectares_per_fine_cell()
    rows, cols = mp.tile_slice(1, 1)
    observed = start[rows, cols] != mp.NDV
    for label, k in zip(mp.CHANGING_LABELS, range(1, 6)):
        expected = (ha[rows, cols] * ((end[rows, cols] == k) & observed)).sum() - (ha[rows, cols] * ((start[rows, cols] == k) & observed)).sum()
        assert table[table.class_label == label].observed_net_ha.values[0] == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------- stale tiles and combined tables

def test_changed_protection_or_warm_start_refuses_the_stored_tiles(tmp_path):
    p, paths = mp.run(tmp_path)
    q = mp.make_project(str(tmp_path), paths, ('projection',), additional_protected_class_labels=['urban'])
    with pytest.raises(NameError, match='additional_protected_class_labels'):
        q.execute()
    warm_start = os.path.join(str(tmp_path), 'warm_start.csv')
    trained = pd.read_csv(p.combined_calibration_file_path)
    trained.to_csv(warm_start, index=False)
    r = mp.make_project(str(tmp_path), paths, ('projection',), warm_start_coefficients_path=warm_start)
    with pytest.raises(NameError, match='warm_start_md5'):
        r.execute()


def test_a_combined_table_that_no_longer_matches_its_tiles_is_refused(tmp_path):
    p, paths = mp.run(tmp_path)
    tile, path = next(iter(mp.calibration_tiles(p).items()))
    df = pd.read_csv(path)
    df.loc[df.spatial_regressor_name == 'soil', 'class_cropland'] += 1.0  # a refit with different coefficients
    df.to_csv(path, index=False)
    q = mp.make_project(str(tmp_path), paths, ('projection',))
    with pytest.raises(NameError, match='no longer match their tiles'):
        q.execute()


def test_a_combined_table_without_provenance_is_reused_only_as_legacy(tmp_path):
    p, paths = mp.run(tmp_path, methods=('',))
    os.remove(os.path.splitext(p.combined_calibration_file_path)[0] + '_provenance.json')
    q = mp.make_project(str(tmp_path), paths, ('',))
    q.execute()  # a pre-provenance legacy table is accepted


@pytest.mark.parametrize('first, second', [('', 'projection'), ('projection', 'change_matrix')])
def test_a_root_fitted_under_one_method_refuses_the_other(tmp_path, first, second):
    p, paths = mp.run(tmp_path, methods=(first,))
    q = mp.make_project(str(tmp_path), paths, (second,))
    with pytest.raises(NameError, match='block lists'):
        q.execute()


def test_a_repeated_run_with_the_same_settings_reuses_everything(tmp_path):
    p, paths = mp.run(tmp_path)
    before = {t: hb.hash_file_path(path, 'md5') for t, path in mp.calibration_tiles(p).items()}
    q = mp.make_project(str(tmp_path), paths, ('projection',))
    q.execute()
    assert before == {t: hb.hash_file_path(path, 'md5') for t, path in mp.calibration_tiles(q).items()}


# ---------------------------------------------------------------- the scenarios CSV column

def test_the_csv_column_selects_the_method_and_survives_the_scenario_row_loops(tmp_path):
    p, _ = mp.run(tmp_path, methods=('projection', ''))
    assert p.calibration_allocation_method_resolved == 'projection'
    for tile in mp.calibration_tiles(p):
        assert provenance(p, tile)['settings']['calibration_allocation_method'] == 'projection'


@pytest.mark.parametrize('methods', [('projection', 'change_matrix'), ('change_matrix', 'projection')])
def test_conflicting_csv_rows_are_refused(tmp_path, methods):
    paths = mp.build_world(str(tmp_path))
    with pytest.raises(NameError, match='on different rows'):
        mp.make_project(str(tmp_path), paths, methods)


def test_an_attribute_that_contradicts_the_csv_is_refused(tmp_path):
    paths = mp.build_world(str(tmp_path))
    with pytest.raises(NameError, match='scenarios CSV is authoritative'):
        mp.make_project(str(tmp_path), paths, ('projection',), attribute_method='change_matrix')


# ---------------------------------------------------------------- warm start and plot labels

def test_projection_honours_the_warm_start_and_labels_plots_by_changing_class(tmp_path, monkeypatch):
    """The warm-start values reach the search's starting coefficients (the constraint block is rebuilt afterwards, as in
    prepare_allocation_coefficients, so a fitted row is used to observe it), and class similarity plots carry the
    changing-class labels the projection allocator returns them in."""
    from seals import seals_main
    paths = mp.build_world(str(tmp_path))
    p = mp.make_project(str(tmp_path), paths, ('projection',), write_calibration_generation_arrays=1)
    tiles = [mp.tile_id(p, r, c) for r in range(2) for c in range(2)]
    start_path = os.path.join(str(tmp_path), 'warm_start.csv')
    rows = [{'spatial_regressor_name': 'soil', 'calibration_block_index': t + '_1_1', 'class_cropland': 123.0} for t in tiles]
    pd.DataFrame(rows).to_csv(start_path, index=False)
    p.warm_start_coefficients_path = start_path
    seen = []
    search = seals_main.search_calibration_coefficients

    def spy(p_, df, starting_coefficients_2d, *args, **kwargs):
        column = list(df.spatial_regressor_name).index('soil')
        seen.append(starting_coefficients_2d[list(p_.changing_class_labels).index('cropland'), column])
        return search(p_, df, starting_coefficients_2d, *args, **kwargs)
    monkeypatch.setattr(seals_main, 'search_calibration_coefficients', spy)
    p.execute()
    assert seen and all(v == 123.0 for v in seen)
    for tile in mp.calibration_tiles(p):
        assert provenance(p, tile)['settings']['warm_start_md5'] == hb.hash_file_path(start_path, 'md5')
        written = sorted(f for f in os.listdir(zones_dir(p, tile)) if f.endswith('_similarity_plot.tif') and f.startswith('class_'))
        assert written == sorted('class_' + label + '_similarity_plot.tif' for label in mp.CHANGING_LABELS)
