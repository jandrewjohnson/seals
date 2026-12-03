"""The real allocation_zones and allocation tasks through ProjectFlow, year after year, on a tiny synthetic grid.

One processing zone of 2 x 2 degrees: 8 x 8 fine pixels of 0.25 degrees and 2 x 2 coarse cells of 1 degree, so the block lists are the ones
hazelbean computes from the bounding box. allocation_zones drops a year whose coarse change is zero everywhere, exactly as in a full run, so
that year writes no tile. Allocation runs the real gridded kernel on the presence constraints prepare_allocation_coefficients builds.

The tests check that each year starts from the latest earlier accepted map and locks the pixels that map's own cumulative_change_happened
marks, and that a rerun which recomputes a map writes its masks again from that same pass."""
import os

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_initialize_project, seals_main
import test_donor_restrictions as donor
from test_regional_demand_feasibility import ALL_LABELS, IDS, LABELS, NDV, build, write_raster

BASE_YEAR = 2017
SCENARIO = ('ssp2', 'rcp45', 'luh2-message', 'bau')
ZONE = '90_44'                       # the zone's column and row on the global 2-degree processing grid
TILE = 'lulc_esa_seals7_ssp2_rcp45_luh2-message_bau_{}.tif'
CHANGE = ('intermediate', 'coarse_change', 'coarse_simplified_ha_difference_from_previous_year') + SCENARIO

def top_cell_gain(hectares):
    """Coarse budgets in which only the top left cell changes: cropland gains from forest, which holds 12 pixels there."""
    budgets = {label: np.zeros((2, 2)) for label in LABELS}
    budgets['cropland'][0, 0], budgets['forest'][0, 0] = hectares, -hectares
    return budgets

def no_change():
    return {label: np.zeros((2, 2)) for label in LABELS}

def write_budgets(directory, year, previous_year, budgets):
    for label, array in budgets.items():
        name = '%s_%d_%d_ha_diff_%s_%s_%s_%s.tif' % ((label, year, previous_year) + SCENARIO)
        write_raster(os.path.join(directory, name), array.astype(np.float64), 1.0, -9999.0, gdal.GDT_Float64)

def change_dir(project_dir, year, regional):
    """Where the year's coarse budgets are read: convert_regional_change_to_coarse's output with regions, coarse_change without."""
    if regional:
        return os.path.join(os.path.dirname(project_dir), 'in', 'regional_change', *SCENARIO, str(year))
    return os.path.join(project_dir, *CHANGE, str(year))

def scenario_years(p):
    """Stand-in for the allocations iterator: one iteration per year of one scenario."""
    if p.run_this:
        years = p.years
        p.iterator_replacements = {
            'year': years, 'previous_year': [BASE_YEAR] + years[:-1],
            'projected_coarse_change_dir': [change_dir(p.project_dir, y, p.fixture_regional) for y in years],
            'cur_dir_parent_dir': [os.path.join(p.cur_dir, *SCENARIO, str(y)) for y in years]}
    return p

def run(root, budgets_by_year, rule=None, routed=False, strict=False, ha=None, lulc=None, layer=None, regions=None, whole_pixels=False):
    """Run the real tasks for every year in budgets_by_year, in order, reusing whatever an earlier run left in root.

    With rule None the run has no regions and allocates with the gridded kernel. With a from-to rule it allocates with allocation_method
    net_change under the regional chain of the standard tree: regional_demand_feasibility, adjacent_coarse_budgets when routed,
    allocation_zones with allocation, and regional_transitions, strict when asked."""
    years = sorted(budgets_by_year)
    regional = rule is not None
    paths = build(os.path.join(root, 'in'), {}, years=years, ha=ha, lulc=lulc)
    if regions is not None:
        write_raster(os.path.join(paths['regional_change_dir'], 'region_ids.tif'), np.asarray(regions, dtype=np.int32), 1.0, 0, gdal.GDT_Int32)
    lulc = hb.as_array(paths['lulc'])
    preference_path = os.path.join(root, 'in', 'preference.tif')
    write_raster(preference_path, donor.suitability(lulc), 0.25, -9999.0, gdal.GDT_Float64)
    df = pd.read_csv(paths['coefficients'])
    df.loc[df['spatial_regressor_name'] == 'suitability', 'data_location'] = preference_path
    if layer:
        name, array, coefficients = layer
        layer_path = os.path.join(root, 'in', name + '.tif')
        write_raster(layer_path, array.astype(np.float64), 0.25, -9999.0, gdal.GDT_Float64)
        df = pd.concat([df, pd.DataFrame([dict(spatial_regressor_name=name, data_location=layer_path, type='multiplicative', **coefficients)])])
    df.to_csv(paths['coefficients'], index=False)
    ha_coarse_path = os.path.join(root, 'in', 'ha_coarse.tif')
    write_raster(ha_coarse_path, np.full((2, 2), 16.0), 1.0, -9999.0, gdal.GDT_Float64)
    project_dir = os.path.join(root, 'project')
    previous = BASE_YEAR
    for year in years:
        write_budgets(change_dir(project_dir, year, regional), year, previous, budgets_by_year[year])
        previous = year

    p = hb.ProjectFlow(project_dir=project_dir)
    seals_initialize_project.set_advanced_options(p)
    p.output_writing_level = 1           # also writes change_happened and change_year
    p.gaussian_sigmas_to_test = []
    p.calibration_parameters_override_dict = {}
    p.key_base_year = BASE_YEAR
    p.base_years = [BASE_YEAR]
    p.years = years
    p.lulc_ndv = NDV
    p.lulc_simplified_paths = p.aoi_lulc_simplified_paths = {BASE_YEAR: paths['lulc']}
    p.base_year_lulc_path = paths['lulc']
    p.aoi_ha_per_cell_fine_path, p.aoi_ha_per_cell_coarse_path = paths['ha'], ha_coarse_path
    p.fine_processed_inputs_dir = paths['fine_processed_inputs_dir']
    p.calibration_parameters_source = paths['coefficients']
    p.changing_class_indices, p.changing_class_labels, p.all_class_labels = IDS, LABELS, ALL_LABELS
    p.all_class_indices = list(range(1, len(ALL_LABELS) + 1))
    p.lulc_src_label, p.lulc_simplification_label = 'esa', 'seals7'
    p.exogenous_label, p.climate_label, p.model_label, p.counterfactual_label = SCENARIO
    p.scenario_label = '_'.join(SCENARIO)
    p.aoi, p.bb = 'fixture', [0.0, 0.0, 2.0, 2.0]
    p.processing_resolution, p.coarse_resolution, p.fine_resolution = 2.0, 1.0, 0.25
    p.fixture_regional = regional
    iterator = p.add_iterator(scenario_years)
    if regional:
        demand_path = os.path.join(root, 'in', 'regional_demand.csv')
        pd.DataFrame({'region_id': [1, 2]}).to_csv(demand_path, index=False)
        p.regional_projections_input_path = demand_path      # an existing file, so allocation_zones reads regional_change_dir
        p.regional_change_dir = paths['regional_change_dir']
        p.allocation_method, p.net_change_from_to_rule = 'net_change', rule
        p.whole_pixel_rounding_experimental = whole_pixels
        p.regional_targets_must_be_met = strict
        check = p.add_iterator(seals_main.regional_demand_feasibility, parent=iterator, creates_dir=False, skip_existing=0)
        if routed:
            p.add_task(seals_main.adjacent_coarse_budgets, parent=check, skip_existing=0)
        zones = p.add_iterator(seals_main.allocation_zones, parent=check, skip_existing=0)
        p.add_task(seals_main.allocation, parent=zones, skip_existing=0)
        p.add_task(seals_main.regional_transitions, parent=check, skip_existing=0)
    else:
        p.regional_projections_input_path = ''      # coarse change read from intermediate/coarse_change, as a run without regions does
        zones = p.add_iterator(seals_main.allocation_zones, parent=iterator)
        p.add_task(seals_main.allocation, parent=zones)
    p.execute()
    return p

def tile_dir(root, year):
    return os.path.join(root, 'project', 'intermediate', 'scenario_years', *SCENARIO, str(year), 'allocation_zones', ZONE, 'allocation')

def read(root, year, name):
    path = os.path.join(tile_dir(root, year), name)
    return hb.as_array(path) if hb.path_exists(path) else None

def base(root):
    return hb.as_array(os.path.join(root, 'in', 'lulc_2017.tif'))

def test_a_year_without_change_writes_no_tile_and_the_next_year_keeps_the_earlier_lock(tmp_path):
    """2018 turns 4 forest pixels to cropland, 2019 changes nothing and is dropped, 2020 turns 4 more. 2020 must start from the 2018 map and
    lock the 2018 pixels, so its cumulative mask holds both years' changes and matches the map against the base."""
    root = str(tmp_path)
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)})
    assert read(root, 2019, TILE.format(2019)) is None
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    lock_2018, lock_2020 = read(root, 2018, 'cumulative_change_happened.tif'), read(root, 2020, 'cumulative_change_happened.tif')
    assert lock_2018.sum() == 4 and lock_2020.sum() == 8
    assert np.all(lock_2020[lock_2018 == 1] == 1)
    assert np.all(map_2020[lock_2018 == 1] == map_2018[lock_2018 == 1])        # locked pixels did not change again
    assert np.array_equal(lock_2020 == 1, map_2020 != base(root))
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)

def test_a_rerun_that_recomputes_a_map_writes_its_masks_again(tmp_path):
    """After a full run, 2020's map is removed and its demand doubled. The recomputed map, its change and its lock must come from one pass."""
    root = str(tmp_path)
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(2.0)})
    os.remove(os.path.join(tile_dir(root, 2020), TILE.format(2020)))
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)})
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    assert (map_2020 != map_2018).sum() == 4
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)
    assert np.array_equal(read(root, 2020, 'cumulative_change_happened.tif') == 1, map_2020 != base(root))
    assert np.array_equal(read(root, 2020, 'change_year.tif') == 2020, map_2020 != map_2018)

def test_a_rerun_of_an_early_year_never_starts_from_a_later_years_map(tmp_path):
    """2018 changes nothing, 2019 and 2020 change. Removing 2019's map and rerunning must start 2019 from the base map, not from 2020's
    map left by the first run."""
    root = str(tmp_path)
    budgets = {2018: no_change(), 2019: top_cell_gain(4.0), 2020: top_cell_gain(4.0)}
    run(root, budgets)
    os.remove(os.path.join(tile_dir(root, 2019), TILE.format(2019)))
    run(root, budgets)
    map_2019 = read(root, 2019, TILE.format(2019))
    assert (map_2019 != base(root)).sum() == 4
    assert np.array_equal(read(root, 2019, 'cumulative_change_happened.tif') == 1, map_2019 != base(root))

def test_a_map_without_its_lock_is_refused(tmp_path):
    """A later year cannot start from an earlier map whose lock is missing: the pixels that map changed would be free to change again."""
    root = str(tmp_path)
    budgets = {2018: top_cell_gain(4.0), 2019: top_cell_gain(4.0)}
    run(root, budgets)
    os.remove(os.path.join(tile_dir(root, 2018), 'cumulative_change_happened.tif'))
    os.remove(os.path.join(tile_dir(root, 2019), TILE.format(2019)))
    with pytest.raises(NameError, match='its lock, .*cumulative_change_happened.tif, is missing'):
        run(root, budgets)

# --- net_change under the regional chain --------------------------------------------------------------------------------------------------

RULES = ['proportional', 'proportional_repaired']

def year_dir(root, year):
    return os.path.join(root, 'project', 'intermediate', 'scenario_years', *SCENARIO, str(year))

def summary(root, year):
    path = os.path.join(year_dir(root, year), 'regional_transitions', 'regional_transitions_summary.csv')
    return pd.read_csv(path, encoding='utf-8-sig').set_index(['region_id', 'class_label'])

def raster_net_change(root, year, earlier_years, regions):
    """Net hectares per region and changing class read from the maps themselves: this year's tile against the latest earlier one, or the base."""
    ha = hb.as_array(os.path.join(root, 'in', 'ha_fine.tif'))
    start = base(root)
    for y in earlier_years:
        tile = read(root, y, TILE.format(y))
        start = tile if tile is not None else start
    after = read(root, year, TILE.format(year))
    after = start if after is None else after
    fine = np.repeat(np.repeat(np.asarray(regions), 4, axis=0), 4, axis=1)
    return {(r, label): float(ha[(fine == r) & (after == i)].sum() - ha[(fine == r) & (start == i)].sum())
            for r in np.unique(fine) for label, i in zip(LABELS, IDS)}

def assert_targets_met_on_the_maps(root, year, earlier_years, budgets, regions):
    """Each region and class, read from the maps, within the region's largest pixel of the GTAP target. No region offsets another."""
    ha = hb.as_array(os.path.join(root, 'in', 'ha_fine.tif'))
    fine = np.repeat(np.repeat(np.asarray(regions), 4, axis=0), 4, axis=1)
    realized = raster_net_change(root, year, earlier_years, regions)
    for (r, label), net in realized.items():
        target = float(budgets[label][np.asarray(regions) == r].sum())
        assert abs(net - target) <= ha[fine == r].max() + 1e-6, (year, r, label, net, target)
        assert summary(root, year).loc[(r, label), 'realized_net_ha'] == pytest.approx(net)

def gain(cell, hectares, to='cropland', source='forest'):
    budgets = no_change()
    budgets[to][cell], budgets[source][cell] = hectares, -hectares
    return budgets

REGIONS = [[1, 2], [1, 2]]

@pytest.mark.parametrize('rule', RULES)
def test_net_change_keeps_one_history_across_a_year_without_change(tmp_path, rule):
    """2018 turns 4 forest pixels to cropland, 2019 asks nothing, 2020 4 more. The real allocation_zones and allocation with net_change, routed
    budgets and the strict audit: 2020 starts from the 2018 map, keeps its lock, and every year meets its targets on the maps."""
    root = str(tmp_path)
    budgets = {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)}
    run(root, budgets, rule=rule, routed=True, strict=True)
    assert read(root, 2019, TILE.format(2019)) is None
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    lock_2018, lock_2020 = read(root, 2018, 'cumulative_change_happened.tif'), read(root, 2020, 'cumulative_change_happened.tif')
    assert lock_2018.sum() == 4 and lock_2020.sum() == 8
    assert np.all(map_2020[lock_2018 == 1] == map_2018[lock_2018 == 1])
    assert np.array_equal(lock_2020 == 1, map_2020 != base(root))
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)
    for year in (2018, 2019, 2020):
        assert_targets_met_on_the_maps(root, year, [y for y in budgets if y < year], budgets[year], REGIONS)

@pytest.mark.parametrize('rule', RULES)
def test_net_change_rerun_that_recomputes_a_map_writes_its_masks_again(tmp_path, rule):
    root = str(tmp_path)
    run(root, {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(2.0)}, rule=rule, routed=True, strict=True)
    os.remove(os.path.join(tile_dir(root, 2020), TILE.format(2020)))
    budgets = {2018: top_cell_gain(4.0), 2019: no_change(), 2020: top_cell_gain(4.0)}
    run(root, budgets, rule=rule, routed=True, strict=True)
    map_2018, map_2020 = read(root, 2018, TILE.format(2018)), read(root, 2020, TILE.format(2020))
    assert (map_2020 != map_2018).sum() == 4
    assert np.array_equal(read(root, 2020, 'change_happened.tif') == 1, map_2020 != map_2018)
    assert np.array_equal(read(root, 2020, 'cumulative_change_happened.tif') == 1, map_2020 != base(root))
    assert_targets_met_on_the_maps(root, 2020, [2018, 2019], budgets[2020], REGIONS)

def top_cell_without_othernat():
    """Region 1 asks cropland +4 and OtherNat -4 in its top cell, which holds forest and cropland but no OtherNat. Its bottom cell holds 8."""
    return gain((0, 0), 4.0, source='othernat')

@pytest.mark.parametrize('rule', RULES)
def test_the_real_allocation_reads_the_routed_budgets(tmp_path, rule):
    """Unrouted, the top cell cannot pay its OtherNat loss and the strict audit stops the run. Routed, the loss and the gain it pays move to the
    bottom cell, and the real allocation must allocate those routed budgets, not the coarse budgets allocation_zones finds for the scenario."""
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run(str(tmp_path / 'unrouted'), {2018: top_cell_without_othernat()}, rule=rule, strict=True)
    root = str(tmp_path / 'routed')
    run(root, {2018: top_cell_without_othernat()}, rule=rule, routed=True, strict=True)
    after = read(root, 2018, TILE.format(2018))
    assert (after[4:8, 0:4] != base(root)[4:8, 0:4]).sum() == 4 and (after[0:4] == base(root)[0:4]).all()
    assert_targets_met_on_the_maps(root, 2018, [], top_cell_without_othernat(), REGIONS)

def audit_path(root):
    return os.path.join(year_dir(root, 2018), 'regional_transitions', 'regional_transitions_summary.csv')

def test_a_strict_rerun_of_the_real_tasks_rejects_its_cached_failure_without_allocating_again(tmp_path):
    root = str(tmp_path)
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run(root, {2018: top_cell_without_othernat()}, rule='proportional', strict=True)
    stamps = [os.stat(path).st_mtime_ns for path in (audit_path(root), os.path.join(tile_dir(root, 2018), TILE.format(2018)))]
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run(root, {2018: top_cell_without_othernat()}, rule='proportional', strict=True)
    assert [os.stat(path).st_mtime_ns for path in (audit_path(root), os.path.join(tile_dir(root, 2018), TILE.format(2018)))] == stamps

def test_a_strict_run_of_the_real_tasks_rejects_what_a_permissive_run_cached(tmp_path):
    root = str(tmp_path)
    run(root, {2018: top_cell_without_othernat()}, rule='proportional', strict=False)
    assert not summary(root, 2018).loc[(1, 'cropland'), 'target_met']
    stamp = os.stat(audit_path(root)).st_mtime_ns
    with pytest.raises(NameError, match='region 1 cropland -4.000 ha'):
        run(root, {2018: top_cell_without_othernat()}, rule='proportional', strict=True)
    assert os.stat(audit_path(root)).st_mtime_ns == stamp

# One region of four coarse cells, each a row of forest over OtherNat. Pixels differ in area within each cell (by row) and between the
# left and right cells, as on a latitude grid with a coarser second factor.
SHARED_LULC = np.full((8, 8), 5, np.int32)
SHARED_LULC[[0, 4], :] = 4
SHARED_HA = (1.0 + 0.1 * (np.arange(8) % 4))[:, None] * np.where(np.arange(8) < 4, 1.0, 1.5)[None, :]
ONE_REGION = [[1, 1], [1, 1]]

def fractional_shared():
    """Every cell asks cropland +0.6 ha and grassland +0.6 ha from OtherNat -1.2 ha: less than one pixel per class in any cell."""
    budgets = no_change()
    budgets['cropland'], budgets['grassland'], budgets['othernat'] = np.full((2, 2), 0.6), np.full((2, 2), 0.6), np.full((2, 2), -1.2)
    return budgets

@pytest.mark.parametrize('rule', RULES)
def test_fractional_demand_shared_by_two_classes_on_unequal_pixels_is_kept_for_the_region(tmp_path, rule):
    """Unrounded, each cell is within a pixel of its sub-pixel request while the region misses: cropland takes every cell's single pixel and
    grassland none. Rounded to whole pixels per region in adjacent_coarse_budgets, the region keeps each class's total to within a pixel on
    the maps, each cell pays its gains with its own losses, and no cell moves more than one pixel per class from its routed budget."""
    unrounded = str(tmp_path / 'unrouted')
    with pytest.raises(NameError, match='region 1 cropland \\+3.100 ha.*region 1 grassland -2.400 ha'):
        run(unrounded, {2018: fractional_shared()}, rule=rule, strict=True, ha=SHARED_HA, lulc=SHARED_LULC, regions=ONE_REGION)
    root = str(tmp_path / 'rounded')
    run(root, {2018: fractional_shared()}, rule=rule, routed=True, strict=True, ha=SHARED_HA, lulc=SHARED_LULC, regions=ONE_REGION,
        whole_pixels=True)
    assert_targets_met_on_the_maps(root, 2018, [], fractional_shared(), ONE_REGION)
    table = pd.read_csv(os.path.join(year_dir(root, 2018), 'adjacent_coarse_budgets', 'adjacent_coarse_budgets.csv'),
                        encoding='utf-8-sig').set_index(['region_id', 'class_label'])
    assert table.loc[(1, 'cropland'), 'budget_ha'] == pytest.approx(2.4) and table.loc[(1, 'cropland'), 'whole_pixel_budget_ha'] == pytest.approx(2.3)
    after = read(root, 2018, TILE.format(2018))
    changed = (after != base(root)).reshape(2, 4, 2, 4).sum(axis=(1, 3))
    assert changed.sum() == 4 and ((after == 2).sum(), (after == 3).sum()) == (2, 2)

@pytest.mark.parametrize('rule', RULES)
def test_routed_fractional_demand_without_the_experimental_rounding_is_refused(tmp_path, rule):
    """Rounding is opt-in. Routed but not rounded, the sub-pixel requests are lost cell by cell and the strict audit refuses the region."""
    with pytest.raises(NameError, match='region 1 cropland \\+3.100 ha.*region 1 grassland -2.400 ha'):
        run(str(tmp_path), {2018: fractional_shared()}, rule=rule, routed=True, strict=True, ha=SHARED_HA, lulc=SHARED_LULC, regions=ONE_REGION)

# Within each cell the losing class sits on smaller pixels than the cell's mean: rows of forest on 1.3 ha pixels over rows of OtherNat on 0.7 ha.
AREA_LULC = np.tile(np.repeat([4, 5], 2), 2)[:, None].repeat(8, axis=1).astype(np.int32)
AREA_HA = np.where(AREA_LULC == 4, 1.3, 0.7)

def two_pixels_per_cell():
    budgets = no_change()
    budgets['cropland'], budgets['othernat'] = np.full((2, 2), 2.0), np.full((2, 2), -2.0)
    return budgets

@pytest.mark.parametrize('whole_pixels', [False, True])
@pytest.mark.parametrize('rule', RULES)
def test_mean_area_pixels_do_not_conserve_hectares_where_the_donor_is_smaller_and_the_audit_refuses(tmp_path, rule, whole_pixels):
    """Each cell asks cropland +2 ha from OtherNat. Its mean pixel is 1 ha, so 2 ha is 2 pixels whether or not it is rounded, and every cell
    is met within its 1.3 ha pixel taking 2 OtherNat pixels of 0.7 ha. The region gets 5.6 of 8 ha. Read from the map, that is more than a
    pixel short, and the strict audit refuses it: rounding to the mean pixel does not conserve realized hectares."""
    root = str(tmp_path)
    with pytest.raises(NameError, match='region 1 cropland -2.400 ha'):
        run(root, {2018: two_pixels_per_cell()}, rule=rule, routed=True, strict=True, ha=AREA_HA, lulc=AREA_LULC, regions=ONE_REGION,
            whole_pixels=whole_pixels)
    realized = raster_net_change(root, 2018, [], ONE_REGION)
    assert realized[(1, 'cropland')] == pytest.approx(5.6) and realized[(1, 'othernat')] == pytest.approx(-5.6)
    assert realized[(1, 'forest')] == 0.0

# --- which allocator runs -------------------------------------------------------------------------------------------------------------------

def spy(monkeypatch, module, name, calls):
    real = getattr(module, name)
    def wrapped(*args, **kwargs):
        calls.append(name)
        return real(*args, **kwargs)
    monkeypatch.setattr(module, name, wrapped)

@pytest.mark.parametrize('rule', [None, 'proportional'])
def test_the_selected_allocator_is_the_one_the_real_task_calls(tmp_path, monkeypatch, rule):
    """With the default options the real allocation task calls the gridded kernel and never the net-change allocator, and with
    allocation_method net_change it calls the net-change allocator and never the gridded kernel."""
    calls = []
    spy(monkeypatch, seals_main, 'calibrate', calls)
    spy(monkeypatch, seals_main.seals_utils, 'allocate_net_change_for_tile', calls)
    run(str(tmp_path), {2018: top_cell_gain(4.0)}, rule=rule)
    expected = 'allocate_net_change_for_tile' if rule else 'calibrate'
    assert calls and set(calls) == {expected}
