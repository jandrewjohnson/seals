"""Each scenario's allocation and regional audit use that scenario's own year list, whatever row the scenarios CSV ends on.

The real chain runs from a scenarios CSV: hb.initialize_scenarios, seals_initialize_project.initialize_project, the real seals_main.allocations
iterator, regional_demand_feasibility, allocation_zones with allocation, and regional_transitions. Two scenarios with different years and
different allocator options are followed by a baseline row whose only year is the base year. The audit finds the maps of earlier years
through the scenario's year list, so a list left over from another row hides this year's map from it. Only set_derived_attributes is
replaced, because it needs correspondence files and sets nothing used here. All data are tiny synthetic rasters under tmp_path.
"""
import os

import numpy as np
import pandas as pd
import pytest
import hazelbean as hb
from osgeo import gdal

from seals import seals_initialize_project, seals_main, seals_utils
import test_donor_restrictions as donor
from test_allocation_task import gain, no_change, top_cell_gain, BASE_YEAR, ZONE
from test_regional_demand_feasibility import ALL_LABELS, IDS, LABELS, NDV, build, write_raster

LABELS_4 = ('ssp2', 'rcp45', 'luh2-message')
REGIONS = np.array([[1, 2], [1, 2]])
# bau: net_change, strict audit, two years. policy: gridded, permissive, one year between them. The baseline row ends the CSV.
BUDGETS = {'bau': {2018: top_cell_gain(4.0), 2020: top_cell_gain(4.0)},
           'policy': {2019: gain((1, 1), 4.0, source='othernat')}}
OPTIONS = {'bau': dict(allocation_method='net_change', net_change_from_to_rule='proportional', regional_targets_must_be_met=True),
           'policy': dict(allocation_method='gridded', net_change_from_to_rule='', regional_targets_must_be_met=False)}

def year_list(years):
    return ' '.join(str(y) for y in years)

def scenario_row(counterfactual, years, demand_path, coefficients_path, lulc_path, use_seals_years):
    row = {'scenario_label': '_'.join(LABELS_4 + (counterfactual,)), 'scenario_type': 'baseline' if counterfactual == 'baseline' else 'bau',
           'exogenous_label': 'ssp2', 'climate_label': 'rcp45', 'model_label': 'luh2-message', 'counterfactual_label': counterfactual,
           'base_years': str(BASE_YEAR), 'key_base_year': BASE_YEAR, 'calibration_parameters_source': coefficients_path,
           'base_year_lulc_path': lulc_path, 'regional_projections_input_path': demand_path if counterfactual != 'baseline' else ''}
    if use_seals_years:
        # seals_years carries the allocation years. years is a different, coarser list, as in a run whose economic years differ.
        row['seals_years'], row['years'] = year_list(years), '2050'
    else:
        row['years'] = year_list(years)
    row.update(OPTIONS.get(counterfactual, dict(allocation_method='', net_change_from_to_rule='', regional_targets_must_be_met='')))
    return row

def run(root, order, use_seals_years, monkeypatch):
    years = sorted({y for budgets in BUDGETS.values() for y in budgets})
    paths = build(os.path.join(root, 'in'), {}, years=years)
    lulc = hb.as_array(paths['lulc'])
    preference_path = os.path.join(root, 'in', 'preference.tif')
    write_raster(preference_path, donor.suitability(lulc), 0.25, -9999.0, gdal.GDT_Float64)
    df = pd.read_csv(paths['coefficients'])
    df.loc[df['spatial_regressor_name'] == 'suitability', 'data_location'] = preference_path
    df.to_csv(paths['coefficients'], index=False)
    ha_coarse_path = os.path.join(root, 'in', 'ha_coarse.tif')
    write_raster(ha_coarse_path, np.full((2, 2), 16.0), 1.0, -9999.0, gdal.GDT_Float64)
    for counterfactual, budgets_by_year in BUDGETS.items():
        previous = BASE_YEAR
        for year in sorted(budgets_by_year):
            directory = os.path.join(paths['regional_change_dir'], *LABELS_4, counterfactual, str(year))
            for label, array in budgets_by_year[year].items():
                name = '%s_%d_%d_ha_diff_%s_%s_%s_%s.tif' % ((label, year, previous) + LABELS_4 + (counterfactual,))
                write_raster(os.path.join(directory, name), array.astype(np.float64), 1.0, -9999.0, gdal.GDT_Float64)
            previous = year
    demand_path = os.path.join(root, 'in', 'regional_demand.csv')
    pd.DataFrame({'region_id': [1, 2]}).to_csv(demand_path, index=False)

    scenarios = ['bau', 'policy'] if order == 'as_written' else ['policy', 'bau']
    rows = [scenario_row(c, sorted(BUDGETS[c]), demand_path, paths['coefficients'], paths['lulc'], use_seals_years) for c in scenarios]
    rows.append(scenario_row('baseline', [BASE_YEAR], demand_path, paths['coefficients'], paths['lulc'], use_seals_years))
    csv_path = os.path.join(root, 'in', 'scenarios.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    monkeypatch.setattr(seals_utils, 'set_derived_attributes', lambda p: None)
    p = hb.ProjectFlow(project_dir=os.path.join(root, 'project'))
    hb.initialize_scenarios(p, csv_path)
    seals_initialize_project.initialize_project(p)
    p.gaussian_sigmas_to_test = []
    p.output_writing_level = 1
    p.lulc_ndv = NDV
    p.lulc_simplified_paths = p.aoi_lulc_simplified_paths = {BASE_YEAR: paths['lulc']}
    p.aoi_ha_per_cell_fine_path, p.aoi_ha_per_cell_coarse_path = paths['ha'], ha_coarse_path
    p.ha_per_cell_coarse_path = ha_coarse_path
    p.fine_processed_inputs_dir = paths['fine_processed_inputs_dir']
    p.regional_change_dir = paths['regional_change_dir']
    p.changing_class_indices, p.changing_class_labels, p.all_class_labels = IDS, LABELS, ALL_LABELS
    p.all_class_indices = list(range(1, len(ALL_LABELS) + 1))
    p.lulc_src_label, p.lulc_simplification_label = 'esa', 'seals7'
    p.aoi, p.bb = 'fixture', [0.0, 0.0, 2.0, 2.0]
    p.processing_resolution, p.coarse_resolution, p.fine_resolution = 2.0, 1.0, 0.25
    allocations = p.add_iterator(seals_main.allocations, skip_existing=0)
    check = p.add_iterator(seals_main.regional_demand_feasibility, parent=allocations, creates_dir=False, skip_existing=0)
    zones = p.add_iterator(seals_main.allocation_zones, parent=check, skip_existing=0)
    p.add_task(seals_main.allocation, parent=zones, skip_existing=0)
    p.add_task(seals_main.regional_transitions, parent=check, skip_existing=0)
    p.execute()
    return p

def year_dir(root, counterfactual, year):
    return os.path.join(root, 'project', 'intermediate', 'allocations', *LABELS_4, counterfactual, str(year))

def tile(root, counterfactual, year, name=None):
    name = name or 'lulc_esa_seals7_%s_%s_%s_%s_%d.tif' % (LABELS_4 + (counterfactual, year))
    path = os.path.join(year_dir(root, counterfactual, year), 'allocation_zones', ZONE, 'allocation', name)
    return path if hb.path_exists(path) else None

def realized_on_maps(root, counterfactual, year):
    """Net hectares per region and changing class between this year's map and the scenario's latest earlier map (or the base map)."""
    ha = hb.as_array(os.path.join(root, 'in', 'ha_fine.tif'))
    start = hb.as_array(os.path.join(root, 'in', 'lulc_2017.tif'))
    for earlier in sorted(y for y in BUDGETS[counterfactual] if y < year):
        path = tile(root, counterfactual, earlier)
        start = hb.as_array(path) if path else start
    after = hb.as_array(tile(root, counterfactual, year))
    fine = np.repeat(np.repeat(REGIONS, 4, axis=0), 4, axis=1)
    return {(r, label): float(ha[(fine == r) & (after == i)].sum() - ha[(fine == r) & (start == i)].sum()) for r in (1, 2)
            for label, i in zip(LABELS, IDS)}

@pytest.mark.parametrize('use_seals_years', [False, True])
@pytest.mark.parametrize('order', ['as_written', 'reversed'])
def test_each_scenario_audits_its_own_years_with_a_baseline_row_last(tmp_path, monkeypatch, order, use_seals_years):
    """bau (net_change, strict) allocates 2018 and 2020, policy (gridded) 2019, and the CSV ends with a baseline row of 2017. Every
    scenario year writes its map, and the audit reads that map: realized change equals the map difference and meets bau's hectare
    requests, so bau's strict audit passes. The audit of a year never sees another scenario's years."""
    root = str(tmp_path)
    run(root, order, use_seals_years, monkeypatch)
    for counterfactual, budgets_by_year in BUDGETS.items():
        for year, budgets in budgets_by_year.items():
            assert tile(root, counterfactual, year), (counterfactual, year)
            summary = pd.read_csv(os.path.join(year_dir(root, counterfactual, year), 'regional_transitions', 'regional_transitions_summary.csv'),
                                  encoding='utf-8-sig').set_index(['region_id', 'class_label'])
            for (r, label), net in realized_on_maps(root, counterfactual, year).items():
                assert summary.loc[(r, label), 'realized_net_ha'] == pytest.approx(net), (counterfactual, year, r, label)
                assert summary.loc[(r, label), 'intended_net_ha'] == pytest.approx(float(budgets[label][REGIONS == r].sum()))
            if counterfactual == 'bau':      # net_change meets each region's request to the hectare on these equal pixels
                assert summary.loc[(1, 'cropland'), 'realized_net_ha'] == pytest.approx(4.0)
                assert bool(summary['target_met'].dropna().all())
    # Each scenario ran its own allocator: only bau's tiles carry the net-change report.
    for year in BUDGETS['bau']:
        assert tile(root, 'bau', year, 'net_change_allocation_report.csv')
    assert tile(root, 'policy', 2019, 'net_change_allocation_report.csv') is None
    assert realized_on_maps(root, 'policy', 2019)[(2, 'cropland')] == pytest.approx(4.0)
