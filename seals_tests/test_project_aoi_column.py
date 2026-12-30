"""project_aoi selects AOI geometry by an explicit column, separately from regional matching.

The NGFS PNAS small run failed with aoi 'zaf' because the regions vector is keyed by AEZ zone id
(ee_r50_aez18_id) and project_aoi filtered the AOI on that same column. p.aoi_column_label names the
column that holds AOI labels. Unset, the old routes (global, vector path, regional id) are unchanged.
"""

import os
import types

import geopandas as gpd
import pytest
from shapely.geometry import box

import hazelbean as hb
from seals import seals_tasks

@pytest.fixture
def regions_vector_path(tmp_path):
    gdf = gpd.GeoDataFrame(
        {
            'ee_r50_aez18_id': ['5001', '5002', '5012', '4901'],
            'gtapv7_r50_label': ['zaf', 'zaf', 'zaf', 'zwe'],
        },
        geometry=[box(16, -35, 20, -30), box(20, -35, 25, -30), box(25, -30, 32, -22), box(25, -22, 33, -15)],
        crs='EPSG:4326',
    )
    path = tmp_path / 'regions.gpkg'
    gdf.to_file(path)
    return str(path)


@pytest.fixture(autouse=True)
def light_rasters(monkeypatch, tmp_path):
    """Stub the raster clipping and pyramid snapping so only the AOI selection is exercised."""
    def clip(src, bb, dst, *args, **kwargs):
        hb.create_directories(dst)
        open(dst, 'w').close()
    monkeypatch.setattr(hb, 'clip_raster_by_bb', clip)
    monkeypatch.setattr(seals_tasks.pyramids, 'get_pyramid_compatible_bb_from_vector_and_resolution', lambda path, res: [0, 0, 1, 1])


def make_p(tmp_path, regions_vector_path, aoi, **extra):
    fine = list(hb.ha_per_cell_ref_paths)[0]
    p = types.SimpleNamespace(
        aoi=aoi, regions_vector_path=regions_vector_path, regions_column_label='ee_r50_aez18_id',
        cur_dir=str(tmp_path / 'project_aoi'), coarse_resolution_arcseconds=fine, fine_resolution_arcseconds=fine,
        processing_resolution_arcseconds=fine,
    )
    os.makedirs(p.cur_dir, exist_ok=True)
    p.get_path = lambda path, **kwargs: path if os.path.exists(str(path)) else str(tmp_path / 'ha_per_cell.tif')
    for key, value in extra.items():
        setattr(p, key, value)
    return p


def test_the_demonstrated_mismatch_still_fails_without_an_aoi_column(tmp_path, regions_vector_path):
    p = make_p(tmp_path, regions_vector_path, 'zaf')
    with pytest.raises(NameError, match='zaf'):
        seals_tasks.project_aoi(p)


def test_an_aoi_column_selects_every_zone_of_the_country(tmp_path, regions_vector_path):
    p = make_p(tmp_path, regions_vector_path, 'zaf', aoi_column_label='gtapv7_r50_label')
    seals_tasks.project_aoi(p)
    selected = gpd.read_file(p.aoi_path)
    assert sorted(selected['ee_r50_aez18_id']) == ['5001', '5002', '5012']
    assert p.aoi_label == 'zaf'
    # Regional matching keeps its own column.
    assert p.regions_column_label == 'ee_r50_aez18_id'


def test_a_blank_aoi_column_keeps_the_regional_id_route(tmp_path, regions_vector_path):
    p = make_p(tmp_path, regions_vector_path, '5002', aoi_column_label='')
    seals_tasks.project_aoi(p)
    assert list(gpd.read_file(p.aoi_path)['ee_r50_aez18_id']) == ['5002']


def test_an_unknown_aoi_column_is_refused_by_name(tmp_path, regions_vector_path):
    p = make_p(tmp_path, regions_vector_path, 'zaf', aoi_column_label='iso3_label')
    with pytest.raises(ValueError, match='iso3_label'):
        seals_tasks.project_aoi(p)


def test_global_ignores_the_aoi_column(tmp_path, regions_vector_path, monkeypatch):
    monkeypatch.setattr(seals_tasks.pyramids, 'pyramid_ha_per_cell_ref_paths', hb.ha_per_cell_ref_paths, raising=False)
    p = make_p(tmp_path, regions_vector_path, 'global', aoi_column_label='gtapv7_r50_label')
    seals_tasks.project_aoi(p)
    assert p.aoi_path == regions_vector_path
    assert p.aoi_label == 'global'


def test_a_vector_path_aoi_is_used_as_given(tmp_path, regions_vector_path):
    p = make_p(tmp_path, regions_vector_path, regions_vector_path, regions_column_label=None)
    seals_tasks.project_aoi(p)
    assert p.aoi_path == regions_vector_path
    assert p.aoi_label == 'regions'


def test_projections_driven_aoi_keeps_the_regional_column(tmp_path, regions_vector_path, monkeypatch):
    # Only the column handed to the extractor is checked. The pinned hazelbean 255ec64b extractor
    # turns a list filter into one string (str(list)), so this route cannot select features at
    # the pin. That defect predates this patch and is outside the NGFS run ('global' and 'zaf').
    projections = tmp_path / 'projections.csv'
    projections.write_text('ee_r50_aez18_id,year,cropland\n5001,2030,1.0\n5012,2030,2.0\n', encoding='utf-8')
    seen = {}
    def spy(src, dst, column, values, *args, **kwargs):
        seen['column'] = column
        seen['values'] = sorted(int(v) for v in values)
        gpd.read_file(src).iloc[:1].to_file(dst)
    monkeypatch.setattr(hb, 'extract_features_in_shapefile_by_attribute', spy)
    p = make_p(tmp_path, regions_vector_path, 'from_regional_projections_input_path',
               aoi_column_label='gtapv7_r50_label', regional_projections_input_path=str(projections))
    seals_tasks.project_aoi(p)
    assert seen == {'column': 'ee_r50_aez18_id', 'values': [5001, 5012]}
