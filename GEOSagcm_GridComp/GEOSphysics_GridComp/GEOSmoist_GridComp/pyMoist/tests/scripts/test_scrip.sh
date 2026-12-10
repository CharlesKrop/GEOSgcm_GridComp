!/bin/bash
clear
clear
cd /home/tobias/work/geos/src/Components/@GEOSgcm_GridComp/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/tests/scripts
# rm -rf ./.gt_cache_*
# rm -rf ./.translate-*
export NDSL_LITERAL_PRECISION=32
export NDSL_TEST_N_THRESHOLD_SAMPLES=0
export GT4PY_COMPILE_OPT_LEVEL=0
export FV3_DACEMODE=Python
export NDSL_DEBUG_CONFIG="/home/tobias/work/geos/src/Components/@GEOSgcm_GridComp/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/test_data/debugger.yaml"
# UW specific
export GT4PY_EXTRA_COMPILE_OPT_FLAGS='-fconstexpr-ops-limit=1000000000'
export TEST_BACKEND="debug"

# for debugging only
export OMP_NUM_THREADS=1
python -m pytest -s \
    --data_path=/home/tobias/work/geos/src/Components/@GEOSgcm_GridComp/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/test_data/11.5.2/x86_GNU/Moist/TBC_C24_L72_Debug/ \
    --backend=$TEST_BACKEND \
     --which_modules=$1 \
    --grid=default \
    --which_rank=0 \
    --no_report \
    --threshold_overrides_file=./overrides.yml \
    ..
