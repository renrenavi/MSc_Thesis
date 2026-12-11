"""Sensitivity run: the final pipeline with the 40th-percentile suitability floor removed.

Usage: python scripts/run_without_suitability_floor.py --data real --final --cell-size 100 \
    --weights data/compiled/expert_ahp_aggregate.json --out-dir outputs/final_100m_nofloor
"""
import sys, runpy
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
import siting_problem
siting_problem.SUITABILITY_PERCENTILE_FLOOR = 0
sys.argv = ['run_pipeline.py'] + sys.argv[1:]
runpy.run_path('run_pipeline.py', run_name='__main__')
