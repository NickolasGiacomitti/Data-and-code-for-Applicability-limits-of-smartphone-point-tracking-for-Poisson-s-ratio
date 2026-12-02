"""
analysis_0: recomputes the mean estimate of each of the 22 tests with the fixed window rule and compares it with Table A.1 of the paper.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, poisson_core as c
tabA1 = {  # test -> Mean nu column of Table A.1 in the paper
 'PDMS_T3_1':0.459,'PDMS_T3_2':0.463,'PDMS_T3_3':0.441,'PDMS_T5_1':0.451,'PDMS_T5_2':0.444,'PDMS_T5_3':0.442,'PDMS_T9_1':0.460,'PDMS_T9_2':0.491,
 'PVT1':0.310,'PVT2_1':0.506,'PVT2_2':0.442,'PVT2_3':0.259,'PVT2_4':0.462,
 'PLT1_1':0.373,'PLT1_2':0.277,'PLT1_3':0.237,'PLT2_1':0.381,'PLT2_2':0.353,'PLT2_3':0.426,
 'PAT1_1':-0.396,'PAT1_2':-0.020,'PAT1_3':-0.236}
bad = 0
for t, v in tabA1.items():
    mine = np.mean([r['fixed']['nu'] for r in c.R if r['test'] == t])
    flag = '' if abs(mine - v) < 0.0015 else '  <-- DIFF'
    if flag: bad += 1
    print(f'{t:10s} table {v:+.3f}  recomputed {mine:+.3f}{flag}')
print('tests compared:', len(tabA1), ' mismatches:', bad)
# stationary drift: base independence. arms of the static sessions and slopes
for s, d in c.static.items():
    print(s, 'arms (mm) La0 %.2f' % d['La0_mm'], 'Lt drift %+.3f um/s' % d['Lt']['slope'], 'La drift %+.3f um/s' % d['La']['slope'])
