"""Method v2's fitted constants (the race's gains), written here so the method digest covers them.

From the adam-mode dev fit: method_v2/devfit_v2.py --mode adam on v2dev/dev_targets.csv and v2dev/step0_classes.csv
(the four 10-29 bridges), written to method_v2/params_dev_adam.json (sha256 bf34a375ee44f78ae25af75672bbb991aaa49de975a0e3f78ecd0653fa6d5986) and reported in
v2dev/DEVFIT_V2_ADAM.md. sigma_u sits at its 0.5 floor (two identified learner-or-not cells).
"""
SOURCE = "params_dev_adam.json sha256 bf34a375ee44f78ae25af75672bbb991aaa49de975a0e3f78ecd0653fa6d5986"
PARAMS = {"eta_u": 0.05703167613608042,
          "eta_h": 0.02815767581609832,
          "eta_v": 0.012713931672386195,
          "kappa_neg": 0.8185184459407877,
          "sigma_u": 0.5,
          "sigma_h": 1.0145569407561588,
          "sigma_v": 1.3135080396694947,
          "mode": 'adam',
          "init": 'mean'}
