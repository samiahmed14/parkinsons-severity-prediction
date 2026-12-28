import unittest
import numpy as np
from src.data import load_data,patient_split,GROUP,FEATURES,SUBSETS
from src.evaluate import metrics,cluster_bootstrap_rmse
from sklearn.model_selection import GroupKFold
class Tests(unittest.TestCase):
    def test_data_and_split(self):
        d=load_data();self.assertEqual(d.shape,(5875,22))
        a,b=patient_split(d);self.assertEqual((len(a),len(b)),(4610,1265))
        self.assertFalse(set(a[GROUP])&set(b[GROUP]))
        for i,j in GroupKFold(5).split(a,groups=a[GROUP]):
            self.assertFalse(set(a.iloc[i][GROUP])&set(a.iloc[j][GROUP]))
    def test_no_target_leakage(self):
        for cols in SUBSETS.values():
            self.assertLessEqual(set(cols),set(FEATURES))
            self.assertFalse({"subject#","motor_UPDRS","total_UPDRS"}&set(cols))
    def test_metrics(self):
        self.assertEqual(metrics([1,2,3],[1,2,3])["rmse"],0)
        self.assertEqual(cluster_bootstrap_rmse([1,3],[1,3],[1,2],n=20),[0,0])
if __name__=="__main__":unittest.main()
