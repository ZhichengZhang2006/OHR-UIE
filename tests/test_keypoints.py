import numpy as np
import pytest
cv2=pytest.importorskip('cv2')
from tools.keypoints import feature_metrics

@pytest.mark.parametrize('detector',['orb','sift'])
def test_identical_views(detector):
    x=np.random.default_rng(23).integers(0,256,(256,256,3),dtype=np.uint8)
    valid=np.ones((256,256),np.uint8)*255
    result=feature_metrics(x,x,np.eye(3),valid,detector,nfeatures=600)
    assert result['correct_matches']>30
    assert result['match_precision']==1.
    assert result['repeatability']>.99
    assert result['homography_corner_error_px']<1e-3

