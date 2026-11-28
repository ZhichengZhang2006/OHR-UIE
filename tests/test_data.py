import csv
import numpy as np
import pytest
from PIL import Image
from ohr.data import PairedDataset,read_manifest


def make_pair(tmp_path):
    a=(np.random.default_rng(3).random((40,48,3))*255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path/'a.png');Image.fromarray(a).save(tmp_path/'b.png')
    path=tmp_path/'pairs.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','input','target','group']);w.writerow(['a','a.png','b.png','scene1'])
    return path


@pytest.mark.parametrize('geometry',['resize','crop','native'])
def test_paired_alignment(tmp_path,geometry):
    path=make_pair(tmp_path);dataset=PairedDataset(str(path),32,geometry,geometry!='native')
    result=dataset[0]
    assert (result['input']==result['target']).all()


def test_duplicate_id(tmp_path):
    path=make_pair(tmp_path)
    with path.open('a') as f:f.write('a,a.png,b.png,scene1\n')
    with pytest.raises(ValueError):read_manifest(path)


def test_deterministic_augmentation(tmp_path):
    path=make_pair(tmp_path);d=PairedDataset(str(path),32,'crop',True,seed=9);d.epoch=12
    assert (d[0]['input']==d[0]['input']).all()

