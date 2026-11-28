from __future__ import annotations
import argparse
import torch
from ohr.model import OHRSmall
from ohr.runtime import environment,select_device,select_amp,autocast,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/environment.json')
    p.add_argument('--device',default='auto');a=p.parse_args()
    device=select_device(a.device);amp=select_amp('auto',device);torch.set_num_threads(2)
    report=environment();m=OHRSmall().to(device);m.set_reliability_strength(1.)
    x=torch.rand(1,3,64,64,device=device)
    with autocast(device,amp):y=m(x)
    loss=(y-x).square().mean();loss.backward()
    if device.type=='cuda':torch.cuda.synchronize()
    report.update(actual_device=str(device),amp_tested=amp,forward_backward_finite=bool(torch.isfinite(y).all()),
                  parameters=sum(p.numel() for p in m.parameters()))
    write_json(a.output,report);print(report)


if __name__=='__main__':main()

