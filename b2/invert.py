import argparse
from pathlib import Path

import numpy as np
import torch

from .generator import Generator
from .selection import material, select_guided


def condition_at(path, index):
    with np.load(path, allow_pickle=False) as src:
        rows = np.asarray(src["condition"])
    if rows.ndim == 1:
        rows = rows[None]
    if rows.ndim != 2 or rows.shape[1] != 50 or not 0 <= index < len(rows):
        raise ValueError("Expected condition[N,50] and a valid target index")
    c = rows[index].astype(np.float32)
    if not np.isfinite(c).all() or c.min()<0 or c[:-1].sum()<=0:
        raise ValueError("Invalid B2 target power")
    if not np.isclose(c[-1], [.8,.85,.9,.95,1.], rtol=0, atol=1.e-7).any():
        raise ValueError("Use one of the five calibrated wavelengths, in micrometres")
    return c


@torch.no_grad()
def invert(weights, bank, targets, index, seed, output, source="both"):
    if output.exists():
        raise FileExistsError(output)
    c = condition_at(targets,index)
    if source == "anchor":
        if weights is not None or bank is not None:
            raise ValueError("Omit --weights and --bank for the archived anchor control")
        path = Path(__file__).resolve().parents[1]/"results"/"guard"/"anchors.npz"
        with np.load(path,allow_pickle=False) as ref:
            wave, = np.flatnonzero(np.isclose(ref["wave"],c[-1],atol=1.e-7,rtol=0))
            centers = np.unpackbits(ref["bits"][wave],axis=1).reshape(64,64,64)
    else:
        if weights is None or bank is None:
            raise ValueError("The generator requires both --weights and --bank")
        with np.load(bank,allow_pickle=False) as archive:
            centers = archive["centers"]
    if centers.shape!=(64,64,64) or not np.isfinite(centers).all() or np.any((centers<0)|(centers>1)):
        raise ValueError("Expected 64 continuous B2 centres in [0,1]")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    if source != "anchor":
        model = Generator().to("cuda",memory_format=torch.channels_last).eval()
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    x = torch.as_tensor(centers,device="cuda",dtype=torch.float32)
    start = torch.stack((x,torch.full_like(x,.8)),dim=1)
    table = Path(material.PROJECT_DIR)/"data"/"materials"/"SiO2.txt"
    result = select_guided(model,start,torch.as_tensor(c,device="cuda"),seed,table,source=source)
    best = result["winner"]
    height = result["height"].cpu().numpy()
    images = result["image"].byte().cpu().numpy()
    error = result["errors"].cpu().numpy()
    if error.shape!=(13,) or best!=int(error.argmin()):
        raise ValueError("Invalid trace or winner")
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.open("xb") as f:
        np.savez_compressed(f,condition=c,seed=seed,target_index=index,pattern=images[best],
                            network_steps={"anchor":0,"first":1,"both":2}[source],
                            height_um=height[best],winner=best,images=images,heights_um=height,
                            errors=error,power=result["power"].cpu().numpy(),
                            starts=result["starts"],moves=result["moves"],
                            proxy_scores=result["proxy_scores"].cpu().numpy())
    print("RCWA calls",len(error),"winner",best,"height",round(float(height[best]),6),
          "um, relative L1",f"{error[best]:.5%}")


if __name__=="__main__":
    p = argparse.ArgumentParser(description="B2 inverse design with 13 strict solves")
    p.add_argument("--source",choices=("both","first","anchor"),default="both")
    p.add_argument("--weights",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--targets",type=Path,required=True)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--seed",type=int,default=712000)
    p.add_argument("--output",type=Path,required=True)
    invert(**vars(p.parse_args()))
