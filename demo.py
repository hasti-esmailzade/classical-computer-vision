"""Reproducible synthetic document demo; no third-party photographs."""
import argparse,json,itertools,base64,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from document_scanner import cap_run_full,cap_run_baseline,cap_validate_document_result

def synthetic_document():
    img=Image.new("RGB",(640,480),(30,39,47));d=ImageDraw.Draw(img)
    corners=np.array([[125,65],[515,90],[550,420],[94,390]],dtype=float)
    d.polygon([tuple(x) for x in corners],fill=(232,232,218))
    d.text((160,110),"SYNTHETIC DOCUMENT",fill=(24,30,32))
    for i in range(8):
        d.line((145,150+i*26,475-i*6,150+i*26),fill=(65,67,64),width=3)
    d.rectangle((160,360,300,370),fill=(55,63,60))
    return img,corners

def data_uri(a):
    if not isinstance(a,Image.Image):a=Image.fromarray(np.uint8(np.clip(a,0,1)*255))
    buffer=io.BytesIO();a.thumbnail((420,330));a.save(buffer,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()

def rmse(estimated,truth):
    return min(float(np.sqrt(np.mean(np.sum((estimated-truth[list(p)])**2,axis=1)))) for p in itertools.permutations(range(4)))

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);image,truth=synthetic_document()
    result={}
    panels=[("Synthetic input",image.copy())]
    for name,method in [("Baseline",cap_run_baseline),("Weighted Hough + cleanup",cap_run_full)]:
        r=method(np.asarray(image).astype(np.float32)/255)
        est=np.asarray(r["corners"])
        result[name]={"corner_rmse_pixels":rmse(est,truth),"runtime_seconds":float(r["runtime_seconds"]),"detected_corners":est.tolist(),"scan_shape":list(r["scan"].shape)}
        panels.append((name,r["scan"]))
    uris=[data_uri(x) for _,x in panels]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="960" height="340" viewBox="0 0 960 340"><rect width="960" height="340" fill="#fff"/>']
    for i,((name,_),uri) in enumerate(zip(panels,uris)):
        x=10+i*320;parts.append(f'<text x="{x+155}" y="24" text-anchor="middle" font-family="sans-serif" font-size="14" fill="#1f2937">{name}</text><image x="{x}" y="37" width="310" height="290" preserveAspectRatio="xMidYMid meet" xlink:href="{uri}"/>')
    parts.append('</svg>');(out/"document-demo.svg").write_text("".join(parts))
    (out/"demo-metrics.json").write_text(json.dumps({"image":"synthetic original","ground_truth_corners":truth.tolist(),"methods":result},indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="results");a=p.parse_args();run(a.output)
