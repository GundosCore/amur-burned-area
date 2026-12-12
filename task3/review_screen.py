import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio as rio
from rasterio.features import rasterize
from rasterio.warp import transform

base = Path(__file__).parent.parent
proc=base / "data/processed"
qa=base / "reports" / "task3" / "review-export"
qa.mkdir(parents=True, exist_ok=True)
try: FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
except OSError: FONT=ImageFont.load_default()
def load(path):
    with rio.open(path) as ds:
        return ds.read(), ds.transform, ds.crs
def rgb(v, low, high, gamma=1.0):
    t = np.moveaxis(np.clip((v - np.asarray(low)[:,None,None]) /
        (np.asarray(high) - low)[:,None,None],0,1),0,-1)**gamma
    return np.nan_to_num(t*255).astype('uint8')
def panel(imgs, title, size=1, grid=None, row0=0, col0=0):
    h,w=imgs[0].shape[:2]
    frame=Image.new("RGB",(len(imgs)*(w*size+4),h*size+32),(20,21,24))
    for k,data in enumerate(imgs):
        im=Image.fromarray(data).resize((w*size,h*size),Image.Resampling.NEAREST)
        loc=(k*(w*size+4),32)
        frame.paste(im,loc)
        d=ImageDraw.Draw(frame)
        d.text((loc[0]+3,3),title[k],font=FONT,fill='white')
        if grid:
            for c in range(-col0%grid,w,grid):
                d.line([(loc[0]+c*size,32),(loc[0]+c*size,32+h*size)],fill=(140,140,165))
                d.text((loc[0]+c*size+2,32),str(c+col0),font=FONT,fill='white',stroke_fill='black',stroke_width=1)
            for r in range(-row0%grid,h,grid):
                d.line([(loc[0],32+r*size),(loc[0]+w*size,32+r*size)],fill=(140,140,165))
                d.text((loc[0]+2,32+r*size),str(r+row0),font=FONT,fill='white',stroke_fill='black',stroke_width=1)
    return frame
def edge(mask):
    return mask & ~(np.roll(mask,1,0) & np.roll(mask,-1,0) & np.roll(mask,1,1) & np.roll(mask,-1,1))
def mix(a, m, c, opacity=.55):
    out=a.copy()
    out[m]=out[m]*(1-opacity)+np.array(c)*opacity
    return out
before, tr, crs = load(proc/'before/RGB.tif')
after, _, _ = load(proc/'after/RGB.tif')
nb, _, _ = load(proc/'before/B8A.tif')
na, _, _ = load(proc/'after/B8A.tif')
sb, _, _ = load(proc/'before/B12.tif')
sa, _, _ = load(proc/'after/B12.tif')
vb, _, _ = load(proc/'before/SCL.tif')
va, _, _ = load(proc/'after/SCL.tif')
use=load(proc/'valid.tif')[0][0]==1
ref=json.loads((base/'docs/01-data/reference/selected_fire.geojson').read_text())
ref_poly=rio.warp.transform_geom('EPSG:4326',crs,ref['features'][0]['geometry'])
burn=rasterize([ref_poly],out_shape=use.shape,transform=tr).astype(bool)
bounds=load(proc/'extent/inside.tif')[0][0]==1
xat, yat = np.nonzero(bounds)
from sys import argv
def loc(r,c):
    x,y=tr*(c+.5,r+.5)
    lon,lat=transform(crs,'EPSG:4326',[x],[y])
    return [round(lon[0],7),round(lat[0],7)]
p1=rgb(before,[.02]*3,[.22,.19,.15],.9)
p2=rgb(after,[.02]*3,[.22,.19,.15],.9)
s1=rgb(np.concatenate([sb,nb,before[:1]]),[.025]*3,[.31,.45,.2],.85)
s2=rgb(np.concatenate([sa,na,after[:1]]),[.025]*3,[.31,.45,.2],.85)
dnbr=((nb-sb)/(nb+sb)-(na-sa)/(na+sa))[0]
if 'overview' in argv:
    panel([p1,p2],['May 05 RGB','May 22 RGB'],grid=50).save(qa/'overview_rgb.png')
    panel([s1,s2],['May 05 SWIR/NIR/red','May 22 SWIR/NIR/red'],grid=50).save(qa/'overview_swir.png')
pred_file=proc/'prediction.tif'
if pred_file.is_file():
    pred=load(pred_file)[0][0]==1
    e=edge(burn); ee=edge(bounds)
    p3=mix(p2,pred,(255,100,60))
    p3[e]=[50,255,255]
    p3[ee]=[255,255,120]
    p3[~use]=[180,180,180]
    if 'overview' in argv:
        panel([p2,p3],['May 22 RGB','prediction / seasonal reference / extent'],grid=50).save(qa/'overview_pred.png')
if 'crop' in argv:
    ix=argv.index('crop')
    r,c,half=map(int,argv[ix+1:ix+4])
    rr=slice(r-half,r+half+1); cc=slice(c-half,c+half+1)
    cropped=[x[rr,cc].copy() for x in [p1,p2,s1,s2,p3]]
    for x in cropped:
        x[half,half-3:half+4]=[250,230,30]
        x[half-3:half+4,half]=[250,230,30]
    panel(cropped,['May 5 RGB','May 22 RGB','May 5 SWIR/NIR/R','May 22 SWIR/NIR/R','May 22 + prediction'],size=max(2,175//(half*2+1))).save(qa/f'crop_{r}_{c}.png')
    ra=slice(r-2,r+3); ca=slice(c-2,c+3)
    print(json.dumps({"row":r,"col":c,"wgs84_lonlat":loc(r,c),
       "values":{k:float(v[0,r,c]) for k,v in zip(['nir_05','nir_22','swir_05','swir_22','scl_05','scl_22'],[nb,na,sb,sa,vb,va])},
       "dnbr":float(dnbr[r,c]),"pred":bool(pred[r,c]),"in_ref":bool(burn[r,c]),"visible":bool(use[r,c]),
       "nearest_5x5":{"pred":pred[ra,ca].astype(int).tolist(),"dnbr":[[round(float(z),3) for z in array] for array in dnbr[ra,ca]]}},ensure_ascii=False))

