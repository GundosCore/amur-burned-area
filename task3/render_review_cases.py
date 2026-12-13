import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from review_screen import (qa, use, pred, p1, p2, p3, s1, s2, panel, bounds, burn, tr, crs, loc, dnbr,
                    vb, va, nb, na, sb, sa)
from rasterio.warp import transform

def json_out(filename, data):
    (qa / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def coll(features):
    return {"type":"FeatureCollection","features":features}

# Fixed centers from the paired RGB/SWIR views; tighten to homogeneous patches.
negative = [
    ('B01',130,140,'Полог хорошо прослеживается на двух датах; ко второй дате однородное озеленение без локального потемнения.'),
    ('B02',124,374,'Однородный участок полога к востоку от N–S просеки, вдали от границы: во втором кадре озеленение, не локальный тёмный шрам.'),
    ('B03',245,155,'Восточная сторона постоянной линейной просеки; зелёное покрытие второго кадра и нет локального потемнения.'),
    ('B04',480,135,'Сохраняется дробная структура растительности; второй кадр показывает связное озеленение без нового тёмного шрама.'),
]
bfeatures=[]; btable=[]
for name,r,c,note in negative:
    R,C=r-5,c-5; T,U=r+6,c+6
    cols,rows=zip(*((C,R),(C,T),(U,T),(U,R),(C,R))) # anticlockwise in map
    xs,ys=tr*(np.asarray(cols),np.asarray(rows))
    lon,lat=transform(crs,'EPSG:4326',xs,ys)
    sl=np.s_[R:T,C:U]
    assert use[sl].all() and (~burn[sl]).all() and bounds[sl].all()
    props={"roi_id":name,"label":"visually_supported_unburned","bounds_0based_half_open_rc":[R,C,T,U],
           "center_lonlat":loc(r,c),"evidence":note}
    bfeatures.append({"type":"Feature","properties":props,"geometry":{"type":"Polygon",
                         "coordinates":[[[float(x),float(y)] for x,y in zip(lon,lat)]]}})
    btable.append({**props,"valid_pixels":int(use[sl].sum()),"predicted_positive_pixels":int(pred[sl].sum()),
                   "median_dnbr":round(float(np.median(dnbr[sl])),5)})
json_out('background_visual_rois.geojson',coll(bfeatures))
json_out('background_stats.json',btable)

case_msgs = [
    ('A',445,475,
     'Одно и то же поле у диагональной светлой дороги: на обе даты сохраняются границы и полосчатая фактура. В месте прогноза не видно нового пятна угольного потемнения, B8A даже вырос.',
     'Изменение влажности/состояния голой почвы или обработка поля; по двум кадрам причина не установлена.'),
    ('B',411,495,
     'Узкая тревога на неоднородной поверхности у постоянной дуги полевой дороги. До/после заметны те же полосы и границы, без нового общего тёмного пятна; B8A изменился мало.',
     'Изменение отражения голого грунта, землепользование или малый сдвиг на контрастной кромке; причина не установлена.'),
]
mask=pred & use & ~burn
lab,n=ndi.label(mask,structure=np.ones((3,3))); nums=np.bincount(lab.ravel())
eprops=[]
for tag,r,c,obs,hyp in case_msgs:
    assert mask[r,c] and vb[0,r,c]==5 and va[0,r,c]==5
    k=int(lab[r,c]); xy=loc(r,c)
    swir=[round(float(a[0,r,c]),4) for a in (sb,sa)]
    nir=[round(float(a[0,r,c]),4) for a in (nb,na)]
    d=round(float(dnbr[r,c]),5)
    half=15
    sl=np.s_[r-half:r+half+1,c-half:c+half+1]
    ctx=p2.copy()
    # Small overview: map the crop location against the real reference boundary, even though no boundary falls in the crop.
    from review_screen import edge
    ctx[edge(burn)]=[45,255,255]
    ctx[edge(bounds)]=[255,255,100]
    ctx=Image.fromarray(ctx).resize((234,280),Image.Resampling.BICUBIC)
    mdraw=ImageDraw.Draw(ctx)
    bx0=round((c-half)*234/p2.shape[1]); bx1=round((c+half+1)*234/p2.shape[1])
    by0=round((r-half)*280/p2.shape[0]); by1=round((r+half+1)*280/p2.shape[0])
    mdraw.rectangle((bx0,by0,bx1,by1),outline=(255,190,20),width=2)
    five=[]; s=6
    for v in (p1,p2,s1,s2,p3):
        v=v[sl].copy()
        five.append(v)
    pans = panel(five, ['5 мая · RGB','22 мая · RGB','5 мая · SWIR/NIR/R','22 мая · SWIR/NIR/R','22 мая · прогноз'],size=s)
    vals=Image.new("RGB",(pans.width+ctx.width+18,ctx.height+82),(20,21,24))
    vals.paste(pans,(0,40)); vals.paste(ctx,(pans.width+10,40))
    from review_screen import FONT
    fv = FONT.font_variant(size=16)
    ddraw=ImageDraw.Draw(vals)
    ddraw.text((6,7),f"{tag}  ·  Вероятное ложное срабатывание  ·  {xy[1]:.7f}° с. ш., {xy[0]:.7f}° в. д.  ·  dNBR {d:.5f}",fill='white',font=fv)
    ddraw.text((6,pans.height+52),"Жёлтая рамка — пиксель проверки. Оранжевый — прогноз гари. Бирюзовая линия — сезонный контур.",fill='white',font=fv)
    ddraw.text((6,pans.height+80),"Фрагмент 620 × 620 м. Вывод основан на визуальном сравнении снимков.",fill='white',font=fv)
    ddraw.text((6,ctx.height+52),"Contains modified Copernicus Sentinel data 2020  ·  Контур © Greenpeace 2020, CC BY-SA 2.0",fill='white',font=fv)
    for i in range(len(five)):
        i0=i*(31*s+4)+half*s
        y0=40+32+half*s
        ddraw.rectangle((i0-1,y0-1,i0+s,y0+s),outline=(255,210,25),width=1)
    vals.save(qa/f"example_{tag}.png",optimize=True)
    eprops.append({"case":tag,"confidence":"probable_false_positive_visual_not_independently_confirmed","pixel_rc0":[r,c],
                   "scene_ids":["S2B_52UEV_20200505_0_L2A","S2B_52UEV_20200522_0_L2A"],
                   "valid":True,"prediction":1,"in_seasonal_reference":False,"in_optional_extent":bool(bounds[r,c]),
                   "B8A_before_after":nir,"B12_before_after":swir,"SCL_before_after":[5,5],"dnbr":d,
                   "outside_reference_cluster_8_connected_pixels":int(nums[k]),
                   "review_window_predicted_pixels":int(pred[sl].sum()),
                   "full_grid_context":"displayed cyan seasonal outline; the crop is not on the outline",
                   "evidence_observation":obs,"cause_hypothesis":hyp,
                   "use_as_metric_label":False,"panel_file":f"example_{tag}.png","coordinates":xy})
json_out('examples.json',eprops)
json_out('examples.geojson',coll([{"type":"Feature","geometry":{"type":"Point","coordinates":x["coordinates"]},
                                  "properties":{k:v for k,v in x.items() if k!="coordinates"}} for x in eprops]))
print(json.dumps({"background":btable,"examples":eprops},ensure_ascii=False,indent=2))

