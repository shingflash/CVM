import numpy as np, cv2
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
fr=np.load(BASE+r"\data\mm_ref_phone_1218_frames.npy").astype(np.float32)
def enh(im,clip=3):
    g=cv2.cvtColor(im.astype(np.uint8),cv2.COLOR_RGB2GRAY)
    clahe=cv2.createCLAHE(clipLimit=clip,tileGridSize=(8,8))
    out=clahe.apply(g)
    return cv2.cvtColor(out,cv2.COLOR_GRAY2RGB)
# choose stable-ish frames
for i in [300,1050,1200,1700]:
    im=fr[i]
    vis=enh(im,4)
    cv2.imwrite(BASE+rf"\multimodal\ref_enh_{i}.png",cv2.resize(vis,(640,480),interpolation=cv2.INTER_NEAREST))
# crop candidate region from median low frames
lo=fr[3:]
med=np.median(lo,0).clip(0,255).astype(np.uint8)
vis=enh(med,5)
crop=vis[0:120,40:140]
cv2.imwrite(BASE+r"\multimodal\ref_crop_cand.png",cv2.resize(crop,(600,720),interpolation=cv2.INTER_NEAREST))
# also left strip full height
crop2=vis[40:130,0:110]
cv2.imwrite(BASE+r"\multimodal\ref_crop_left.png",cv2.resize(crop2,(660,540),interpolation=cv2.INTER_NEAREST))
print("saved")
