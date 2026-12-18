import cv2
p=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\view_ev-2.png"
im=cv2.imread(p); h,w=im.shape[:2]
for name,(y0,y1,x0,x1) in {"tl":(0,h//2,0,w//2),"tr":(0,h//2,w//2,w),"bl":(h//2,h,0,w//2),"br":(h//2,h,w//2,w)}.items():
    cv2.imwrite(p.replace(".png",f"_{name}.png"),im[y0:y1,x0:x1])
print(im.shape)
