import cv2, numpy as np
p=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\phone_in_view_auto.png"
im=cv2.imread(p).astype(np.float32)
for name,g in [("x4",4.0),("x8",8.0)]:
    out=np.clip(im*g,0,255).astype(np.uint8)
    cv2.imwrite(p.replace(".png",f"_{name}.png"),out)
print("done",im.max(),np.percentile(im,[50,90,99]))
