import cv2, numpy as np
for name,p in [("pc",r"spark_phys\data\dual_dual_1218f_pc\f_000860.jpg"),("phone",r"spark_phys\data\dual_dual_1218f_phone\f_000300.jpg")]:
    im=cv2.imread(p)
    im2=np.clip(im.astype(np.float32)*8,0,255).astype(np.uint8)
    cv2.imwrite(r"spark_phys\multimodal\dual_sample_%s_bright.jpg"%name,im2,[int(cv2.IMWRITE_JPEG_QUALITY),90])
    print(name, im.mean(), im2.mean())
