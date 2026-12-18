import json
labels=["静置","倾斜X(pitch)","回中","倾斜Y(roll)","回中","绕Z旋转","快晃","抬起放下","轻敲","盖光","松开","吹气"]
ks=[(124150,0),(132150,1),(140150,2),(148150,3),(156150,4),(164150,5),(172150,6),(180150,7),(188150,8),(196150,9),(204150,10),(212150,11),(220150,12)]
off=121.876
meta={"video":"VID_20261217_190341.mp4","csv":"spark_label2_1900.csv","offset_s":off,
 "formula":"video_t = board_ms/1000 - offset_s","k":ks,
 "slots":[{"slot":i+1,"label":labels[i],"start_ms":ks[i][0],"end_ms":ks[i+1][0],
           "video_start_s":round(ks[i][0]/1000-off,3),"video_end_s":round(ks[i+1][0]/1000-off,3)} for i in range(12)]}
json.dump(meta,open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\label2_alignment.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved")
