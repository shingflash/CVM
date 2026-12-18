p=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\REPORT.md"
t=open(p,encoding="utf-8").read()
print("len",len(t),"last lines:")
print("\n".join(t.splitlines()[-6:]))
