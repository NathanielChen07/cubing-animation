import numpy as np, matplotlib, sys; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, find_peaks
import warnings; warnings.filterwarnings("ignore")
sr,x=wavfile.read(sys.argv[1]); x=x.astype(float)/32768
x=sosfilt(butter(2,150,btype="high",fs=sr,output="sos"),x)
hp=sosfilt(butter(4,4000,btype="high",fs=sr,output="sos"),x)
win=int(0.002*sr)
env=np.sqrt(np.convolve(hp**2,np.ones(win)/win,mode="same"))
slow=np.sqrt(np.convolve(hp**2,np.ones(int(0.04*sr))/int(0.04*sr),mode="same"))
# clicks: sharp peaks well above the local rustle level
pk,_=find_peaks(env,height=np.percentile(env,97)*0.9,distance=int(0.07*sr))
pk=[p for p in pk if env[p]>2.2*slow[p] and 0.15*sr<p<len(x)-0.3*sr]
print("clicks found:",len(pk))
segs=[]
for k,p in enumerate(pk):
    prev=pk[k-1] if k else 0
    s0=max(p-int(0.11*sr), prev+int(0.03*sr))
    s1=p+int(0.045*sr)
    if k+1<len(pk): s1=min(s1, pk[k+1]-int(0.09*sr))
    if p-s0<int(0.035*sr) or s1-p<int(0.02*sr): continue
    seg=x[s0:s1].copy()
    fi,fo=int(0.006*sr),int(0.012*sr)
    seg[:fi]*=np.linspace(0,1,fi); seg[-fo:]*=np.linspace(1,0,fo)
    segs.append((seg,p-s0))
print("usable turn samples:",len(segs))
np.save("rec3/bank.npy",np.array([np.concatenate([[c],s]) for s,c in segs],dtype=object),allow_pickle=True)
fig,ax=plt.subplots(2,1,figsize=(14,6))
t=np.arange(len(x))/sr
ax[0].plot(t,x,lw=0.3); ax[0].plot(np.array(pk)/sr,[0.15]*len(pk),"rv",ms=4); ax[0].set_xlim(8.4,10.4)
for i,(s,c) in enumerate(segs[:12]):
    ax[1].plot(np.arange(len(s))/sr-c/sr+i*0.2,s,lw=0.4)
ax[1].set_title("first 12 extracted samples (click aligned)")
plt.tight_layout(); plt.savefig("extract3.png",dpi=65)
