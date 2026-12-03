"""
=============================================================================
URA521 - AI for Robotics | TIET 2026
Cross-Domain Acoustic Fault Detection: MIMII Dataset
=============================================================================
Run:  py -3.11 ura521_mimii_project.py
All plots saved to E:\Aaaaaaaa\results\
=============================================================================
"""
import os, sys, time, json, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)

print("=" * 65)
print("  URA521 - Acoustic Anomaly Detection | TIET 2026")
print("=" * 65)

import librosa, librosa.display
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report, roc_curve)
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image

torch.manual_seed(42)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[OK] Libraries loaded! Device: {DEVICE}")

# ── PATHS ──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
DATASET_BASE = str(SCRIPT_DIR / "dataset") if (SCRIPT_DIR / "dataset").exists() else (r"E:\Aaaaaaaa\dataset" if os.path.exists(r"E:\Aaaaaaaa\dataset") else r"C:\Aaaaaaaa\dataset")
RESULTS_DIR  = str(SCRIPT_DIR / "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# â”€â”€ CONFIG â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
C = dict(
    sr=16000, dur=10.0, n_mfcc=40, n_fft=1024, hop=512,
    n_mels=128, H=128, W=128, test_sz=0.20,
    bs=32, epochs=20, lr=1e-3, drop=0.50,
    max_norm=200, max_abn=None,
    machines=['fan','pump'], mids=['id_00','id_02','id_04','id_06']
)
print(f"[OK] Config: epochs={C['epochs']}, max_normal={C['max_norm']}/model, device={DEVICE}")

# â”€â”€ UTILS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def savefig(name):
    p = os.path.join(RESULTS_DIR, name)
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"    Saved: {name}")

def load_wav(fp):
    y, _ = librosa.load(fp, sr=C['sr'], duration=C['dur'], mono=True)
    n = int(C['sr']*C['dur'])
    return np.pad(y,(0,max(0,n-len(y))))[:n]

def log_mel(y):
    m = librosa.feature.melspectrogram(y=y,sr=C['sr'],n_mels=C['n_mels'],n_fft=C['n_fft'],hop_length=C['hop'])
    return librosa.power_to_db(m, ref=np.max)

def mfcc_feat(y):
    m  = librosa.feature.mfcc(y=y, sr=C['sr'], n_mfcc=C['n_mfcc'], n_fft=C['n_fft'], hop_length=C['hop'])
    d  = librosa.feature.delta(m)
    d2 = librosa.feature.delta(m, order=2)
    return np.concatenate([np.mean(m,1),np.std(m,1),np.mean(d,1),np.mean(d2,1)])

def get_files(max_norm=None, max_abn=None):
    paths, labels = [], []
    for m in C['machines']:
        for mid in C['mids']:
            for split,lbl in [('normal',0),('abnormal',1)]:
                folder = Path(DATASET_BASE)/m/mid/split
                if not folder.exists(): continue
                files = sorted(folder.glob('*.wav'))
                cap = max_norm if split=='normal' else max_abn
                if cap: files = files[:cap]
                paths  += [str(f) for f in files]
                labels += [lbl]*len(files)
    return paths, np.array(labels)

def evaluate(y_true, y_pred, y_prob, name):
    acc = accuracy_score(y_true,y_pred)
    f1  = f1_score(y_true,y_pred,average='weighted')
    auc = roc_auc_score(y_true,y_prob)
    cm  = confusion_matrix(y_true,y_pred)
    print(f"\n{'='*55}\n  {name}\n{'='*55}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  Confusion Matrix:")
    print(f"              Pred:Normal  Pred:Anomal")
    print(f"  Act:Normal  {cm[0][0]:8d}     {cm[0][1]:8d}")
    print(f"  Act:Anomal  {cm[1][0]:8d}     {cm[1][1]:8d}")
    print(classification_report(y_true,y_pred,target_names=['Normal','Anomalous']))
    return dict(name=name,acc=acc,f1=f1,auc=auc,cm=cm,pred=y_pred,prob=y_prob)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 1: DATASET INVENTORY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 1: Dataset Inventory " + "-"*32)
total=0
print(f"{'Machine':<8} {'Model':<8} {'Split':<10} {'Files':>6}")
print("-"*36)
for m in C['machines']:
    for mid in C['mids']:
        for split in ['normal','abnormal']:
            p = Path(DATASET_BASE)/m/mid/split
            n = len(list(p.glob('*.wav'))) if p.exists() else 0
            total += n
            if n: print(f"{m:<8} {mid:<8} {split:<10} {n:>6}")
print(f"  TOTAL: {total} files  ({total*10/3600:.1f} hours of audio)")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 2: VISUALIZATIONS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 2: Visualizations " + "-"*35)
y_norm = load_wav(str(Path(DATASET_BASE)/'fan'/'id_00'/'normal'/'00000000.wav'))
y_abn  = load_wav(str(Path(DATASET_BASE)/'fan'/'id_00'/'abnormal'/'00000000.wav'))

# Waveforms
fig, axes = plt.subplots(2,1,figsize=(14,6))
fig.suptitle('Raw Waveform Comparison - Fan id_00 (6 dB SNR)', fontsize=14, fontweight='bold')
times = np.linspace(0,C['dur'],len(y_norm))
axes[0].plot(times,y_norm,color='#2196F3',lw=0.5,alpha=0.8)
axes[0].set_title('NORMAL Fan Sound'); axes[0].set_ylabel('Amplitude'); axes[0].grid(True,alpha=0.3)
axes[1].plot(times,y_abn,color='#F44336',lw=0.5,alpha=0.8)
axes[1].set_title('ANOMALOUS Fan Sound'); axes[1].set_ylabel('Amplitude')
axes[1].set_xlabel('Time (s)'); axes[1].grid(True,alpha=0.3)
plt.tight_layout(); savefig('01_waveform_comparison.png')
print(f"  Normal RMS:   {np.sqrt(np.mean(y_norm**2)):.5f}")
print(f"  Abnormal RMS: {np.sqrt(np.mean(y_abn**2)):.5f}")
print("  KEY: Waveforms look SIMILAR -> amplitude thresholding FAILS!")

# Spectrograms
s_norm = log_mel(y_norm); s_abn = log_mel(y_abn)
fig,axes = plt.subplots(1,2,figsize=(16,5))
fig.suptitle('Log-Mel Spectrogram Comparison - Fan id_00 (6 dB SNR)', fontsize=14, fontweight='bold')
for ax,spec,title,cmap in zip(axes,[s_norm,s_abn],['NORMAL Fan','ANOMALOUS Fan'],['Blues','Reds']):
    img = librosa.display.specshow(spec,sr=C['sr'],hop_length=C['hop'],x_axis='time',y_axis='mel',ax=ax,cmap=cmap)
    ax.set_title(title,fontsize=13); fig.colorbar(img,ax=ax,format='%+2.0f dB')
plt.tight_layout(); savefig('02_spectrogram_comparison.png')
print(f"  Spectrogram shape: {s_norm.shape}  <- 2D IMAGE for CNN!")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 3: MFCC FEATURE EXTRACTION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 3: MFCC Extraction " + "-"*34)
all_paths, all_labels = get_files(max_norm=C['max_norm'], max_abn=C['max_abn'])
print(f"  Total files to process: {len(all_paths)}")
X_list, y_list = [], []
t0 = time.time()
for i,(fp,lbl) in enumerate(zip(all_paths,all_labels)):
    try:
        X_list.append(mfcc_feat(load_wav(fp)))
        y_list.append(lbl)
    except: pass
    if (i+1)%200==0 or (i+1)==len(all_paths):
        pct=(i+1)/len(all_paths)*100
        eta=(time.time()-t0)/(i+1)*(len(all_paths)-i-1)
        print(f"  [{int(pct)//5*'#':{20}s}] {pct:.0f}% ETA:{eta:.0f}s", end='\r')
X_mfcc = np.array(X_list); y_all = np.array(y_list)
print(f"\n[OK] Features: {X_mfcc.shape} | Normal:{(y_all==0).sum()} Abnormal:{(y_all==1).sum()}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 4: CLASSICAL ML BASELINE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 4: Classical ML Baseline " + "-"*28)
X_tr_r,X_te_r,y_tr,y_te = train_test_split(X_mfcc,y_all,test_size=C['test_sz'],random_state=42,stratify=y_all)
sc = StandardScaler(); X_tr = sc.fit_transform(X_tr_r); X_te = sc.transform(X_te_r)
print(f"  Train:{len(X_tr)} Test:{len(X_te)}")

# SVM
print("  Training SVM..."); t0=time.time()
svm = SVC(kernel='rbf',C=10,gamma='scale',class_weight='balanced',probability=True,random_state=42)
svm.fit(X_tr,y_tr); st=time.time()-t0
t0=time.time(); yps=svm.predict(X_te); ybs=svm.predict_proba(X_te)[:,1]; ms_svm=(time.time()-t0)/len(X_te)*1000
print(f"  SVM: {st:.0f}s train | {ms_svm:.2f} ms/clip infer")

# RF
print("  Training Random Forest..."); t0=time.time()
rf = RandomForestClassifier(n_estimators=200,max_depth=20,class_weight='balanced',n_jobs=-1,random_state=42)
rf.fit(X_tr,y_tr); rt=time.time()-t0
t0=time.time(); ypr=rf.predict(X_te); ybr=rf.predict_proba(X_te)[:,1]; ms_rf=(time.time()-t0)/len(X_te)*1000
print(f"  RF:  {rt:.0f}s train | {ms_rf:.2f} ms/clip infer")

svm_r = evaluate(y_te,yps,ybs,'MFCC + SVM')
rf_r  = evaluate(y_te,ypr,ybr,'MFCC + Random Forest')

# Feature importance
imps = rf.feature_importances_
fn   = [f'MFCC_Mean_{i}' for i in range(C['n_mfcc'])]+[f'MFCC_Std_{i}' for i in range(C['n_mfcc'])]+\
       [f'Delta_{i}' for i in range(C['n_mfcc'])]+[f'Delta2_{i}' for i in range(C['n_mfcc'])]
ti   = np.argsort(imps)[::-1][:20]
fig,ax = plt.subplots(figsize=(14,5))
ax.bar(range(20),imps[ti],color='steelblue',alpha=0.85)
ax.set_xticks(range(20)); ax.set_xticklabels([fn[i] for i in ti],rotation=45,ha='right',fontsize=8)
ax.set_title('Random Forest - Top 20 MFCC Feature Importances',fontsize=13,fontweight='bold')
ax.set_ylabel('Importance (Gini)'); ax.grid(True,axis='y',alpha=0.3)
plt.tight_layout(); savefig('03_feature_importance.png')

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 5: CNN ON LOG-MEL SPECTROGRAMS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 5: CNN on Log-Mel Spectrograms " + "-"*22)

class MIIIDS(Dataset):
    def __init__(self,paths,labels,aug=False):
        self.P,self.L,self.aug=paths,labels,aug
    def __len__(self): return len(self.P)
    def __getitem__(self,i):
        y=load_wav(self.P[i])
        if self.aug:
            y=np.roll(y,np.random.randint(-8000,8000))*np.random.uniform(0.8,1.2)
        lm=log_mel(y)
        rs=np.array(Image.fromarray(lm).resize((C['W'],C['H']),Image.BILINEAR),dtype=np.float32)
        nm=(rs-rs.min())/(rs.max()-rs.min()+1e-8)
        return torch.FloatTensor(nm).unsqueeze(0), torch.tensor(self.L[i],dtype=torch.long)

pt,pu,yt,yu=train_test_split(all_paths,all_labels,test_size=C['test_sz'],random_state=42,stratify=all_labels)
trd=MIIIDS(pt,yt,aug=True); ted=MIIIDS(pu,yu)
trl=DataLoader(trd,batch_size=C['bs'],shuffle=True,num_workers=0)
tel=DataLoader(ted,batch_size=C['bs'],shuffle=False,num_workers=0)
print(f"  Train:{len(trd)} Test:{len(ted)}")

class CNN(nn.Module):
    def __init__(self,drop=0.5):
        super().__init__()
        def blk(i,o):
            return nn.Sequential(
                nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(True),
                nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(True),
                nn.MaxPool2d(2,2),nn.Dropout2d(drop*0.4))
        self.f=nn.Sequential(blk(1,32),blk(32,64),blk(64,128))
        self.c=nn.Sequential(nn.Flatten(),nn.Linear(128*16*16,256),nn.ReLU(True),nn.Dropout(drop),nn.Linear(256,2))
    def forward(self,x): return self.c(self.f(x))

model=CNN(drop=C['drop']).to(DEVICE)
np_=sum(p.numel() for p in model.parameters())
print(f"  CNN: {np_:,} parameters")

nrm=(yt==0).sum(); nabn=(yt==1).sum()
cw=torch.FloatTensor([1.0,nrm/nabn]).to(DEVICE)
crit=nn.CrossEntropyLoss(weight=cw)
opt=optim.Adam(model.parameters(),lr=C['lr'],weight_decay=1e-4)
sch=optim.lr_scheduler.ReduceLROnPlateau(opt,'min',patience=3,factor=0.5)

def epoch(model,loader,train=True):
    model.train() if train else model.eval()
    tl,tc,tt,AP,AB,AT=[],[],[],[],[],[]
    ctx=torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X,y in loader:
            X,y=X.to(DEVICE),y.to(DEVICE)
            if train: opt.zero_grad()
            o=model(X); l=crit(o,y)
            if train: l.backward(); opt.step()
            p=torch.softmax(o,1)[:,1]
            tl.append(l.item()*X.size(0)); tc.append((o.argmax(1)==y).sum().item()); tt.append(X.size(0))
            AP.extend(o.argmax(1).cpu().numpy()); AB.extend(p.detach().cpu().numpy()); AT.extend(y.cpu().numpy())
    return sum(tl)/sum(tt),sum(tc)/sum(tt),np.array(AP),np.array(AB),np.array(AT)

print(f"  Training {C['epochs']} epochs on {DEVICE}...")
hist={'tl':[],'vl':[],'ta':[],'va':[]}; bvl=1e9; ct0=time.time()
for ep in range(1,C['epochs']+1):
    trl_l,tra,*_=epoch(model,trl,train=True)
    vll,vla,_,_,_=epoch(model,tel,train=False)
    sch.step(vll)
    hist['tl'].append(trl_l);hist['vl'].append(vll);hist['ta'].append(tra);hist['va'].append(vla)
    if vll<bvl: bvl=vll; torch.save(model.state_dict(),os.path.join(RESULTS_DIR,'best_model.pt'))
    print(f"  Ep {ep:2d}/{C['epochs']} | TrLoss={trl_l:.4f} TrAcc={tra*100:.1f}% | VlLoss={vll:.4f} VlAcc={vla*100:.1f}%")
print(f"[OK] CNN done in {time.time()-ct0:.0f}s")

# Curves
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,5))
fig.suptitle('CNN Training History',fontsize=14,fontweight='bold')
ep_r=range(1,C['epochs']+1)
a1.plot(ep_r,hist['tl'],'b-',lw=2,label='Train'); a1.plot(ep_r,hist['vl'],'r-',lw=2,label='Val')
a1.set_title('Loss'); a1.legend(); a1.grid(True,alpha=0.3)
a2.plot(ep_r,[x*100 for x in hist['ta']],'b-',lw=2,label='Train'); a2.plot(ep_r,[x*100 for x in hist['va']],'r-',lw=2,label='Val')
a2.set_title('Accuracy (%)'); a2.legend(); a2.grid(True,alpha=0.3)
plt.tight_layout(); savefig('04_training_curves.png')

model.load_state_dict(torch.load(os.path.join(RESULTS_DIR,'best_model.pt'),map_location=DEVICE))
_,_,yp_cnn,yb_cnn,yt_cnn=epoch(model,tel,train=False)

# CPU inference timing
model.cpu().eval(); samp=next(iter(tel))[0][:1]
t0=time.time()
for _ in range(30):
    with torch.no_grad(): model(samp)
ms_cnn=(time.time()-t0)/30*1000
model.to(DEVICE)

cnn_r=evaluate(yt_cnn,yp_cnn,yb_cnn,'CNN (Log-Mel Spectrogram)')
print(f"\n  CNN CPU Inference: {ms_cnn:.1f} ms/clip")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 6: COMPARISON PLOTS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 6: Comparison Plots " + "-"*33)

# Confusion matrices
fig,axes=plt.subplots(1,3,figsize=(18,5))
fig.suptitle('Confusion Matrices - All Models (Fan+Pump, 6dB SNR)',fontsize=13,fontweight='bold')
for ax,res,nm in zip(axes,[svm_r,rf_r,cnn_r],['MFCC+SVM','MFCC+RF','CNN']):
    pct=res['cm'].astype(float)/res['cm'].sum(axis=1,keepdims=True)*100
    sns.heatmap(pct,annot=True,fmt='.1f',ax=ax,cmap='Blues',
                xticklabels=['Normal','Anomalous'],yticklabels=['Normal','Anomalous'],vmin=0,vmax=100)
    ax.set_title(f"{nm}\nAcc={res['acc']*100:.1f}%  F1={res['f1']:.3f}  AUC={res['auc']:.3f}",fontsize=10)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout(); savefig('05_confusion_matrices.png')

# ROC curves
plt.figure(figsize=(8,7))
for res,col,nm,yt in [(svm_r,'#1565C0','MFCC+SVM',y_te),(rf_r,'#2E7D32','MFCC+RF',y_te),(cnn_r,'#B71C1C','CNN',yt_cnn)]:
    fpr,tpr,_=roc_curve(yt,res['prob'])
    plt.plot(fpr,tpr,color=col,lw=2.5,label=f"{nm} (AUC={res['auc']:.3f})")
plt.plot([0,1],[0,1],'k--',lw=1.5,label='Random (AUC=0.500)')
plt.xlabel('False Positive Rate',fontsize=12); plt.ylabel('True Positive Rate',fontsize=12)
plt.title('ROC Curves - Model Comparison',fontsize=13,fontweight='bold')
plt.legend(fontsize=11); plt.grid(True,alpha=0.3)
plt.tight_layout(); savefig('06_roc_curves.png')

# Bar chart
sv=[svm_r['acc']*100,svm_r['f1'],svm_r['auc']]
rv=[rf_r['acc']*100,rf_r['f1'],rf_r['auc']]
cv=[cnn_r['acc']*100,cnn_r['f1'],cnn_r['auc']]
x,w=np.arange(3),0.25
fig,ax=plt.subplots(figsize=(11,6))
b1=ax.bar(x-w,sv,w,label='MFCC+SVM',color='#1565C0',alpha=0.85)
b2=ax.bar(x,rv,w,label='MFCC+RF',color='#2E7D32',alpha=0.85)
b3=ax.bar(x+w,cv,w,label='CNN',color='#B71C1C',alpha=0.85)
for bars in [b1,b2,b3]:
    for bar in bars:
        h=bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2.,h+0.3,f'{h:.2f}',ha='center',fontsize=9,fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(['Accuracy (%)','F1-Score','AUC-ROC'],fontsize=12)
ax.set_title('Model Performance Comparison',fontsize=13,fontweight='bold')
ax.legend(fontsize=11); ax.grid(True,axis='y',alpha=0.3); ax.set_ylim([0,115])
plt.tight_layout(); savefig('07_model_comparison_bar.png')

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 7: ROBOTICS SENSOR-TO-ACTION PIPELINE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n-- Section 7: Robotics Sensor-to-Action Pipeline " + "-"*16)
THRESH=0.60
LOCS={'fan':{'block':'Engg Block A','unit':'HVAC-A3'},'pump':{'block':'Workshop','unit':'PUMP-W1'}}

def get_action(pred,conf):
    if pred=='NORMAL':   return 'CONTINUE_PATROL - No action'
    if conf<0.75:        return 'FLAG_FOR_REVIEW - Manual inspection in 24h'
    if conf<0.90:        return 'DISPATCH_ROBOT  - 60s diagnostic recording'
    return                      'IMMEDIATE_ALERT - Notify maintenance NOW!'

def run_clip(fpath, machine, mid):
    t0=time.time()
    y=load_wav(fpath)
    lm=log_mel(y)
    rs=np.array(Image.fromarray(lm).resize((C['W'],C['H']),Image.BILINEAR),dtype=np.float32)
    nm=(rs-rs.min())/(rs.max()-rs.min()+1e-8)
    t=torch.FloatTensor(nm).unsqueeze(0).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        probs=torch.softmax(model(t),1)[0]
        conf=probs[1].item()
    pred='ANOMALOUS' if conf>THRESH else 'NORMAL'
    ms=(time.time()-t0)*1000
    return dict(ts=datetime.now().strftime('%H:%M:%S'),machine=machine,mid=mid,
                file=os.path.basename(fpath),pred=pred,conf=round(conf,4),
                ms=round(ms,1),loc=LOCS.get(machine,{}),action=get_action(pred,conf))

clips=[
    (f'{DATASET_BASE}/fan/id_00/normal/00000000.wav',   'fan', 'id_00'),
    (f'{DATASET_BASE}/fan/id_00/normal/00000005.wav',   'fan', 'id_00'),
    (f'{DATASET_BASE}/fan/id_00/abnormal/00000000.wav', 'fan', 'id_00'),
    (f'{DATASET_BASE}/fan/id_02/abnormal/00000000.wav', 'fan', 'id_02'),
    (f'{DATASET_BASE}/fan/id_04/normal/00000010.wav',   'fan', 'id_04'),
    (f'{DATASET_BASE}/pump/id_00/normal/00000000.wav',  'pump','id_00'),
    (f'{DATASET_BASE}/pump/id_00/abnormal/00000000.wav','pump','id_00'),
    (f'{DATASET_BASE}/pump/id_02/abnormal/00000000.wav','pump','id_02'),
    (f'{DATASET_BASE}/pump/id_04/normal/00000005.wav',  'pump','id_04'),
]

print("\n  TIET ACOUSTIC MONITORING ROBOT - PATROL LOG")
print("  " + "="*58)
log=[]
for fp,m,mid in clips:
    if not os.path.exists(fp): continue
    ev=run_clip(fp,m,mid); log.append(ev)
    sym='[ANOMAL]' if ev['pred']=='ANOMALOUS' else '[NORMAL]'
    print(f"\n  {sym} [{ev['ts']}] {m.upper()}/{mid}")
    print(f"    File:    {ev['file']}")
    print(f"    Pred:    {ev['pred']} (conf={ev['conf']*100:.1f}%)")
    print(f"    Loc:     {ev['loc']}")
    print(f"    Action:  {ev['action']}")
    print(f"    Infer:   {ev['ms']:.1f} ms")

na=sum(1 for e in log if e['pred']=='ANOMALOUS')
print(f"\n  SUMMARY: {len(log)} clips | {na} anomalies ({na/len(log)*100:.0f}%)")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FINAL SUMMARY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print("\n" + "="*65)
print("  FINAL RESULTS - URA521 AI for Robotics | TIET 2026")
print("  Dataset: MIMII Fan + Pump @ 6 dB SNR")
print("="*65)
print(f"{'Model':<25} {'Accuracy':>10} {'F1':>8} {'AUC':>8} {'ms/clip':>9}")
print("-"*65)
for nm,(r,ms) in [('MFCC + SVM',(svm_r,ms_svm)),('MFCC + Random Forest',(rf_r,ms_rf)),('CNN (Log-Mel)',(cnn_r,ms_cnn))]:
    print(f"{nm:<25} {r['acc']*100:>9.2f}% {r['f1']:>8.4f} {r['auc']:>8.4f} {ms:>9.1f}")
print("="*65)
best=max([svm_r,rf_r,cnn_r],key=lambda r:r['auc'])
print(f"  Best by AUC-ROC: {best['name']}")
print("="*65)

out=dict(project='Cross-Domain Acoustic Fault Detection',course='URA521 TIET 2026',
         MFCC_SVM=dict(acc=round(svm_r['acc']*100,2),f1=round(svm_r['f1'],4),auc=round(svm_r['auc'],4),ms=round(ms_svm,2)),
         MFCC_RF=dict(acc=round(rf_r['acc']*100,2),f1=round(rf_r['f1'],4),auc=round(rf_r['auc'],4),ms=round(ms_rf,2)),
         CNN=dict(acc=round(cnn_r['acc']*100,2),f1=round(cnn_r['f1'],4),auc=round(cnn_r['auc'],4),ms=round(ms_cnn,2),params=np_,epochs=C['epochs']))
with open(os.path.join(RESULTS_DIR,'results_summary.json'),'w') as f: json.dump(out,f,indent=2)

print(f"\n  All outputs saved to: {RESULTS_DIR}")
print("  Files: 01-07 PNG plots + results_summary.json + best_model.pt")
print("\n  PROJECT COMPLETE!")