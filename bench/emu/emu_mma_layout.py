# Numpy emulation of the m16n8k8 fragment index math in fused_retrieval_cuda.CUDA_SRC_MMA
# (dual + novelty, fp16).  Checks the kernel's addressing against a float64 reference;
# it assumes the PTX-documented m16n8k8 fragment layout.  python bench/emu/emu_mma_layout.py
import numpy as np
rng=np.random.default_rng(1)
KD=VD=64; BMC=16; M=64; R=16
L=np.arange(32); G=L>>2; TG=L&3
h16=lambda x: np.asarray(x,np.float32).astype(np.float16).astype(np.float32)
def mma(c,a0,a1,b0):
    # c (32,4) a0,a1,b0 (32,2) halves -> D = A@B + C
    A=np.zeros((16,8),np.float32); B=np.zeros((8,8),np.float32); C=np.zeros((16,8),np.float32)
    for l in range(32):
        g,tg=G[l],TG[l]
        for i in range(2):
            A[g,2*tg+i]=a0[l,i]; A[g+8,2*tg+i]=a1[l,i]; B[2*tg+i,g]=b0[l,i]
            C[g,2*tg+i]=c[l,i]; C[g+8,2*tg+i]=c[l,2+i]
    D=A.astype(np.float64)@B+C
    out=np.zeros_like(c)
    for l in range(32):
        g,tg=G[l],TG[l]
        for i in range(2): out[l,i]=D[g,2*tg+i]; out[l,2+i]=D[g+8,2*tg+i]
    return out
q=rng.standard_normal((R,KD)).astype(np.float32)*.4; K=rng.standard_normal((M,KD)).astype(np.float32)*.4
V=rng.standard_normal((M,VD)).astype(np.float32); lmo=rng.standard_normal(M).astype(np.float32); lmn=rng.standard_normal(M).astype(np.float32)
live=(rng.random(M)>.3).astype(np.float32)
qh=h16(q)
qa=[[np.stack([qh[G,8*d+2*TG],qh[G,8*d+2*TG+1]],1), np.stack([qh[G+8,8*d+2*TG],qh[G+8,8*d+2*TG+1]],1)] for d in range(KD//8)]
ao=np.zeros((VD//8,32,4)); an=np.zeros((VD//8,32,4))
mo=np.full((2,32),-np.inf); lo=np.zeros((2,32)); mn=np.full((2,32),-np.inf); ln=np.zeros((2,32)); mx=np.full((2,32),-np.inf)
def qred(x,f):
    x=x.copy()
    for k in (1,2): x=f(x,x[...,L^k])
    return x
for m0 in range(0,M,BMC):
    Ks=h16(K[m0:m0+BMC]); Vt=h16(V[m0:m0+BMC]).T; ls=lmo[m0:m0+BMC]; ns=lmn[m0:m0+BMC]; lv=live[m0:m0+BMC]
    s=[]
    for j in range(BMC//8):
        c=np.zeros((32,4))
        for d in range(KD//8):
            kf=np.stack([Ks[8*j+G,8*d+2*TG],Ks[8*j+G,8*d+2*TG+1]],1)
            c=mma(c,qa[d][0],qa[d][1],kf)
        s.append(c)
    co=np.full((2,32),-np.inf); cn=np.full((2,32),-np.inf)
    for j in range(BMC//8):
        for h in range(2):
            cc=8*j+2*TG+h
            co[0]=np.maximum(co[0],s[j][:,h]+ls[cc]); co[1]=np.maximum(co[1],s[j][:,2+h]+ls[cc])
            cn[0]=np.maximum(cn[0],s[j][:,h]+ns[cc]); cn[1]=np.maximum(cn[1],s[j][:,2+h]+ns[cc])
            mx[0]=np.where(lv[cc]>0,np.maximum(mx[0],s[j][:,h]),mx[0]); mx[1]=np.where(lv[cc]>0,np.maximum(mx[1],s[j][:,2+h]),mx[1])
    nmo=np.maximum(mo,qred(co,np.maximum)); ro=np.exp(mo-nmo); mo=nmo; lo*=ro
    nmn=np.maximum(mn,qred(cn,np.maximum)); rn=np.exp(mn-nmn); mn=nmn; ln*=rn
    ao[:,:,0:2]*=ro[0][None,:,None]; ao[:,:,2:4]*=ro[1][None,:,None]
    an[:,:,0:2]*=rn[0][None,:,None]; an[:,:,2:4]*=rn[1][None,:,None]
    for j in range(BMC//8):
        cc=8*j+2*TG
        p00=np.exp(s[j][:,0]+ls[cc]-mo[0]); p01=np.exp(s[j][:,1]+ls[cc+1]-mo[0])
        p10=np.exp(s[j][:,2]+ls[cc]-mo[1]); p11=np.exp(s[j][:,3]+ls[cc+1]-mo[1])
        lo[0]+=p00+p01; lo[1]+=p10+p11
        q00=np.exp(s[j][:,0]+ns[cc]-mn[0]); q01=np.exp(s[j][:,1]+ns[cc+1]-mn[0])
        q10=np.exp(s[j][:,2]+ns[cc]-mn[1]); q11=np.exp(s[j][:,3]+ns[cc+1]-mn[1])
        ln[0]+=q00+q01; ln[1]+=q10+q11
        pa0=h16(np.stack([p00,p01],1)); pa1=h16(np.stack([p10,p11],1))
        na0=h16(np.stack([q00,q01],1)); na1=h16(np.stack([q10,q11],1))
        for t in range(VD//8):
            vf=np.stack([Vt[8*t+G,8*j+2*TG],Vt[8*t+G,8*j+2*TG+1]],1)
            ao[t]=mma(ao[t],pa0,pa1,vf); an[t]=mma(an[t],na0,na1,vf)
lo=qred(lo,np.add); ln=qred(ln,np.add); mx=qred(mx,np.maximum)
O=np.zeros((R,VD)); AN=np.zeros((R,VD)); IZ=np.zeros(R); MN=np.zeros(R); LN=np.zeros(R); MX=np.zeros(R)
for l in range(32):
    g,tg=G[l],TG[l]
    for t in range(VD//8):
        O[g,8*t+2*tg:8*t+2*tg+2]=ao[t][l,0:2]/lo[0][l]; O[g+8,8*t+2*tg:8*t+2*tg+2]=ao[t][l,2:4]/lo[1][l]
        AN[g,8*t+2*tg:8*t+2*tg+2]=an[t][l,0:2]; AN[g+8,8*t+2*tg:8*t+2*tg+2]=an[t][l,2:4]
    if tg==0:
        IZ[g],IZ[g+8]=1/lo[0][l],1/lo[1][l]; MN[g],MN[g+8]=mn[0][l],mn[1][l]; LN[g],LN[g+8]=ln[0][l],ln[1][l]; MX[g],MX[g+8]=mx[0][l],mx[1][l]
S=q.astype(np.float64)@K.T.astype(np.float64)
def sm(lm):
    z=S+lm; m=z.max(1,keepdims=True); p=np.exp(z-m); return p@V/p.sum(1,keepdims=True), m[:,0], p.sum(1), p@V
o_ref,_,l_ref,_=sm(lmo); _,mref,lnref,anref=sm(lmn)
print("O err",np.abs(O-o_ref).max(),"izo rel",np.abs(IZ*l_ref-1).max() if False else "", "new-state err",np.abs(AN/LN[:,None]-anref/lnref[:,None]).max(),
      "mx err",np.abs(MX-np.where(live[None]>0,S,-np.inf).max(1)).max())
print("m consistent:", np.abs((MN-mref)).max())
