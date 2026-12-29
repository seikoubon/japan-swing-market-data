"""Additional causal technical panels built on the previous run's price conventions."""
import numpy as np
import pandas as pd

FIELDS = ("boll", "cash_ratio", "share_ratio", "ma25", "streak3", "cum3",
          "break20", "macd", "macd_delta", "atr", "vol252", "vol_ratio", "range_ratio",
          "contract", "candle", "gap", "peak", "adx", "adx_direction")


def moving(x, n, op, shift=0):
    frame = pd.DataFrame(x).shift(shift) if shift else pd.DataFrame(x)
    rolled = frame.rolling(n)
    return (rolled.std(ddof=0) if op=="std" else getattr(rolled,op)()).to_numpy()


def safe_ratio(x,y):
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=(y>0)&np.isfinite(y))


def smooth(sums, counts, value, n, alpha):
    active = np.isfinite(value)
    seeded = counts>=n
    new = np.where(seeded,sums+(value-sums)*alpha,sums+value)
    counts[:] = np.where(active,np.minimum(counts+1,n),0)
    sums[:] = np.where(active,np.where(~seeded & (counts==n),new/n,new),0.)
    return np.where(counts==n,sums,np.nan)


def recursive(close, high, low):
    length,width = close.shape
    out = {k:np.full_like(close,np.nan) for k in ("macd","macd_delta","atr","adx","adx_direction")}
    total = np.zeros((8,width))
    counts = np.zeros((8,width),dtype=np.int16)
    previous_hist = np.full(width,np.nan)
    for t in range(length):
        c,h,l = close[t],high[t],low[t]
        ema12 = smooth(total[0],counts[0],c,12,2/13)
        ema26 = smooth(total[1],counts[1],c,26,2/27)
        macd = ema12-ema26
        signal = smooth(total[2],counts[2],macd,9,2/10)
        hist = macd-signal
        out["macd_delta"][t] = hist
        out["macd"][t] = np.where(np.isfinite(hist)&np.isfinite(previous_hist),
                    (hist>0)&(previous_hist<=0),0) - np.where(
                    np.isfinite(hist)&np.isfinite(previous_hist),(hist<0)&(previous_hist>=0),0).astype(int)
        out["macd"][t,~(np.isfinite(hist)&np.isfinite(previous_hist))] = np.nan
        previous_hist = hist
        prior = close[t-1] if t else np.full(width,np.nan)
        tr = np.maximum(h-l,np.where(np.isfinite(prior),np.maximum(abs(h-prior),abs(l-prior)),0))
        atr = smooth(total[3],counts[3],tr,14,1/14)
        out["atr"][t] = safe_ratio(atr,c)
        up = h-high[t-1] if t else np.full(width,np.nan)
        down = low[t-1]-l if t else np.full(width,np.nan)
        good = np.isfinite(up)&np.isfinite(down)
        plus = smooth(total[4],counts[4],np.where(good,np.where((up>down)&(up>0),up,0),np.nan),14,1/14)
        minus = smooth(total[5],counts[5],np.where(good,np.where((down>up)&(down>0),down,0),np.nan),14,1/14)
        scaled_tr = smooth(total[6],counts[6],np.where(good,tr,np.nan),14,1/14)
        plus_di, minus_di = safe_ratio(plus,scaled_tr),safe_ratio(minus,scaled_tr)
        dx = safe_ratio(100*abs(plus_di-minus_di),plus_di+minus_di)
        dx[np.isfinite(plus_di)&np.isfinite(minus_di)&((plus_di+minus_di)==0)] = 0
        out["adx"][t] = smooth(total[7],counts[7],dx,14,1/14)
        out["adx_direction"][t] = np.sign(plus_di-minus_di)
    return out


def technical(db,codes,length):
    result = {k:np.full((length,len(codes)),np.nan,dtype=np.float32) for k in FIELDS}
    for start in range(0,len(codes),512):
        batch = codes[start:start+512]
        rows = db.execute("""
            SELECT p.Code,d.s,u.s IS NOT NULL AS member,p.O,p.H,p.L,p.C,p.Va,p.Vo,p.AdjFactor,
                   coalesce(p.ExRT,'')='3' AS rights
            FROM prices p JOIN sessions d ON d.d=p.Date LEFT JOIN universe u USING(Code,s)
            WHERE p.Code IN (SELECT unnest(?))
        """,[batch.tolist()]).fetchnumpy()
        ij = rows["s"],np.searchsorted(batch,rows["Code"])
        def dense(key,dtype=float,fill=np.nan):
            a = np.full((length,len(batch)),fill,dtype=dtype)
            arg = rows[key]
            a[ij] = arg.filled(fill) if np.ma.isMaskedArray(arg) else arg
            return a
        o,h,l,c,v,va,factor = [dense(k) for k in ("O","H","L","C","Vo","Va","AdjFactor")]
        rights = dense("rights",bool,False)
        member = dense("member",bool,False)
        basis = np.cumprod(np.where((factor>0)&~rights,factor,1),axis=0)
        valid = member & (c>0)&(o>0)&(v>0)&(l>0)&(h>=l)&(factor>0)&~rights
        o,h,l,c = [np.where(valid,a/basis,np.nan) for a in (o,h,l,c)]
        v,va = np.where(valid,v*basis,np.nan),np.where(valid&(va>0),va,np.nan)
        lag = pd.DataFrame(c).shift().to_numpy()
        r = safe_ratio(c,lag)-1
        nr = safe_ratio(h-l,lag)
        high20,low20 = moving(h,20,"max",1),moving(l,20,"min",1)
        upper = (c>high20).astype(float)
        lower = (c<low20).astype(float)
        prevvol = moving(r,252,"std")
        bull3 = moving(np.where(np.isfinite(r),r>0,np.nan),3,"sum")
        bear3 = moving(np.where(np.isfinite(r),r<0,np.nan),3,"sum")
        prior = moving(nr,20,"median",6)
        fields = dict(
            boll=safe_ratio(c-moving(c,20,"mean"),moving(c,20,"std")),
            cash_ratio=safe_ratio(va,moving(va,20,"median",1)),
            share_ratio=safe_ratio(v,moving(v,20,"median",1)),
            ma25=safe_ratio(c,moving(c,25,"mean"))-1,
            streak3=np.where(np.isfinite(bull3), (bull3==3).astype(int)-(bear3==3).astype(int),np.nan),
            cum3=np.where(np.isfinite(bull3),safe_ratio(c,pd.DataFrame(c).shift(3).to_numpy())-1,np.nan),
            break20=np.where(np.isfinite(high20)&np.isfinite(c),upper-lower,np.nan),
            vol252=prevvol,vol_ratio=safe_ratio(moving(r,20,"std"),prevvol),
            range_ratio=safe_ratio(nr,moving(nr,20,"median",1)),
            contract=safe_ratio(moving(nr,5,"median",1),prior),candle=np.sign(c-o),
            gap=safe_ratio(o,lag)-1,peak=safe_ratio(c,moving(h,60,"max"))-1)
        fields.update(recursive(c,h,l))
        for k,a in fields.items():
            result[k][:,start:start+len(batch)] = a
        print(f"additional technical {start+len(batch)}/{len(codes)}",flush=True)
    return result
