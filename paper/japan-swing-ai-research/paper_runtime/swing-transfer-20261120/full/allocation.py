"""Apply the original two portfolio objectives with the swing account's available slots."""

import numpy as np

import account

BASE = account.pilot.intraday.base


class AllocationModel:
    def __init__(self, market):
        self.market = market
        self.prepared = {}
        for t in market.sessions:
            d = t-1
            ix = np.flatnonzero(market.eligible[d])
            b,x = market.b[d,ix],market.x[d,ix]
            c = b["c"]
            volume,value = np.minimum(b["v"],x["av"][:,0]),np.minimum(x["va"],x["av"][:,1])
            valid = (x["ids"][:,1]==11) & (volume>0) & (value>0) & np.isfinite(volume) & np.isfinite(value)
            past = market.intra[d-59:d+1,ix]
            valid &= np.isfinite(past).all(axis=0)
            ix = ix[valid]
            c,volume,value,past,b = c[valid],volume[valid],value[valid],past[:,valid],b[valid]
            ceilings = c*1.03
            original_upper = np.fromiter((BASE.upper(float(x)) for x in c),dtype=float)
            self.prepared[d] = (ix,market.codes[ix],c,volume,value,past,b,ceilings,
                                original_upper,market.liq[d,ix])


class GreedyRanks:
    def __init__(self, model, family, paired):
        self.model = model
        self.family = family
        self.paired = paired

    def get(self,t,default):
        return default

    def feed_hash(self,h):
        h.update(("frozen_greedy:"+self.family+":"+str(self.paired)).encode())

    def pre_open_queue(self,bars,available,budget,side_available,side_occupied,held,slots):
        prep = self.model.prepared.get(bars.session)
        if not prep:
            return ()
        _,codes,c,vol,value,past,rec,ceiling,original_upper,liq = prep
        if not len(c):
            return ()
        # The original score uses a fractional exposure for rank and then an
        # integer-size improvement check. The actual quantity uses trial limits.
        aggregate = np.zeros(past.shape[0])
        used = np.isin(codes,list(held))
        orders = []
        for side in ((1,-1) if self.paired else (1,)):
            target = budget[side]
            if target<=0:
                continue
            left = slots[side]-side_occupied[side]
            remaining = side_available[side]
            hist = side*past
            fractional = hist*(target/original_upper*c)
            favorable = hist.mean(axis=0)>0
            for _ in range(left):
                free = min(target,available,remaining)
                size = 100*np.floor(np.minimum(np.minimum(free/ceiling,vol*.01),value*.01/ceiling)/100)
                opt = BASE.objective
                before = opt(aggregate,self.family)
                score = opt(aggregate[:,None]+fractional,self.family)-before
                pnl = hist*(size*c)
                valid = (size>0)&favorable&~used&(score>1e-14)&(opt(aggregate[:,None]+pnl,self.family)>before+1e-14)
                choices = np.flatnonzero(valid)
                if not choices.size:
                    break
                priority = np.lexsort((codes[choices],-liq[choices],-score[choices]))
                j = choices[priority[0]]
                reserve = size[j]*ceiling[j]
                aggregate += pnl[:,j]
                available -= reserve
                remaining -= reserve
                used[j] = True
                orders.append((len(orders)+1,str(codes[j]),str(rec[j]["ep"]),float(rec[j]["v"]),side))
        return orders
