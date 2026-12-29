"""Causal shared indicators. Formula definitions are versioned with the cache."""
from collections import deque
from math import sqrt

STRATEGIES = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')
FORMULAS = {
    'S1': 'C/SMA25-1 <= -0.10 (tolerance 1e-12)',
    'S2': 'Wilder RSI14: previous <=30 and current >30; flat RSI=50',
    'S3': 'previous C < previous SMA20-2*population_std20; lower20 <= C <= upper20',
    'S4': 'previous SMA5 <= previous SMA25; current SMA5 > current SMA25',
    'S5': 'C > max(H of previous 20 consecutive sessions), excluding current H',
    'S6': 'SMA75(t)>SMA75(t-1), C(t-1)<=SMA25(t-1), C(t)>SMA25(t), C(t)>C(t-1)',
}


class Indicators:
    def __init__(self):
        self.closes = deque(maxlen=76)
        self.highs = deque(maxlen=20)
        self.gains, self.losses = [], []
        self.avg_gain = self.avg_loss = None
        self.previous = None

    def update(self, close, high, factor=1.0):
        if factor != 1:
            self.closes = deque((v * factor for v in self.closes), maxlen=76)
            self.highs = deque((v * factor for v in self.highs), maxlen=20)
            self.gains = [v * factor for v in self.gains]
            self.losses = [v * factor for v in self.losses]
            if self.avg_gain is not None:
                self.avg_gain *= factor
                self.avg_loss *= factor
            if self.previous:
                for k in ('close', 'ma5', 'ma25', 'ma75', 'lower', 'upper'):
                    if self.previous[k] is not None:
                        self.previous[k] *= factor
        previous_close = self.closes[-1] if self.closes else None
        if previous_close is not None:
            change = close - previous_close
            gain, loss = max(0, change), max(0, -change)
            if self.avg_gain is None:
                self.gains.append(gain)
                self.losses.append(loss)
                if len(self.gains) == 14:
                    self.avg_gain, self.avg_loss = sum(self.gains) / 14, sum(self.losses) / 14
            else:
                self.avg_gain = (self.avg_gain * 13 + gain) / 14
                self.avg_loss = (self.avg_loss * 13 + loss) / 14
        rsi = None
        if self.avg_gain is not None:
            total = self.avg_gain + self.avg_loss
            rsi = 100 * self.avg_gain / total if total else 50.0
        self.closes.append(close)
        values = list(self.closes)
        ma = {n: sum(values[-n:]) / n if len(values) >= n else None for n in (5, 20, 25, 75)}
        lower = upper = None
        if ma[20] is not None:
            sd = sqrt(sum((v - ma[20]) ** 2 for v in values[-20:]) / 20)
            lower, upper = ma[20] - 2 * sd, ma[20] + 2 * sd
        current = {'close': close, 'ma5': ma[5], 'ma25': ma[25], 'ma75': ma[75],
                   'lower': lower, 'upper': upper, 'rsi': rsi}
        signal = {s: False for s in STRATEGIES}
        deviation = close / ma[25] - 1 if ma[25] is not None else 0.0
        signal['S1'] = ma[25] is not None and deviation <= -.1 + 1e-12
        p = self.previous
        if p:
            signal['S2'] = p['rsi'] is not None and rsi is not None and p['rsi'] <= 30 < rsi
            signal['S3'] = p['lower'] is not None and lower is not None and (
                p['close'] < p['lower'] and lower <= close <= upper)
            signal['S4'] = p['ma25'] is not None and ma[25] is not None and (
                p['ma5'] <= p['ma25'] and ma[5] > ma[25])
            signal['S6'] = p['ma75'] is not None and ma[75] is not None and (
                ma[75] > p['ma75'] and p['close'] <= p['ma25'] and close > ma[25] and close > p['close'])
        signal['S5'] = len(self.highs) == 20 and close > max(self.highs)
        if high is not None and high > 0:
            self.highs.append(high)
        else:
            self.highs.clear()
        self.previous = current
        # Rank by the same SMA25 deviation for every strategy; only the signal differs.
        return signal, deviation, current
