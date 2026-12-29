using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

public sealed class AllPairReplay
{
    private const double Capital = 5000000;
    private const int Slots = 10;
    private static readonly string[] Periods = {"all","2017-2021","2022-2023","2024-2025","2026"};
    private int days, width, first, words;
    private int[] year, nextMonth;
    private double[] index, indexClose, adjusted, open, adjustedClose;
    private float[] close, liquidity;
    private byte[] hard;
    private Strategy[] strategies;

    private sealed class Candidates
    {
        public int[] Codes, Exits;
        public ulong[] Known, Selected;
        public bool Contains(int j, bool selected)
        {
            ulong[] mask = selected ? Selected : Known;
            return (mask[j >> 6] & (1UL << (j & 63))) != 0;
        }
    }

    private sealed class Strategy
    {
        public string Id;
        public bool Monthly, SameDayClose;
        public Candidates[] Days;
    }

    private struct Position
    {
        public int Code, Due;
        public double Cost, At, IndexAt, Mark;
        public bool Frozen;
    }

    private struct Order
    {
        public int Code, Due, Quantity;
        public double Limit;
    }

    private struct Mark
    {
        public double Nav, IndexPnl, Exposure;
        public int Fills, Held, Reserved, Gaps, Missing, NoLot, Frozen;
    }

    private sealed class Run
    {
        public Mark[] Marks;
        public int[][] Holdings;
    }

    private sealed class Window
    {
        public double Pnl, Excess, Return, Drawdown, Exposure, IndexPnl;
        public int Fills, Reservations, Limits, Missing, NoLot, FrozenEnd, HoldingEnd;
    }

    private sealed class Overlap
    {
        public long Shared, Union, HeldShared, HeldUnion, LeftSignals, RightSignals;
        public int Opportunities, SharedDays, HeldSharedDays;
    }

    private static T[] Read<T>(BinaryReader reader, int count, int bytes) where T : struct
    {
        byte[] raw = reader.ReadBytes(checked(count * bytes));
        if (raw.Length != count*bytes) throw new EndOfStreamException();
        var vals = new T[count];
        Buffer.BlockCopy(raw, 0, vals, 0, raw.Length);
        return vals;
    }

    private void Load(string path)
    {
        using (var reader = new BinaryReader(File.OpenRead(path)))
        {
            days = reader.ReadInt32();
            width = reader.ReadInt32();
            first = reader.ReadInt32();
            words = (width + 63) / 64;
            year = Read<int>(reader, days, 4);
            nextMonth = Read<int>(reader, days, 4);
            index = Read<double>(reader, days, 8);
            indexClose = Read<double>(reader, days, 8);
            adjusted = Read<double>(reader, days*width, 8);
            open = Read<double>(reader, days*width, 8);
            close = Read<float>(reader, days*width, 4);
            adjustedClose = Read<double>(reader, days*width, 8);
            liquidity = Read<float>(reader, days*width, 4);
            hard = Read<byte>(reader, days*width, 1);
            strategies = new Strategy[reader.ReadInt32()];
            for (int s = 0; s < strategies.Length; s++)
            {
                string id = Encoding.ASCII.GetString(reader.ReadBytes(reader.ReadInt32()));
                var spec = new Strategy {
                    Id=id, Monthly=reader.ReadInt32()==1, SameDayClose=reader.ReadInt32()==1, Days=new Candidates[days]};
                for (int a = 0; a < days; a++)
                {
                    int count = reader.ReadInt32();
                    if (count < 0) continue;
                    var choices = new Candidates {
                        Codes=Read<int>(reader,count,4), Exits=Read<int>(reader,count,4),
                        Known=Read<ulong>(reader,words,8), Selected=new ulong[words]
                    };
                    foreach (int j in choices.Codes) choices.Selected[j>>6] |= 1UL << (j&63);
                    spec.Days[a] = choices;
                }
                strategies[s] = spec;
            }
            if (reader.BaseStream.Position != reader.BaseStream.Length) throw new InvalidDataException("Trailing signal bytes.");
        }
    }

    private Run Replay(Strategy left, Strategy right=null, string method="native")
    {
        bool aligned = method != "native" && method != "parallel";
        bool simultaneous = method == "parallel";
        bool intersection = method == "intersection";
        bool flip = method == "right";
        var run = new Run {Marks=new Mark[days], Holdings=new int[days][]};
        var positions = new Position[Slots];
        var orders = new Order[Slots];
        var seen = new int[width];
        int held = 0;
        double cash = Capital, nav = Capital, closedIndexPnl = 0;
        for (int a=first; a<days; a++)
        {
            var meter = new Mark();
            int today = a*width, yesterday = today-width;
            var l = left.Days[a];
            var r = right == null ? null : right.Days[a];
            int nl = l == null ? 0 : l.Codes.Length;
            int nr = r == null ? 0 : r.Codes.Length;
            double budget = Math.Min(Capital,nav)/Slots, reserved = cash;
            int placed=0, free=Slots-held;
            if (aligned && (l==null || r==null)) nl = nr = 0;
            for (int rank=0; placed<free && rank<Math.Max(nl,nr); rank++)
            {
                if (simultaneous)
                {
                    bool hasL=rank<nl, hasR=rank<nr;
                    if (hasL && hasR)
                    {
                        int j=l.Codes[rank], k=r.Codes[rank];
                        float lj=liquidity[yesterday+j], lk=liquidity[yesterday+k];
                        if (!float.IsFinite(lj)) lj=float.NegativeInfinity;
                        if (!float.IsFinite(lk)) lk=float.NegativeInfinity;
                        bool leftFirst=lj>lk || (lj==lk && j<=k);
                        Reserve(leftFirst ? l : r,rank,-1);
                        if (placed<free) Reserve(leftFirst ? r : l,rank,-1);
                    }
                    else Reserve(hasL ? l : r,rank,-1);
                }
                else if (!aligned)
                {
                    Reserve(l,rank,-1);
                }
                else
                {
                    var selected = flip ? r : l;
                    var other = flip ? l : r;
                    if (rank>=selected.Codes.Length) break;
                    int j=selected.Codes[rank];
                    if (!other.Contains(j,intersection)) continue;
                    int target = left.Monthly && right.Monthly ? nextMonth[a]
                               : left.SameDayClose && right.SameDayClose ? ~a : a+5;
                    Reserve(selected,rank,target,true);
                }
            }
            void Reserve(Candidates source, int rank, int alignedExit, bool replaceExit=false)
            {
                int j=source.Codes[rank];
                if (seen[j]==a) return;
                seen[j]=a;
                for (int p=0; p<held; p++) if (positions[p].Code==j) return;
                double limit=(double)close[yesterday+j]*1.03;
                if (!double.IsFinite(limit) || limit<=0) { meter.Missing++; return; }
                int qty=checked((int)Math.Floor(Math.Min(budget,reserved)/(limit*100)))*100;
                if (qty<100) { meter.NoLot++; return; }
                reserved-=qty*limit;
                orders[placed++]=new Order{Code=j,Due=replaceExit ? alignedExit : source.Exits[rank],Quantity=qty,Limit=limit};
            }

            for (int p=held-1;p>=0;p--)
            {
                ref Position pos=ref positions[p];
                double px=adjusted[today+pos.Code];
                pos.Frozen |= hard[today+pos.Code]!=0;
                if (!pos.Frozen && double.IsFinite(px))
                {
                    pos.Mark=px;
                    if (a>=pos.Due)
                    {
                        cash+=pos.Cost*px/pos.At;
                        closedIndexPnl+=pos.Cost*(index[a]/pos.IndexAt-1);
                        positions[p]=positions[--held];
                    }
                }
            }
            meter.Reserved=placed;
            for (int k=0;k<placed;k++)
            {
                var order=orders[k];
                double actual=open[today+order.Code];
                if (!double.IsFinite(actual)) { meter.Missing++; continue; }
                if (actual>order.Limit) { meter.Gaps++; continue; }
                double cost=actual*order.Quantity, px=adjusted[today+order.Code];
                positions[held++]=new Position{
                    Code=order.Code,Due=order.Due,Cost=cost,At=px,Mark=px,IndexAt=index[a]};
                cash-=cost;
                meter.Fills++;
            }
            double stock=0, openIndexPnl=0;
            var holding=new int[held];
            for (int p=0;p<held;p++)
            {
                var pos=positions[p];
                stock+=pos.Cost*pos.Mark/pos.At;
                openIndexPnl+=pos.Cost*(index[a]/pos.IndexAt-1);
                holding[p]=pos.Code;
                if (pos.Frozen) meter.Frozen++;
            }
            double openNav = cash+stock;
            double exposure = stock/openNav;
            double closingAdjustment=0, indexAdjustment=0;
            double indexPnlAtOpen=closedIndexPnl+openIndexPnl;
            for (int p=held-1;p>=0;p--)
            {
                ref Position pos=ref positions[p];
                if (pos.Due!=~a) continue;
                double end=adjustedClose[today+pos.Code];
                if (!double.IsFinite(end))
                {
                    meter.Missing++;
                    pos.Due=a+1;
                    continue;
                }
                double exitValue=pos.Cost*end/pos.At;
                double exitIndex=pos.Cost*(indexClose[a]/pos.IndexAt-1);
                closingAdjustment+=exitValue-pos.Cost*pos.Mark/pos.At;
                indexAdjustment+=exitIndex-pos.Cost*(index[a]/pos.IndexAt-1);
                cash+=exitValue;
                closedIndexPnl+=exitIndex;
                positions[p]=positions[--held];
            }
            if (cash < -1e-7 || held>Slots) throw new InvalidOperationException("Cash or slot invariant.");
            nav=openNav+closingAdjustment;
            meter.Nav=nav;
            meter.IndexPnl=indexPnlAtOpen+indexAdjustment;
            meter.Held=held;
            meter.Exposure=exposure;
            Array.Sort(holding);
            run.Marks[a]=meter;
            run.Holdings[a]=holding;
        }
        return run;
    }

    private int Period(int day)
    {
        int y=year[day];
        if (y<=2021) return 1;
        if (y<=2023) return 2;
        if (y<=2025) return 3;
        return 4;
    }

    private Window[] Summarize(Run run)
    {
        var windows=new Window[5];
        for (int q=0;q<5;q++)
        {
            int a=first, b=days-1;
            if (q!=0)
            {
                while (Period(a)!=q) a++;
                while (Period(b)!=q) b--;
            }
            double initial=a==first ? Capital : run.Marks[a-1].Nav;
            double initialIndex=a==first ? 0 : run.Marks[a-1].IndexPnl;
            double peak=initial;
            var w=new Window();
            for (int i=a;i<=b;i++)
            {
                var row=run.Marks[i];
                peak=Math.Max(peak,row.Nav);
                w.Drawdown=Math.Min(w.Drawdown,row.Nav/peak-1);
                w.Exposure+=row.Exposure;
                w.Fills+=row.Fills;
                w.Reservations+=row.Reserved;
                w.Limits+=row.Gaps;
                w.Missing+=row.Missing;
                w.NoLot+=row.NoLot;
            }
            w.Pnl=run.Marks[b].Nav-initial;
            w.IndexPnl=run.Marks[b].IndexPnl-initialIndex;
            w.Excess=100*(w.Pnl-w.IndexPnl)/initial;
            w.Return=100*w.Pnl/initial;
            w.Drawdown*=100;
            w.Exposure*=100.0/(b-a+1);
            w.FrozenEnd=run.Marks[b].Frozen;
            w.HoldingEnd=run.Marks[b].Held;
            windows[q]=w;
        }
        return windows;
    }

    private Overlap[] MeasureOverlap(Strategy l, Strategy r, Run left, Run right, bool aligned)
    {
        var overlaps=Enumerable.Range(0,5).Select(_=>new Overlap()).ToArray();
        for (int a=first;a<days;a++)
        {
            var x=l.Days[a];
            var y=r.Days[a];
            long shared=0, union=0, lcount=0, rcount=0, evaluable=0;
            if (!aligned || (x!=null && y!=null))
                for (int w=0;w<words;w++)
                {
                    ulong mask=aligned ? (x.Known[w] & y.Known[w]) : ulong.MaxValue;
                    ulong bx=(x==null ? 0UL : x.Selected[w]) & mask;
                    ulong by=(y==null ? 0UL : y.Selected[w]) & mask;
                    if (x!=null && y!=null) evaluable += BitOperations.PopCount(x.Known[w]&y.Known[w]);
                    shared+=BitOperations.PopCount(bx&by);
                    union+=BitOperations.PopCount(bx|by);
                    lcount+=BitOperations.PopCount(bx);
                    rcount+=BitOperations.PopCount(by);
                }
            var pickL=left.Holdings[a];
            var pickR=right.Holdings[a];
            int i=0,j=0, common=0;
            while (i<pickL.Length && j<pickR.Length)
            {
                int xj=pickL[i], yj=pickR[j];
                if (xj==yj) common++;
                if (xj<=yj) i++;
                if (yj<=xj) j++;
            }
            Add(overlaps[0]);
            Add(overlaps[Period(a)]);
            void Add(Overlap row)
            {
                row.Shared+=shared;
                row.Union+=union;
                row.LeftSignals+=lcount;
                row.RightSignals+=rcount;
                row.HeldShared+=common;
                row.HeldUnion+=pickL.Length+pickR.Length-common;
                if (evaluable>0) row.Opportunities++;
                if (shared>0) row.SharedDays++;
                if (common>0) row.HeldSharedDays++;
            }
        }
        return overlaps;
    }

    private static string Num(double value) { return value.ToString("G12",CultureInfo.InvariantCulture); }
    private static string Jaccard(long common,long union) { return union==0 ? "" : Num((double)common/union); }

    private static readonly string[] MetricNames={"pnl_yen","matched_topix_pnl_yen","excess_yen","return_pct","excess_pp","max_drawdown_pct",
                "exposure_pct","buy_fills","reservations","limit_rejects","missing_prices","cash_lot_skips","holdings_end","frozen_end"};

    private static string Metrics(Window m)
    {
        return string.Join(",",Num(m.Pnl),Num(m.IndexPnl),Num(m.Pnl-m.IndexPnl),Num(m.Return),Num(m.Excess),Num(m.Drawdown),
                           Num(m.Exposure),m.Fills,m.Reservations,m.Limits,m.Missing,m.NoLot,m.HoldingEnd,m.FrozenEnd);
    }

    private string Pair(int i,int j,Run[] singles,Window[][] singleMetrics)
    {
        Strategy left=strategies[i],right=strategies[j];
        var result=new StringBuilder();
        var parallelOverlap=MeasureOverlap(left,right,singles[i],singles[j],false);
        Append("parallel",Summarize(Replay(left,right,"parallel")),singleMetrics[i],singleMetrics[j],parallelOverlap);
        var leftAligned=Replay(left,right,"left");
        var rightAligned=Replay(left,right,"right");
        var alignedOverlap=MeasureOverlap(left,right,leftAligned,rightAligned,true);
        Window[] aligned=alignedOverlap[0].Opportunities>0 ? Summarize(Replay(left,right,"intersection")) : null;
        Append("intersection",aligned,Summarize(leftAligned),Summarize(rightAligned),alignedOverlap);
        return result.ToString();

        void Append(string mode,Window[] combined,Window[] x,Window[] y,Overlap[] overlap)
        {
            for (int q=0;q<5;q++)
            {
                var ov=overlap[q];
                var z=combined==null ? null : combined[q];
                string status;
                if (mode=="intersection" && ov.Opportunities==0) status="not_applicable_no_common_opportunity";
                else if (z.Fills>0) status="filled";
                else if ((mode=="intersection" ? ov.Shared : ov.Union)==0)
                    status="zero_no_candidate";
                else if (z.Reservations==0) status="zero_no_feasible_reservation";
                else status="zero_open_or_price_limit";
                bool comparable=z!=null && status!="not_applicable_no_common_opportunity";
                double returnDelta=comparable ? z.Return-Math.Max(x[q].Return,y[q].Return) : 0;
                double drawdownDelta=comparable ? z.Drawdown-Math.Max(x[q].Drawdown,y[q].Drawdown) : 0;
                result.Append(string.Join(",",left.Id,right.Id,mode,Periods[q],status,
                    ov.Opportunities,ov.LeftSignals,ov.RightSignals,ov.Shared,ov.Union,ov.SharedDays,Jaccard(ov.Shared,ov.Union),
                    ov.HeldShared,ov.HeldUnion,ov.HeldSharedDays,Jaccard(ov.HeldShared,ov.HeldUnion))).Append(",");
                result.Append(comparable ? Metrics(z) : new string(',',MetricNames.Length-1)).Append(",");
                result.Append(Metrics(x[q])).Append(",").Append(Metrics(y[q])).Append(",");
                bool hasTrade=comparable && z.Fills>0;
                result.Append(string.Join(",",comparable ? Num(returnDelta) : "",comparable ? Num(drawdownDelta) : "",
                    hasTrade && returnDelta>1e-9 ? 1 : 0,hasTrade && returnDelta>=-2 && drawdownDelta>1e-9 ? 1 : 0)).Append("\n");
            }
        }
    }

    public static void Execute(string input,string output,int threads)
    {
        var engine=new AllPairReplay();
        engine.Load(input);
        int n=engine.strategies.Length;
        var singles=engine.strategies.Select(s=>engine.Replay(s)).ToArray();
        var stats=singles.Select(s=>engine.Summarize(s)).ToArray();
        var utf8=new UTF8Encoding(true);
        using (var writer=new StreamWriter(Path.Combine(output,"standalone.csv"),false,utf8))
        {
            writer.WriteLine("strategy,period,"+string.Join(",",MetricNames));
            for (int s=0;s<n;s++)
                for (int q=0;q<5;q++)
                    writer.WriteLine(engine.strategies[s].Id+","+Periods[q]+","+Metrics(stats[s][q]));
        }
        var pairs=new List<(int,int)>();
        for (int i=0;i<n;i++)
            for (int j=i+1;j<n;j++)
                pairs.Add((i,j));
        using (var writer=new StreamWriter(Path.Combine(output,"pair-results.csv"),false,utf8))
        {
            writer.WriteLine("left,right,mode,period,status,common_opportunity_days,left_signal_stock_days,right_signal_stock_days,"+
                "shared_signal_stock_days,union_signal_stock_days,shared_signal_days,signal_jaccard,shared_holding_stock_days,"+
                "union_holding_stock_days,shared_holding_days,holding_jaccard," +
                string.Join(",",MetricNames.Concat(MetricNames.Select(x=>"left_"+x)).Concat(MetricNames.Select(x=>"right_"+x)))+
                ",return_vs_best_pp,dd_improvement_vs_best_pp,improved_return,kept_return_improved_dd");
            const int batch=64;
            for (int start=0;start<pairs.Count;start+=batch)
            {
                var rows=new string[Math.Min(batch,pairs.Count-start)];
                Parallel.For(0,rows.Length,new ParallelOptions{MaxDegreeOfParallelism=threads},k=>{
                    var (i,j)=pairs[start+k];
                    rows[k]=engine.Pair(i,j,singles,stats);
                });
                foreach (string row in rows) writer.Write(row);
                writer.Flush();
                Console.WriteLine($"{Math.Min(start+batch,pairs.Count)}/{pairs.Count} pairs");
            }
        }
    }
}
