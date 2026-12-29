// Compiled inside the frozen AllPairReplay class; its binary reader and signal objects are reused.
    private struct Ticket { public int Code, Due, Qty; public double Limit; }
    private struct Lot { public int Code, Due, Entry, Qty; public double Cost, At, Mark, IndexAt; public bool Frozen, AtClose; }
    private sealed class Book {
        public double EndMatched;
        public double LastGross, LastEodGross, LastMatched;
        public readonly Lot[] Lots = new Lot[10];
        public readonly Ticket[] Orders = new Ticket[10];
        public int Count, Bought, Closed, Wins, AllCash, Frozen, SlotMiss, CashMiss, LotMiss, Reject, Unfunded;
        public double Cash=Capital, Nav=Capital, Previous=Capital, Peak=Capital, DD, IndexReal, GrossWin, GrossLoss, HoldDays;
        public double InvestDays, Exposure, CashDays, HeldDays, Notional, SumRet, SumSq, LastIndex, LegacyExposure, LegacyPeak=Capital, LegacyDD;
        public int[] Daily; public long[] Curve; public double DayBuy, DaySell;
        public int OrderCount, DaySlot, DayCash, DayLot;
        public Book(int n) { Curve=new long[n]; Daily=new int[10]; }
    }
    private static string F(double x) => x.ToString("R",CultureInfo.InvariantCulture);
    private sealed class Output {
        public StreamWriter Metrics, Daily, Trades, Miss;
        public BinaryWriter Series;
        public HashSet<string> Detail;
    }
    private sealed class Case { public Strategy[] Members; public string Key, Mode; public int ID; }
    private const int Variants=6;
    private static readonly string[] Ways={"A","B","S","C","D","T"};
    private int Queue(Case c,int day,Ticket[] queue,int[] seen,int[] counts,Candidates[] lists,int[] order) {
        int n=0,max=0;
        for(int k=0;k<c.Members.Length;k++) {
            lists[k]=c.Members[k].Days[day]; counts[k]=lists[k]?.Codes.Length??0; max=Math.Max(max,counts[k]);
        }
        if(c.Mode=="intersection") {
            if(lists[0]==null||lists[1]==null) return 0;
            int due=c.Members[0].Monthly && c.Members[1].Monthly?nextMonth[day]:
                c.Members[0].SameDayClose && c.Members[1].SameDayClose?~day:day+5;
            for(int i=0;i<counts[0];i++) {
                int j=lists[0].Codes[i]; if(lists[1].Contains(j,true)) queue[n++]=new Ticket{Code=j,Due=due};
            }
            return n;
        }
        if(c.Members.Length==1) {
            for(int i=0;i<counts[0];i++) queue[n++]=new Ticket{Code=lists[0].Codes[i],Due=lists[0].Exits[i]};
            return n;
        }
        int prev=(day-1)*width;
        for(int i=0;i<max;i++) {
            int available=0;
            for(int k=0;k<c.Members.Length;k++) {
                if(i>=counts[k])continue;
                int spot=available++,j=lists[k].Codes[i];
                while(spot>0) {
                    int other=order[spot-1],q=lists[other].Codes[i];
                    float x=liquidity[prev+j], y=liquidity[prev+q];
                    if(!float.IsFinite(x)) x=float.NegativeInfinity;
                    if(!float.IsFinite(y)) y=float.NegativeInfinity;
                    if(y>x || (x==y && q<=j)) break;
                    order[spot]=other;spot--;
                }
                order[spot]=k;
            }
            for(int h=0;h<available;h++) {
                var src=lists[order[h]];int j=src.Codes[i];
                if(seen[j]==day)continue;seen[j]=day;queue[n++]=new Ticket{Code=j,Due=src.Exits[i]};
            }
        }
        return n;
    }
    private void Session(Book b,int v,int day,Ticket[] queue,int count,int[] blocked,Output o,string tag,bool detail,int slots,double capital) {
        int today=day*width,prev=today-width,token=day*Variants+v+1;
        int due=0;double estimate=0,overnightGross=0,initialCash=b.Cash,budget=Math.Min(capital,b.Nav)/slots;
        b.DayBuy=b.DaySell=0;b.DayCash=b.DaySlot=b.DayLot=0;
        for(int p=0;p<b.Count;p++){
            var lot=b.Lots[p];blocked[lot.Code]=token;
            overnightGross+=lot.Cost;
            if(lot.Frozen || lot.Due>day)continue;
            double refPx=adjustedClose[prev+lot.Code];
            if(!double.IsFinite(refPx))continue;
            due++;estimate+=lot.Cost*refPx/lot.At;
        }
        void Plan(bool atClose,int free,double funds) {
            b.OrderCount=0;
            for(int i=0;i<count;i++){
                var t=queue[i];
                if(b.OrderCount>=free){
                    b.DaySlot+=count-i;
                    break;
                }
                if(blocked[t.Code]==token || (atClose && t.Due==~day))continue;
                t.Limit=(double)close[prev+t.Code]*1.03;
                if(!(t.Limit>0) || !double.IsFinite(t.Limit))continue;
                int qty=(int)Math.Floor(Math.Min(budget,funds)/(t.Limit*100))*100;
                if(qty<100){if(budget<t.Limit*100)b.DayLot++;else b.DayCash++;continue;}
                t.Qty=qty;funds-=qty*t.Limit;b.Orders[b.OrderCount++]=t;
                blocked[t.Code]=token;
            }
        }
        if(v!=3)Plan(false,slots-b.Count+((v==1||v==2)?due:0),initialCash+(v==1?estimate:0));
        void Sell(int p,double px,double ix,bool atClose) {
            var lot=b.Lots[p];double sale=lot.Cost*px/lot.At,pnl=sale-lot.Cost,matched=lot.Cost*(ix/lot.IndexAt-1);
            b.Cash+=sale;b.DaySell+=sale;b.IndexReal+=matched;b.Closed++;
            if(pnl>0){b.GrossWin+=pnl;b.Wins++;}else b.GrossLoss-=pnl;
            b.HoldDays+=day-lot.Entry;
            if(detail)o.Trades.WriteLine(string.Join(",",tag,lot.Code,lot.Entry,day,lot.AtClose?"C":"O",atClose?"C":"O",F(lot.Cost),F(sale),F(pnl),F(matched),lot.Qty));
            b.Lots[p]=b.Lots[--b.Count];
        }
        for(int p=b.Count-1;p>=0;p--){
            ref var lot=ref b.Lots[p];int k=today+lot.Code;
            lot.Frozen|=hard[k]!=0;
            if(lot.Frozen||!double.IsFinite(adjusted[k]))continue;
            lot.Mark=adjusted[k];if(day>=lot.Due)Sell(p,lot.Mark,index[day],false);
        }
        void Fill(bool atClose) {
            for(int i=0;i<b.OrderCount;i++){
                var t=b.Orders[i];int k=today+t.Code;
                double actual=atClose?close[k]:open[k],px=atClose?adjustedClose[k]:adjusted[k];
                if(!(actual>0) || !(px>0) || !double.IsFinite(actual) || !double.IsFinite(px) || actual>t.Limit){b.Reject++;continue;}
                double cost=t.Qty*actual;
                if(b.Count==slots || cost>b.Cash+1e-7){b.Unfunded++;continue;}
                b.Lots[b.Count++]=new Lot{Code=t.Code,Due=t.Due,Entry=day,Qty=t.Qty,Cost=cost,At=px,Mark=px,AtClose=atClose,IndexAt=atClose?indexClose[day]:index[day]};
                b.Bought++;b.Cash-=cost;b.DayBuy+=cost;
            }
        }
        if(v!=3 && v!=5)Fill(false);
        double gross=0,match=b.IndexReal;
        for(int p=0;p<b.Count;p++){var lot=b.Lots[p];gross+=lot.Cost*lot.Mark/lot.At;match+=lot.Cost*(index[day]/lot.IndexAt-1);}
        double openNav=b.Cash+gross;
        b.LegacyExposure+=gross/openNav;
        int beforeClose=b.Count;
        if(v==5)Fill(true);
        if(v==3 || (v==4 && b.DaySell>0)){
            Plan(true,slots-b.Count,b.Cash);Fill(true);
        }
        double adj=0,ixAdj=0;
        for(int p=beforeClose-1;p>=0;p--){
            var lot=b.Lots[p]; if(lot.Due!=~day)continue;
            double end=adjustedClose[today+lot.Code];
            if(!double.IsFinite(end)){b.Lots[p].Due=day+1;continue;}
            adj+=lot.Cost*end/lot.At-lot.Cost*lot.Mark/lot.At;
            ixAdj+=lot.Cost*(indexClose[day]/lot.IndexAt-1)-lot.Cost*(index[day]/lot.IndexAt-1);
            Sell(p,end,indexClose[day],true);
        }
        b.Nav=openNav+adj;b.LastIndex=match+ixAdj;
        b.LegacyPeak=Math.Max(b.LegacyPeak,b.Nav);b.LegacyDD=Math.Min(b.LegacyDD,b.Nav/b.LegacyPeak-1);
        double eodGross=0,matched=b.IndexReal;int frozen=0;
        for(int p=0;p<b.Count;p++){
            var t=b.Lots[p];double last=adjustedClose[today+t.Code];
            eodGross+=t.Cost*(t.Frozen||!double.IsFinite(last)?t.Mark:last)/t.At;
            matched+=t.Cost*(indexClose[day]/t.IndexAt-1);
            if(t.Frozen)frozen++;
            if(detail && day==days-1){
                double val=t.Cost*(t.Frozen||!double.IsFinite(last)?t.Mark:last)/t.At;
                o.Trades.WriteLine(string.Join(",",tag,t.Code,t.Entry,day,t.AtClose?"C":"O","OPEN",F(t.Cost),F(val),F(val-t.Cost),F(t.Cost*(indexClose[day]/t.IndexAt-1)),t.Qty));
            }
        }
        double eod=b.Cash+eodGross, ret=eod/b.Previous-1;
        b.LastGross=gross;b.LastEodGross=eodGross;b.LastMatched=matched;
        if(b.Cash<-.00001||!(eod>0)||b.Count>slots)throw new Exception("account invariant");
        b.Curve[day-first]=(long)Math.Round(eod*100);b.SumRet+=ret;b.SumSq+=ret*ret;b.Previous=eod;
        b.Peak=Math.Max(b.Peak,eod);b.DD=Math.Min(b.DD,eod/b.Peak-1);
        b.AllCash+=b.Count==0 && b.DayBuy==0 && b.DaySell==0?1:0;
        // One overnight and one intraday leg span a session. Keep the denominator positive for pure intraday books.
        b.InvestDays+=(overnightGross+gross)/2;b.Exposure+=eodGross/eod;b.CashDays+=b.Cash;b.HeldDays+=b.Count;
        b.Notional+=b.DayBuy+b.DaySell;b.Frozen=frozen;
        b.SlotMiss+=b.DaySlot;b.CashMiss+=b.DayCash;b.LotMiss+=b.DayLot;
        if(detail){
            o.Daily.WriteLine(string.Join(",",tag,day,F(eod),F(eod/b.Peak-1),F(b.Cash),b.Count,F(gross),F(matched),F(b.DayBuy),F(b.DaySell),frozen));
            if(b.DaySlot+b.DayCash+b.DayLot>0)o.Miss.WriteLine(string.Join(",",tag,day,b.DaySlot,b.DayCash,b.DayLot));
        }
        // Last EOD same-notional benchmark is distinct from the legacy opening-mark benchmark.
        if(day==days-1) b.EndMatched=matched;
    }

