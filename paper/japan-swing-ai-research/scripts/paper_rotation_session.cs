    // Only adapt the research engine's arrays and capture its own phase decisions.
    private bool preview;
    private double openCash;
    private int openCount;
    private List<object> ordered = new List<object>(), sales = new List<object>();
    private void ObserveOrders(Book book, bool atClose) {
        for(int i=0;i<book.OrderCount;i++) {
            Ticket t=book.Orders[i];
            ordered.Add(new {t.Code, t.Qty, t.Limit, atClose});
        }
    }

    private static double Number(System.Text.Json.JsonElement e,string key) =>
        e.TryGetProperty(key,out var x) && x.ValueKind==System.Text.Json.JsonValueKind.Number
            ? x.GetDouble() : double.NaN;

    private object PaperSession(System.Text.Json.JsonElement request) {
        var prices=request.GetProperty("quotes");
        width=prices.GetArrayLength(); days=3;first=1;
        open=new double[width*2];close=new float[width*2];adjusted=new double[width*2];
        adjustedClose=new double[width*2];hard=new byte[width*2];
        int j=0;
        foreach(var q in prices.EnumerateArray()) {
            close[j]=(float)Number(q,"previous");
            adjustedClose[j]=close[j];
            open[width+j]=Number(q,"open");
            close[width+j]=(float)Number(q,"close");
            adjusted[width+j]=Number(q,"adjusted_open");
            adjustedClose[width+j]=Number(q,"adjusted_close");
            hard[width+j]=(byte)q.GetProperty("hard").GetInt32();
            j++;
        }
        index=new double[]{1,Number(request,"topix_open")};
        indexClose=new double[]{1,Number(request,"topix_close")};
        var b=new Book(1){Cash=Number(request,"cash"),Nav=Number(request,"sizing_nav"),
            Previous=Number(request,"nav"),IndexReal=Number(request,"index_realized")};
        foreach(var p in request.GetProperty("positions").EnumerateArray()){
            b.Lots[b.Count++]=new Lot{Code=p.GetProperty("code").GetInt32(),Due=p.GetProperty("due").GetInt32(),
                Entry=p.GetProperty("entry").GetInt32(),Qty=p.GetProperty("shares").GetInt32(),
                Cost=Number(p,"cost"),At=Number(p,"at"),IndexAt=Number(p,"index_at"),Mark=Number(p,"mark"),
                Frozen=p.GetProperty("frozen").GetBoolean(),AtClose=p.GetProperty("at_close").GetBoolean()};
        }
        var queue=request.GetProperty("queue").EnumerateArray().Select(x=>new Ticket{
            Code=x[0].GetInt32(),Due=x[1].GetInt32()}).ToArray();
        preview=request.GetProperty("preview").GetBoolean();
        Session(b,request.GetProperty("variant").GetInt32(),1,queue,queue.Length,new int[width],
                null,"",false,Slots,Capital);
        if(preview)return new {ordered};
        var lots=b.Lots.Take(b.Count).Select(x=>new{x.Code,x.Due,x.Entry,x.Qty,x.Cost,x.At,x.IndexAt,x.Mark,x.Frozen,x.AtClose});
        return new {ordered,sales,lots,b.Cash,b.Nav,b.Previous,b.IndexReal,b.LastMatched,b.LastGross,b.LastEodGross,
                    b.DayBuy,b.DaySell,b.DaySlot,b.DayCash,b.DayLot,b.Reject,b.Unfunded,b.InvestDays,openCash,openCount};
    }

    public static string Paper(string json){
        using(var doc=System.Text.Json.JsonDocument.Parse(json)){
            return System.Text.Json.JsonSerializer.Serialize(doc.RootElement.EnumerateArray()
                .Select(r=>new AllPairReplay().PaperSession(r)).ToArray());
        }
    }
