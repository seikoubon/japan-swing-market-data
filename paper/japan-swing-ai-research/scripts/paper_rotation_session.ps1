# Run the research Session verbatim, adding observations at its phase boundaries.
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
[Console]::InputEncoding=[Text.UTF8Encoding]::new($false)
$inputData=[Console]::In.ReadToEnd() | ConvertFrom-Json -AsHashtable
function Insert-Hook($body,$anchor,$replacement) {
    if ($body.Split(@($anchor),[StringSplitOptions]::None).Length -ne 2) {throw "Research session hook mismatch"}
    $body.Replace($anchor,$replacement)
}
$base=$inputData.base
$base=$base.Substring(0,$base.LastIndexOf('}'))
$session=$inputData.session
$anchor='        void Sell(int p'
$session=Insert-Hook $session $anchor ("        ObserveOrders(b,false); if(preview) return;`n"+$anchor)
$anchor='            b.Lots[p]=b.Lots[--b.Count];'
$session=Insert-Hook $session $anchor ("            sales.Add(new { lot.Code, sale, pnl, matched });`n"+$anchor)
$anchor='        double openNav=b.Cash+gross;'
$session=Insert-Hook $session $anchor ("        openCash=b.Cash; openCount=b.Count;`n"+$anchor)
$session=Insert-Hook $session 'Plan(true,slots-b.Count,b.Cash);Fill(true);' 'Plan(true,slots-b.Count,b.Cash);ObserveOrders(b,true);Fill(true);'
$source=$base+$session+(Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'paper_rotation_session.cs'))+'}'
Add-Type -TypeDefinition $source -ReferencedAssemblies (Get-ChildItem "$PSHOME/ref/*.dll").FullName -CompilerOptions '/optimize+', '/nowarn:0649'
[Console]::Write([AllPairReplay]::Paper($inputData.batch))

