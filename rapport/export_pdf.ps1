# Exporte le rapport Word en PDF (Word requis)
$f = Join-Path $PSScriptRoot "Rapport_Detection_Objets_Routiers"
$w = New-Object -ComObject Word.Application; $w.DisplayAlerts = 0
$d = $w.Documents.Open("$f.docx", $false, $true); $d.SaveAs2("$f.pdf", 17); $d.Close($false); $w.Quit()
