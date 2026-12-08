# Termal bekçi (sim_iklim_asinma.py için): GPU >= 85 C iki ölçüm üst üste ise yalnız simülasyon python işlemini durdurur.
# Kullanım: powershell -File termal_bekci_sim.ps1   (durdurmak için scripts\DUR_sim.txt oluştur)
param([string]$StopName = 'DUR_sim.txt')
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$log = Join-Path $dir 'termal_sim_log.csv'; $stop = Join-Path $dir $StopName
$LIMIT = 85; $hits = 0
if (-not (Test-Path $log)) { 'zaman,gpu_c,cpu_yuk' | Set-Content $log }
while (-not (Test-Path $stop)) {
  $t = (nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
  $cpu = [math]::Round((Get-Counter '\Processor Information(_Total)\% Processor Utility').CounterSamples[0].CookedValue)
  "$(Get-Date -Format HH:mm:ss),$t,$cpu" | Add-Content $log
  if ([int]$t -ge $LIMIT) { $hits++ } else { $hits = 0 }
  if ($hits -ge 2) {
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'sim_iklim_asinma|sim_tektonik_gezegen' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    "ALARM $(Get-Date -Format HH:mm:ss) gpu=$t C" | Set-Content (Join-Path $dir 'ALARM_sim.txt'); break
  }
  Start-Sleep -Seconds 5
}
