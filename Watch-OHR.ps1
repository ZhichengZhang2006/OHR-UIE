$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Host.UI.RawUI.WindowTitle = 'OHR-Small 本机训练进度'
$names = @('UIEB','LSUI','UFO','EUVP-s','EUVP-d','U45','C60')
$lastFrame = ''
function Read-Status {
    $file = 'reports/status.json'
    if (Test-Path -LiteralPath $file) {
        Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}
while ($true) {
    try {
        $state = Read-Status
        if (-not $state) {
            Start-Sleep -Seconds 2
            continue
        }
        $lines = @('OHR-Small 本机实验', '窗口可随时关闭，训练会继续。Ctrl+C 只退出进度查看。', '')
        foreach ($name in $names) {
            $entry = $state.$name
            if (-not $entry) { continue }
            $detail = $entry.detail
            switch ($entry.phase) {
                'training' {
                    $run = $detail.run
                    $history = Join-Path $run 'history.csv'
                    $latest = @()
                    if (Test-Path -LiteralPath $history) {
                        $latest = @(Import-Csv -LiteralPath $history | Select-Object -Last 5)
                    }
                    $offset = 0
                    if ($detail.phase -ne 'initial') { $offset = [int]$detail.total_budget - 16 }
                    $epoch = $offset
                    if ($latest.Count) { $epoch += [int]$latest[-1].epoch }
                    $lines += ('{0,-8}  训练中   {1}/{2} 轮' -f $name,$epoch,$detail.total_budget)
                    if ($latest.Count) {
                        $row = $latest[-1]
                        $lines += ('          最新训练损失 {0:F5}    验证 PSNR {1:F3} dB' -f [double]$row.train_loss,[double]$row.val_psnr_db)
                        if ($latest.Count -ge 2) {
                            $timing = ($latest | ForEach-Object { [double]$_.train_seconds + [double]$_.val_seconds } | Measure-Object -Average).Average
                            $eta = [TimeSpan]::FromSeconds([Math]::Max(0, $timing * ([int]$detail.total_budget - $epoch)))
                            $lines += ('          约 {0:N0} 秒/轮    当前阶段剩余约 {1} 小时 {2} 分钟' -f $timing,[int][Math]::Floor($eta.TotalHours),$eta.Minutes)
                        }
                    }
                    $log = Join-Path $run 'train.log'
                    if (Test-Path -LiteralPath $log) {
                        $messages = Get-Content -LiteralPath $log -Tail 12 -Encoding UTF8
                        $lines += @($messages | Where-Object { $_ -match '^Epoch ' } | Select-Object -Last 3 | ForEach-Object { '          ' + $_ })
                    }
                }
                'evaluating' { $lines += ('{0,-8}  正在正式测试' -f $name) }
                'completed' {
                    $count = if ($null -ne $detail.test_count) { $detail.test_count } else { $detail.count }
                    $suffix = if ($null -ne $detail.epochs) { '，训练 {0} 轮' -f $detail.epochs } else { '' }
                    $lines += ('{0,-8}  已完成，测试 {1} 张{2}' -f $name,$count,$suffix)
                }
                'error' {
                    $lines += ('{0,-8}  出错，详见 reports/status.json' -f $name)
                    $lines += ('          ' + (($detail -split '\r?\n' | Select-Object -First 1) -join ''))
                }
                default { $lines += ('{0,-8}  等待中' -f $name) }
            }
        }
        if (Test-Path -LiteralPath 'reports/runner.json') {
            $runner = Get-Content -LiteralPath 'reports/runner.json' -Raw | ConvertFrom-Json
            if (-not (Get-Process -Id $runner.pid -ErrorAction SilentlyContinue)) {
                if ($state.suite.phase -eq 'completed') {
                    $lines += '', '全部正式测试完成。结果见 reports/RESULTS.md。'
                } elseif ($state.suite.phase -eq 'incomplete') {
                    $lines += '', '队列已退出，仍有测试未完成。详见 reports/status.json。'
                } else {
                    $lines += '', '训练进程未运行，以上为最后记录。详见 reports/runner_stderr.log。'
                }
            }
        }
        $frame = $lines -join [Environment]::NewLine
        if ($frame -ne $lastFrame) {
            Clear-Host
            Write-Host $frame
            Write-Host ''
            Write-Host ('最近刷新 {0:yyyy-MM-dd HH:mm:ss}' -f (Get-Date))
            $lastFrame = $frame
        }
    } catch {
        Write-Host ('暂无法读取进度，稍后重试。{0}' -f $_.Exception.Message) -ForegroundColor Yellow
    }
    Start-Sleep -Seconds 3
}

