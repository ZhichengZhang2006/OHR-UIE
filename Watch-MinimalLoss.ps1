$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$Host.UI.RawUI.WindowTitle = 'OHR-Small 自适应损失实验'
$previous = ''
while ($true) {
    try {
        $state = Get-Content -LiteralPath 'reports/loss_minimal/status.json' -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        $lines = @('OHR-Small 自适应损失实验', "已完成 $(@($state.completed).Count)/$($state.count) 组    当前 $($state.dataset) $($state.arm)", '')
        foreach ($dataset in @('UIEB','EUVP-d')) {
            $lines += $dataset
            foreach ($arm in @('R0_original','R1_pixel','R2_fixed_two','R3_adaptive_two')) {
                $root = "runs/loss_minimal/$dataset/$arm"
                $history = Join-Path $root 'history.csv'
                $groupState = '等待'
                if ($state.completed -contains "$dataset/$arm") { $groupState = '完成' }
                elseif ($state.dataset -eq $dataset -and $state.arm -eq $arm) { $groupState = $state.stage }
                $last = $null
                if (Test-Path -LiteralPath $history) {
                    $last = Import-Csv -LiteralPath $history | Select-Object -Last 1 
                }
                if ($last) {
                    $lines += ('  {0,-20} {1,2}/{2} 轮  验证 PSNR {3,8:F3} dB   {4}' -f $arm,$last.epoch,$state.epochs,[double]$last.val_psnr_db,$groupState)
                } else {
                    $lines += ('  {0,-20} {1}' -f $arm,$groupState)
                }
            }
            $lines += ''
        }
        if ($state.stage -eq 'training') {
            $log = "runs/loss_minimal/$($state.dataset)/$($state.arm)/train.log"
            if (Test-Path -LiteralPath $log) {
                $lines += @(Get-Content -LiteralPath $log -Tail 6 -Encoding UTF8 | Where-Object { $_ -match '^Epoch ' } | Select-Object -Last 3)
            }
        } elseif ($state.stage -eq 'complete') {
            $lines += '全部完成。报告位于 reports/loss_minimal/REPORT.md。'
        } elseif ($state.stage -eq 'failed') {
            $lines += '队列中断。请查看 reports/loss_minimal/runner_stderr.log。'
            $lines += @(Get-Content -LiteralPath 'reports/loss_minimal/runner_stderr.log' -Tail 4 -Encoding UTF8 -ErrorAction SilentlyContinue)
        }
        $lines += '', '关闭此窗口只退出进度显示。'
        $frame = $lines -join [Environment]::NewLine
        if ($frame -ne $previous) {
            Clear-Host
            Write-Host $frame
            Write-Host ('更新于 {0:HH:mm:ss}' -f (Get-Date))
            $previous = $frame
        }
    } catch {
        if ($previous -ne 'waiting') {
            Write-Host '正在等待训练状态文件。'
            $previous = 'waiting'
        }
    }
    Start-Sleep -Seconds 3
}

