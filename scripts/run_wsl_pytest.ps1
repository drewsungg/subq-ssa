param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
)

$argStr = if ($PytestArgs.Count -gt 0) { $PytestArgs -join " " } else { "-v -s" }
wsl -d lumine -- bash -lc "cd /mnt/c/Users/Andrew/Developer/subq-ssa && ~/venvs/subq-ssa/bin/pytest $argStr"
exit $LASTEXITCODE
