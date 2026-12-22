# Starts Miyan's Lab Spectral Classifier Studio on Windows.
#
# Run by "Miyan's Lab Spectral Classifier Studio.cmd" in the program folder, and by the Start menu and Desktop
# shortcuts this script makes. Nothing has to be installed first: on the first start it downloads a private copy of
# Python (about 50 MB, checked against its published SHA-256) into
# %LOCALAPPDATA%\Miyan's Lab Spectral Classifier Studio, then hands over to launcher\launcher.py, which shows the
# loading screen in the browser, installs the analysis packages (first start only) and opens the app.
#
# Written for Windows PowerShell 5.1 (part of Windows 10 and 11); also runs in PowerShell 7.
# Keep this file ASCII: Windows PowerShell reads a file without a byte-order mark in the system code page.
#
# Environment (for testing): MSCS_DATA_DIR replaces the data folder; MSCS_NO_SHORTCUTS=1 makes no shortcuts.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$AppName = "Miyan's Lab Spectral Classifier Studio"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)          # the program folder
$Launcher = Join-Path $Root 'launcher\launcher.py'
$Icon = Join-Path $Root 'launcher\icon.ico'
$Data = $env:MSCS_DATA_DIR
if (-not $Data) { $Data = Join-Path $env:LOCALAPPDATA $AppName }
$Runtime = Join-Path $Data 'runtime'
$PyDir = Join-Path $Data 'python'
$Py = Join-Path $PyDir 'python.exe'
$Pyw = Join-Path $PyDir 'pythonw.exe'                                   # the same Python without a console window
$StarterLog = Join-Path $Runtime 'starter.log'

# The private Python: python-build-standalone release 20261124, CPython 3.13.18 (the macOS app uses the same build).
$PbsBase = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261124/'
$PythonBuilds = @{
    'AMD64' = @{
        File   = 'cpython-3.13.18%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz'
        Size   = 48600477
        Sha256 = '9c22438c8f107dc88505394a87a61aab3504d33d1ce4e22eb177381e5e9b244f'
    }
    'ARM64' = @{
        File   = 'cpython-3.13.18%2B20261124-aarch64-pc-windows-msvc-install_only.tar.gz'
        Size   = 45827063
        Sha256 = '2ade2f9c1b4fcb68dc0e54768ed94777516d7767fbff74e35bf04aaf40536b7a'
    }
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing


function Write-Log([string]$Text) {
    try {
        Add-Content -LiteralPath $StarterLog -Value ((Get-Date -Format 'yyyy-MM-dd HH:mm:ss ') + $Text) -Encoding UTF8
    } catch { }
}


function Show-Error([string]$Text) {
    [void][System.Windows.Forms.MessageBox]::Show($Text, $AppName, [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Error)
}


# Runs a program without a console window, keeping any window of ours responsive; returns its exit code.
function Invoke-Program([string]$Exe, [string]$Arguments, [string]$WorkDir) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = $Arguments
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    if ($WorkDir) { $psi.WorkingDirectory = $WorkDir }
    $p = [System.Diagnostics.Process]::Start($psi)
    while (-not $p.WaitForExit(100)) { [System.Windows.Forms.Application]::DoEvents() }
    return $p.ExitCode
}


function Test-Python([string]$Exe) {
    if (-not (Test-Path -LiteralPath $Exe)) { return $false }
    try {
        return ((Invoke-Program $Exe '-c "import sys, venv; sys.exit(sys.version_info < (3, 10))"' $null) -eq 0)
    } catch {
        return $false
    }
}


# The processor Windows itself runs on (not what this PowerShell may be emulating).
function Get-NativeArch {
    try {
        $key = 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment'
        $arch = (Get-ItemProperty -LiteralPath $key -Name PROCESSOR_ARCHITECTURE).PROCESSOR_ARCHITECTURE
        if ($arch) { return $arch.ToUpperInvariant() }
    } catch { }
    if ($env:PROCESSOR_ARCHITEW6432) { return $env:PROCESSOR_ARCHITEW6432.ToUpperInvariant() }
    return ([string]$env:PROCESSOR_ARCHITECTURE).ToUpperInvariant()
}


# A small window that says what the first start is doing (the browser loading screen comes after this).
function New-SetupWindow([string]$Text) {
    [System.Windows.Forms.Application]::EnableVisualStyles()
    $form = New-Object System.Windows.Forms.Form
    $form.Text = $AppName
    $form.ClientSize = New-Object System.Drawing.Size(460, 116)
    $form.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::FixedDialog
    $form.MaximizeBox = $false
    $form.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
    try { if (Test-Path -LiteralPath $Icon) { $form.Icon = New-Object System.Drawing.Icon($Icon) } } catch { }
    $label = New-Object System.Windows.Forms.Label
    $label.Location = New-Object System.Drawing.Point(16, 14)
    $label.Size = New-Object System.Drawing.Size(428, 50)
    $label.Text = $Text
    $bar = New-Object System.Windows.Forms.ProgressBar
    $bar.Location = New-Object System.Drawing.Point(16, 74)
    $bar.Size = New-Object System.Drawing.Size(428, 20)
    $bar.Minimum = 0
    $bar.Maximum = 100
    $form.Controls.Add($label)
    $form.Controls.Add($bar)
    $form.Show()
    $form.Activate()
    [System.Windows.Forms.Application]::DoEvents()
    return @{ Form = $form; Label = $label; Bar = $bar }
}


function Save-Download([string]$Url, [string]$Target, [long]$Size, $Window) {
    try {   # older Windows 10 builds do not offer TLS 1.2 to .NET by default; GitHub requires it
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch { }
    try {
        $client = New-Object System.Net.WebClient       # uses the system proxy settings, like the browser
        if ($client.Proxy) { $client.Proxy.Credentials = [System.Net.CredentialCache]::DefaultNetworkCredentials }
        $task = $client.DownloadFileTaskAsync($Url, $Target)
        while (-not $task.IsCompleted) {
            if (Test-Path -LiteralPath $Target) {
                $done = (Get-Item -LiteralPath $Target).Length
                $Window.Bar.Value = [int][Math]::Min(100, [Math]::Floor(100 * $done / $Size))
            }
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Milliseconds 150
        }
        if ($task.IsFaulted) { throw $task.Exception.GetBaseException() }
        $client.Dispose()
    } catch {
        Write-Log "download with .NET failed ($($_.Exception.Message)); trying curl.exe"
        $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
        if (-not (Test-Path -LiteralPath $curl)) { throw }
        $code = Invoke-Program $curl ('-fsSL --retry 3 -o "' + $Target + '" "' + $Url + '"') $null
        if ($code -ne 0) {
            throw "Could not download Python (curl exit code $code). Check that this PC is online, then try again."
        }
    }
    $Window.Bar.Value = 100
}


function Install-Python {
    $arch = Get-NativeArch
    $build = $PythonBuilds[$arch]
    if (-not $build) { throw "This app needs a 64-bit PC (Intel, AMD or ARM); this one reports '$arch'." }
    Write-Log "installing the private Python for $arch"
    $window = New-SetupWindow ("Setting up for first use (only this once)." + [Environment]::NewLine +
        "Downloading Python, about 50 MB...")
    try {
        $stage = Join-Path $Data 'python-download'
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        New-Item -ItemType Directory -Path $stage -Force | Out-Null
        $archive = Join-Path $stage 'python.tar.gz'
        Save-Download ($PbsBase + $build.File) $archive $build.Size $window

        $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $build.Sha256) {
            throw "The Python download was incomplete or changed on the way (its checksum does not match). Try again."
        }

        $window.Label.Text = "Setting up for first use (only this once)." + [Environment]::NewLine + "Unpacking Python..."
        [System.Windows.Forms.Application]::DoEvents()
        $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
        if (-not (Test-Path -LiteralPath $tar)) {
            throw "This copy of Windows has no tar.exe (Windows 10 version 1803 or newer has it). Please update Windows."
        }
        if (Test-Path -LiteralPath $PyDir) { Remove-Item -LiteralPath $PyDir -Recurse -Force }   # a broken earlier copy
        # The archive holds one folder, "python": unpack it in place (moving fresh files can clash with virus scans).
        # Relative names only, so tar.exe never sees the (possibly non-ASCII) user folder in its arguments.
        $code = Invoke-Program $tar '-xzf python-download\python.tar.gz' $Data
        if ($code -ne 0 -or -not (Test-Path -LiteralPath $Py)) { throw "Could not unpack Python (tar exit code $code)." }
        Remove-Item -LiteralPath $stage -Recurse -Force
        Write-Log 'private Python installed'
    } finally {
        $window.Form.Close()
        $window.Form.Dispose()
    }
}


function Set-Shortcut([string]$Path) {
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($Path)
    $link.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $link.Arguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $PSCommandPath + '"'
    $link.WorkingDirectory = $Root
    $link.IconLocation = $Icon + ',0'
    $link.WindowStyle = 7                                                  # minimized: no console flash
    $link.Description = 'Classify spectra: PCA, PLS-DA, feature selection and machine learning'
    $link.Save()
}


# Start menu shortcut: made, and kept pointing at this folder, on every start.
# Desktop shortcut: made on the first start only; if it is deleted it stays deleted (it is updated while it exists).
function Update-Shortcuts {
    $file = $AppName + '.lnk'
    Set-Shortcut (Join-Path ([Environment]::GetFolderPath('Programs')) $file)
    $desktop = Join-Path ([Environment]::GetFolderPath('Desktop')) $file
    $marker = Join-Path $Data 'desktop-shortcut-made.txt'
    if ((Test-Path -LiteralPath $desktop) -or -not (Test-Path -LiteralPath $marker)) {
        Set-Shortcut $desktop
        Set-Content -LiteralPath $marker -Value 'The Desktop shortcut was made once. If you delete it, it is not made again.'
    }
}


try {
    New-Item -ItemType Directory -Path $Runtime -Force | Out-Null
    Write-Log "starting; program folder: $Root"
    if (-not (Test-Path -LiteralPath $Launcher)) {
        throw ("The program folder is incomplete (launcher\launcher.py is missing)." + [Environment]::NewLine +
            "Extract the whole zip file (right-click it, Extract All...), then start the app from the extracted folder.")
    }

    if (-not (Test-Python $Py)) { Install-Python }
    if (-not (Test-Python $Py)) { throw "Python was installed but does not run on this PC." }

    if ($env:MSCS_NO_SHORTCUTS -ne '1') {
        try { Update-Shortcuts } catch { Write-Log "could not make the shortcuts: $($_.Exception.Message)" }
    }
    # Files from a downloaded zip carry a "came from the internet" mark that makes Windows warn on every start.
    foreach ($f in @((Join-Path $Root "$AppName.cmd"), $PSCommandPath)) {
        try { Unblock-File -LiteralPath $f } catch { }
    }

    # launcher.py takes over: loading screen in the browser, packages, analysis engine, then the app.
    # If the app is already running it just opens it again.
    Remove-Item -LiteralPath (Join-Path $Runtime 'launcher.crash.log') -Force -ErrorAction SilentlyContinue
    $proc = Start-Process -FilePath $Pyw -ArgumentList ('"' + $Launcher + '"') -WorkingDirectory $Root -PassThru
    $null = $proc.Handle                       # keep a handle so the exit code can be read
    if ($proc.WaitForExit(5000) -and $proc.ExitCode -ne 0) {
        $crash = Join-Path $Runtime 'launcher.crash.log'
        $detail = ''
        if (Test-Path -LiteralPath $crash) { $detail = ((Get-Content -LiteralPath $crash -Tail 6 -Encoding UTF8) -join [Environment]::NewLine) }
        throw ("The launcher stopped at once (exit code $($proc.ExitCode))." + [Environment]::NewLine + $detail)
    }
    Write-Log 'launcher started'
} catch {
    $message = $_.Exception.Message
    Write-Log "ERROR: $message"
    Show-Error ("The app could not start." + [Environment]::NewLine + [Environment]::NewLine + $message +
        [Environment]::NewLine + [Environment]::NewLine + "Details are kept in:" + [Environment]::NewLine + $Runtime)
    exit 1
}
