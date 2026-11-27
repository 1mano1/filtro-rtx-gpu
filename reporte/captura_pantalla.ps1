# Trae al frente la ventana de Chrome con el notebook y guarda una captura de toda la pantalla.
# Uso: powershell -File captura_pantalla.ps1 <ruta_salida.png>
param([string]$salida, [string]$titulo, [string]$teclas = "", [switch]$ventana, [switch]$cliente)
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public class W {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr h, int a, out RECT r, int s);
  public struct RECT { public int L, T, R, B; }
  public struct PT { public int X, Y; }
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h, ref PT p);
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr l);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, System.Text.StringBuilder s, int n);
  public static IntPtr Buscar(string t) {
    IntPtr r = IntPtr.Zero;
    EnumWindows((h, l) => { var sb = new System.Text.StringBuilder(512); GetWindowText(h, sb, 512);
      if (IsWindowVisible(h) && sb.ToString().Contains(t)) { r = h; return false; } return true; }, IntPtr.Zero);
    return r;
  }
}
"@
[W]::SetProcessDPIAware() | Out-Null
$chrome = [pscustomobject]@{ MainWindowHandle = [W]::Buscar($titulo) }
if ($chrome.MainWindowHandle -eq [IntPtr]::Zero) { throw "No encontré la ventana $titulo" }
if (-not ($ventana -or $cliente)) { [W]::ShowWindow($chrome.MainWindowHandle, 3) | Out-Null }   # 3 = maximizar
# Windows bloquea SetForegroundWindow si no hubo input reciente; un Alt simulado lo destraba
[System.Windows.Forms.SendKeys]::SendWait("%")
[W]::SetForegroundWindow($chrome.MainWindowHandle) | Out-Null
Start-Sleep -Milliseconds 900
if ($teclas) { [System.Windows.Forms.SendKeys]::SendWait($teclas); Start-Sleep -Milliseconds 2500 }
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
if ($cliente) { $r = New-Object W+RECT; [W]::GetClientRect($chrome.MainWindowHandle, [ref]$r) | Out-Null; $o = New-Object W+PT; [W]::ClientToScreen($chrome.MainWindowHandle, [ref]$o) | Out-Null; $b = New-Object System.Drawing.Rectangle $o.X, $o.Y, $r.R, $r.B }
elseif ($ventana) { $r = New-Object W+RECT; [W]::DwmGetWindowAttribute($chrome.MainWindowHandle, 9, [ref]$r, 16) | Out-Null; $b = New-Object System.Drawing.Rectangle $r.L, $r.T, ($r.R - $r.L), ($r.B - $r.T) }
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$bmp.Save($salida, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Output "ok $salida $($b.Width)x$($b.Height)"
