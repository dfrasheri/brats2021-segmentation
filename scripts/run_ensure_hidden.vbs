' Launched by the scheduled task "BraTS-Study-Ensure" (at logon and every 10 minutes).
' Starts ensure_study.ps1 with a hidden window from the first instant. Running
' powershell.exe directly makes a console flash on screen before -WindowStyle Hidden applies.
Dim fso, sh, ps1
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
ps1 = fso.BuildPath(fso.GetParentFolderName(WScript.ScriptFullName), "ensure_study.ps1")
' 0 = hidden window, True = wait, so the task stays "running" until ensure_study finishes.
sh.Run "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File """ & ps1 & """", 0, True
