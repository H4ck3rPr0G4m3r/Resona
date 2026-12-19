; Only manage environments created by this installer. Users can select a
; custom install directory, including a folder containing a source checkout.
!macro NSIS_HOOK_PREINSTALL
  IfFileExists "$INSTDIR\engine\.resona-install" resona_ready
  IfFileExists "$INSTDIR\engine\*.*" 0 resona_ready
  MessageBox MB_OK|MB_ICONSTOP "This folder already contains an engine. Choose an empty folder for Resona." /SD IDOK
  SetErrorLevel 1
  Abort
  resona_ready:
!macroend

!macro NSIS_HOOK_POSTINSTALL
  SetOutPath "$INSTDIR\engine"
  FileOpen $0 "$INSTDIR\engine\.resona-install" w
  FileClose $0
  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_PYTHON_INSTALL_DIR", t "$INSTDIR\engine\python")'
  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_PROJECT_ENVIRONMENT", t "$INSTDIR\engine\.venv")'

  resona_engine:
  DetailPrint "Installing Python and CUDA PyTorch (about 3 GB on first install)..."
  SetDetailsPrint listonly
  nsExec::ExecToLog '"$INSTDIR\engine\uv.exe" sync --frozen --no-dev --no-install-project --managed-python --python 3.12 --no-config'
  Pop $0
  SetDetailsPrint both
  StrCmp $0 "0" resona_check
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Resona could not install Python and CUDA PyTorch. Check your internet connection and free disk space, then retry." /SD IDCANCEL IDRETRY resona_engine
  SetErrorLevel 1
  Abort

  resona_check:
  DetailPrint "Checking the voice engine..."
  nsExec::ExecToLog '"$INSTDIR\engine\.venv\Scripts\python.exe" -B -c "import torch, resona_engine.worker"'
  Pop $0
  StrCmp $0 "0" resona_assets
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "The voice engine could not start. Check the setup details and make sure the Microsoft Visual C++ x64 Redistributable is installed, then retry." /SD IDCANCEL IDRETRY resona_check
  SetErrorLevel 1
  Abort

  resona_assets:
  DetailPrint "Downloading ContentVec and RMVPE (about 550 MB)..."
  SetDetailsPrint listonly
  nsExec::ExecToLog '"$INSTDIR\engine\.venv\Scripts\python.exe" -B -m resona_engine.cli assets fetch'
  Pop $0
  SetDetailsPrint both
  StrCmp $0 "0" resona_done
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Resona could not prepare the voice processing models. Check your connection to huggingface.co, then retry." /SD IDCANCEL IDRETRY resona_assets
  SetErrorLevel 1
  Abort
  resona_done:
  ; NSIS GetSize opens every file in PyTorch. Read only metadata instead.
  DetailPrint "Finishing setup..."
  nsExec::ExecToStack `"$INSTDIR\engine\.venv\Scripts\python.exe" -B -c "from pathlib import Path; print(sum(f.stat().st_size for root in (Path('.venv'), Path('python')) for f in root.rglob('*') if f.is_file()) // 1024)"`
  Pop $0
  Pop $1
  ${If} $0 == "0"
    IntOp $1 $1 + ${ESTIMATEDSIZE}
    WriteRegDWORD SHCTX "${UNINSTKEY}" "EstimatedSize" "$1"
  ${EndIf}
  SetOutPath "$INSTDIR"
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  ; Tauri's own running-app check comes after this hook.
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  IfFileExists "$INSTDIR\engine\.resona-install" 0 resona_cleanup_done
  RMDir /r "$INSTDIR\engine\.venv"
  RMDir /r "$INSTDIR\engine\python"
  RMDir /r "$INSTDIR\engine\resona_engine\__pycache__"
  RMDir /r "$INSTDIR\engine\resona_engine\backends\__pycache__"
  RMDir /r "$INSTDIR\engine\resona_engine\ipc\__pycache__"
  RMDir /r "$INSTDIR\engine\resona_engine\pipeline\__pycache__"
  RMDir /r "$INSTDIR\engine\resona_engine\rvc\__pycache__"
  Delete "$INSTDIR\engine\.resona-install"
  resona_cleanup_done:
!macroend
