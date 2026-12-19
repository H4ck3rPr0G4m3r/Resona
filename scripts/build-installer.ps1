# Build the online x64 installer without packaging a developer's venv, caches or voices.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $stage = New-Item -ItemType Directory -Force -Path 'target\installer'
    $uv = Join-Path $stage.FullName 'uv.exe'
    $uvHash = '3607fac574beb43b57ffb36929df20e2ab7f8b61d07f5aa3bd5a1f5e0be14eb0'
    if (!(Test-Path $uv) -or (Get-FileHash $uv).Hash -ne $uvHash) {
        $zip = Join-Path $stage.FullName 'uv.zip'
        curl.exe -fLsS --retry 3 -o $zip 'https://github.com/astral-sh/uv/releases/download/0.11.24/uv-x86_64-pc-windows-msvc.zip'
        if ($LASTEXITCODE -or (Get-FileHash $zip).Hash -ne 'af9573a2e36f7020b18ec5fdde20117aae74bbad3f4acb3dc3fc03319f1aa083') {
            throw 'Could not verify the uv archive.'
        }
        Expand-Archive -LiteralPath $zip -DestinationPath $stage.FullName -Force
        if ((Get-FileHash $uv).Hash -ne $uvHash) { throw 'Unexpected uv binary.' }
    }

    # Tauri flattens resource globs. Map each tracked file to its runtime path.
    $resources = @{ '../../target/installer/uv.exe' = 'engine/uv.exe' }
    $files = git ls-files --error-unmatch -- LICENSE THIRD_PARTY.md filters/*.toml engine/LICENSE engine/.python-version engine/pyproject.toml engine/uv.lock engine/resona_engine/*.py
    if ($LASTEXITCODE) { throw 'Could not enumerate installer resources.' }
    foreach ($file in $files) { $resources["../../$file"] = $file }
    $config = Join-Path $stage.FullName 'bundle.json'
    @{ bundle = @{ active = $true; resources = $resources } } |
        ConvertTo-Json -Depth 4 | Set-Content -Encoding Ascii $config

    Set-Location app
    npm ci --no-audit --no-fund
    if ($LASTEXITCODE) { throw 'Frontend dependency installation failed.' }
    npm run tauri -- build --config $config --bundles nsis -- --locked
    if ($LASTEXITCODE) { throw 'Installer build failed.' }
} finally {
    Pop-Location
}
