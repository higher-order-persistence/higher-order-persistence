$ErrorActionPreference = "Stop"

$ROOT = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ROOT

Write-Host "Running from repository root."

Write-Host "`n[1/5] Building aggregation_scaling"
cmake -S src\cpp\aggregation_scaling -B src\cpp\aggregation_scaling\build -DCMAKE_BUILD_TYPE=Release
cmake --build src\cpp\aggregation_scaling\build --config Release

Write-Host "`n[2/5] Building aggregation_speedup"
cmake -S src\cpp\aggregation_speedup -B src\cpp\aggregation_speedup\build -DCMAKE_BUILD_TYPE=Release
cmake --build src\cpp\aggregation_speedup\build --config Release

Write-Host "`n[3/5] Building GCN_diagram"
cmake -S src\cpp\GCN_diagram -B src\cpp\GCN_diagram\build -DCMAKE_BUILD_TYPE=Release
cmake --build src\cpp\GCN_diagram\build --config Release

Write-Host "`n[4/5] Running MUTAG GCN parameter-graph experiment"
python src\python\train_gcn_mutag.py --mutag-root data\MUTAG --output-root results\raw\MUTAG_GCN_parameter_graph --force

Write-Host "`n[5/5] Running C++ experiments"
.\src\cpp\aggregation_scaling\build\Release\run_random_graphs.exe --root . --force
.\src\cpp\aggregation_scaling\build\Release\run_runtime_figure.exe --root . --force
.\src\cpp\aggregation_speedup\build\Release\run_random_graphs.exe --root . --force
.\src\cpp\GCN_diagram\build\Release\run_GCN_diagram.exe --root . --force

Write-Host "`nDone. Outputs written under results\raw and results\figures."