set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p dev_artifacts/physics/analysis paper/generated paper/sections
for name in cap_report bridge width_tables endpoint_plot crossing_figure pressure_plot decay_tables manuscript_examples figures threshold_plot
do
    python scripts/analysis/$name.py
done
python dev_artifacts/physics/critical1/report.py > critical.log
sed '1d; s/(N\.2)/(A2)/' critical.log > paper/sections/critical_check.tex
python scripts/analysis/cylinder_table.py > paper/sections/cylinder_data.tex
python dev_artifacts/physics/reflection1/report.py > paper/sections/tower_data.tex
python scripts/analysis/numerical_text.py
sha256sum -c Expected.sha256
python scripts/analysis/audit_data.py
