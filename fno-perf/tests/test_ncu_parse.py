"""ncu raw-page CSV parsing: unitless counters with thousands separators (bug found 2026-12-07)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fnoperf.collect import ncu_raw_rows  # noqa: E402

CSV = '''"ID","Kernel Name","Grid Size","dram__bytes_read.sum","sm__ops_path_tensor_src_tf32_dst_fp32.sum","sm__inst_executed_pipe_tensor_op_hmma.sum"
"","","","byte","","inst"
"0","void foo<int, float>(T1, T2)","(4, 1, 1)","1,024","1,073,741,824","524,288"
"1","bar","(1, 1, 1)","0","n/a","0"
'''


def test_unitless_counters_parse(tmp_path):
    p = tmp_path / "raw.csv"
    p.write_text(CSV, encoding="utf-8")
    r0, r1 = ncu_raw_rows(p)
    assert r0["sm__ops_path_tensor_src_tf32_dst_fp32.sum"] == 1073741824.0
    assert r0["sm__inst_executed_pipe_tensor_op_hmma.sum"] == 524288.0
    assert r0["dram__bytes_read.sum"] == 1024.0
    assert r0["Kernel Name"] == "void foo<int, float>(T1, T2)"   # text keeps its commas
    assert r0["Grid Size"] == "(4, 1, 1)"
    assert r1["sm__ops_path_tensor_src_tf32_dst_fp32.sum"] is None
