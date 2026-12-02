# 来源与完整性（provenance）

本仓库的导出链 / 板端驱动 / 位流复制自参考项目 `D:/Yolo_Red`（骨架计划批准时决定：复制一份再改，原仓库不动）。
改动只发生在 ShootLooker 侧；对应原始设计见 `docs/superpowers/plans/2026-12-02-visible-light-skeleton.md`。

- 来源仓库 HEAD：`a84a0b401e1e2089560e98c22b94dd27d86cae48 2026-12-02 16:17:38 +0800 community: 开源发布准备——LICENSE(MIT) / CONTRIBUTING / CODE_OF_CONDUCT / .github 模板与安全策略 / CITATION.cff / 英文 README；移除非公开文件`
- 复制时间：2026-12-02 23:38:19
- 复制脚本：`tools/fork_baseline.py`（`--check` 可校验下表哈希）
- 回归用例与标注树：`assets/regression/plfull_case`（33 个文件，4131806 字节）；`data/m3fd_person/labels`（4202 个文件，1485874 字节）；`data/visbench52/images`（52 个文件，36571760 字节）；`data/visbench52/vis`（52 个文件，57798683 字节）

## 文件清单

| 目的路径 | 字节 | sha256 | 来源 mtime | 来源 |
|---|---|---|---|---|
| `scripts/plq.py` | 3792 | 1ce6a14a1eb60e217860cf5fba61d68041f8ca83fb8b44ffcc1e4b84d9dde7e5 | 2026-11-30 21:00 | `scripts/plq.py` |
| `scripts/pl_quant_export.py` | 34696 | daedb39ee93fc74b95f28516dd924a3d79b4d04a4f190ab1a4558c22c8c86de2 | 2026-12-02 06:10 | `scripts/pl_quant_export.py` |
| `scripts/pl_int8_sim.py` | 13242 | f464baddbdfe1e14f907be171b1496880f1b7698adde03e39ede3b8214dd8b32 | 2026-12-02 07:05 | `scripts/pl_int8_sim.py` |
| `scripts/gen_board_blob.py` | 5193 | 640a0b2c070bc16cd433d67d712975f5f09492e6f83b033be491f36f07c863f8 | 2026-12-02 06:11 | `scripts/gen_board_blob.py` |
| `scripts/gen_pl_full_case.py` | 1859 | 5932d4b6c66c01349e3962942e5aa19837a1e3e1ada2cd7f1d818fe90d212ef1 | 2026-11-30 21:17 | `scripts/gen_pl_full_case.py` |
| `scripts/gen_engine_vectors.py` | 3786 | 8088ae4f08c93522aefa628425142a198871c7efd232a8be4c02552a53a1b704 | 2026-12-01 14:19 | `scripts/gen_engine_vectors.py` |
| `scripts/check_pl_full.py` | 3040 | 32526e6bb01d4648c33d16e8380572c892c98b460edf4958daacba81d61fc521 | 2026-11-30 21:18 | `scripts/check_pl_full.py` |
| `scripts/check_ort_conv.py` | 4880 | 3e66ab32cccdb4535cf46d9e8756b0b3fa3eb52d28df47d58f44241407748b92 | 2026-12-02 02:39 | `scripts/check_ort_conv.py` |
| `scripts/bit_byteswap.py` | 1197 | 23b0c3b0f998a35fa6d18417bf76794079af86c5ac4fa0ac8b9e0a1df2ee2cfe | 2026-11-30 20:30 | `scripts/bit_byteswap.py` |
| `scripts/decode_ncnn.py` | 3596 | aa1be3b292e83ea67db8765cef04bf48707b2a9aea236957ec845febd9ef9318 | 2026-11-30 15:41 | `scripts/decode_ncnn.py` |
| `scripts/map_eval.py` | 3106 | 0c7956a31f8308ff515f66f21c7db66d2f5a6002b17f4e4a18dda3ecfbf01317 | 2026-11-30 15:41 | `scripts/map_eval.py` |
| `data/m3fd_person.yaml` | 118 | 9ccd9f1d68c0331c56ba4be749967978d28e453ab9e37d569dd2c8d3b29305c9 | 2026-11-30 15:42 | `data/m3fd_person.yaml` |
| `data/visbench52/bench_coco.json` | 158981 | c907bc83dc3acb4f867eb68b4bab2aae07d6228c00d26e6531f07ffc0b9fca9d | 2026-12-02 18:27 | `data/pose_bench/bench_coco.json` |
| `data/visbench52/qc_flags.json` | 7920 | 6b2c63464ad5b92230f4da7d631aa0b2e3a2a6d28f09e31a13ce8032a1f9201e | 2026-12-02 18:27 | `data/pose_bench/qc_flags.json` |
| `data/visbench52/qc_auto_stats.json` | 115 | 2eb2d8c7b2a2c9bdf0b3137e0baf3b917749121aaa266a231cb6c520fe7144d2 | 2026-12-02 18:27 | `data/pose_bench/qc_auto_stats.json` |
| `deploy/zynq/pl_full.h` | 3131 | edaae5a100bf78e06896fb9f32793dcfcfab50a00f03396a064032c7c04b52f8 | 2026-12-02 06:11 | `deploy/zynq/pl_full.h` |
| `deploy/zynq/pl_full.cpp` | 51747 | b4ebd874722ca9aa5e0c1b7093c5ecd1f1d1e98d4ce112bc246ceb4677e52c1d | 2026-12-02 13:33 | `deploy/zynq/pl_full.cpp` |
| `deploy/zynq/decode.h` | 1150 | e8621656df623ec03b7592cfc8ca31c9f1eac0c346d6cb94a02b5cc6eec17418 | 2026-11-30 15:45 | `deploy/zynq/decode.h` |
| `deploy/zynq/decode.cpp` | 3987 | ea1232b130f219f3a18c2be1f5db85ea19c1a662e54139a285c49e160bc45cb4 | 2026-11-30 15:45 | `deploy/zynq/decode.cpp` |
| `deploy/zynq/v4l2_cap.h` | 1464 | 5a67b7ceea39d10db011ff511367686e4c63df998e51c8136b1a108ab75860b2 | 2026-11-30 15:45 | `deploy/zynq/v4l2_cap.h` |
| `deploy/zynq/v4l2_cap.cpp` | 6376 | 61513f3851b621b55f60263e1762f1797626f795dba54bde84d6cb736a0bcf3b | 2026-11-30 17:19 | `deploy/zynq/v4l2_cap.cpp` |
| `deploy/zynq/pl_dma.h` | 2310 | 29332d50a36e258ab7a337931302c263b0328649b78d844e8028417bc0422c2c | 2026-11-30 15:45 | `deploy/zynq/pl_dma.h` |
| `deploy/zynq/pl_dma.cpp` | 1054 | 696f6afa94e124d51aaa32d8c544e46bc6fc13f92095fadf73e3d701f37a591c | 2026-11-30 15:45 | `deploy/zynq/pl_dma.cpp` |
| `deploy/zynq/preproc_stats.h` | 945 | f7cb1deea2383293f677399cf2fcf8d789a5697b3a4789bf2981ec98a05f5e4d | 2026-11-30 15:45 | `deploy/zynq/preproc_stats.h` |
| `deploy/zynq/armv7.toolchain.cmake` | 1441 | efa3cf714eaff8b672fee880eaece0dbad528aafda05fbb9195900436a7c7521 | 2026-11-30 15:45 | `deploy/zynq/armv7.toolchain.cmake` |
| `deploy/zynq/run_native_tests.sh` | 1025 | b595adbe04b7eb654269d908173534c934297783023348b5d482b3a34271857f | 2026-11-30 15:45 | `deploy/zynq/run_native_tests.sh` |
| `deploy/zynq/test_pl_full.cpp` | 2574 | 8d2560fc0f39d20e3e216f3d11e28d62f70250306963cd715087b9ae26794999 | 2026-11-30 21:21 | `deploy/zynq/test_pl_full.cpp` |
| `deploy/zynq/test_pl_full_native.cpp` | 9360 | ede249205d4ff5fa1b76e87fb680d21f688b97d6afa054b28b54808374bb32d1 | 2026-12-02 11:17 | `deploy/zynq/test_pl_full_native.cpp` |
| `deploy/zynq/test_decode_native.cpp` | 1925 | 5273aa8a63aaffb801e8aaa9d19f3d1cf7ff980e042c9cc6d796ea24d127c48f | 2026-11-30 15:45 | `deploy/zynq/test_decode_native.cpp` |
| `deploy/zynq/test_pl_dma_native.cpp` | 4517 | a0ef28e18c1a9830dc0f800f22fe9910b3cde7692f3c0202b49cec1e52ec16ab | 2026-11-30 15:45 | `deploy/zynq/test_pl_dma_native.cpp` |
| `deploy/zynq/test_preproc_stats_native.cpp` | 982 | 2e64a251eeb9e7ce94d3db12721e2be42e1b5e4f2d64ca51adae6197cdb752c1 | 2026-11-30 15:45 | `deploy/zynq/test_preproc_stats_native.cpp` |
| `deploy/zynq/CMakeLists.txt` | 1087 | 2909ef6ccd4028dac42e148170bb05f930232e5e4892b3245fa21e6a15c718a6 | 2026-11-30 21:19 | `deploy/zynq/CMakeLists.txt` |
| `deploy/pl/engine_deploy.sh` | 3261 | 6b3939b544b13831ac2f42ed2a3543cc10d4d2c36acc5663ff41a86838fafe05 | 2026-12-02 02:14 | `deploy/pl/engine_deploy.sh` |
| `deploy/pl/conv_bringup.sh` | 1180 | 6cc77bcd778ce7457b1d4973f557ad6c457281d61e6b989c0561db2825834aee | 2026-12-02 02:14 | `deploy/pl/conv_bringup.sh` |
| `accel/conv_engine.cpp` | 28015 | 901fb5c128d570eecea321de7195e00e771966fa77e3582e90b9a98669f03387 | 2026-12-02 13:46 | `accel/conv_engine.cpp` |
| `accel/pl_requant.h` | 2720 | 19c4519e3ba633aa0b8e66a4e420f4c03b7d85c6f4fc7bd0e48af8cc2163df3d | 2026-12-01 13:46 | `accel/pl_requant.h` |
| `accel/tb_engine.cpp` | 4036 | 755467660701e9b89a01b8afd7c319bebfdea3cd6618a58e87b9f6b70c525c60 | 2026-12-02 06:11 | `accel/tb_engine.cpp` |
| `accel/run_engine.tcl` | 945 | f288ae0cd1eebdb394aa4de16a3a2dae6d4fe41266d2466d43ece8df1abba276 | 2026-11-30 21:34 | `accel/run_engine.tcl` |
| `accel/engine_driver.c` | 5252 | c44ce0d888a2c0f47737cc8ee35a0723691888b85e943ea2976a0ecab1b36fba | 2026-11-30 22:54 | `accel/engine_driver.c` |
| `host/protocol.py` | 5568 | 800f2b4c5d045f47a3ec1b7e67c59dae8cdcce7d332d2430e26ef4e5ee2bb388 | 2026-11-30 15:45 | `host/protocol.py` |
| `host/live_view.py` | 11784 | 05cf8455c36f2cee7b2e56bd49a3f5c0c32514acd7ff5ee8335e5d6a66677d5f | 2026-12-02 15:05 | `host/live_view.py` |
| `assets/bitstream/engine_R125.bit` | 4045678 | 59a7bf27b2e602c8d5815a037f49b9980f5fe5701f2bc49abe34616eb3410439 | 2026-12-02 13:28 | `build/backup_R125/bitR_125.bit` |
| `assets/weights/yolov8n-pose.pt` | 6832633 | c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212 | 2026-12-02 17:00 | `yolov8n-pose.pt` |
| `assets/weights/yolov8x-pose.pt` | 139420105 | 7a9bf952c2fc1c07d4a1da00dbb4cfab5ed71f89cbe8824d51a8f7a61cee5825 | 2026-12-02 17:14 | `yolov8x-pose.pt` |
| `assets/weights/rtmpose_l_coco.pth` | 110914873 | bdacdf0fd7026877d9c4d8823b510057e4e3922271f93041f44322cd03fe094d | 2026-12-02 17:14 | `build/pose/rtmpose_l_coco.pth` |
| `assets/regression/pl_blob.bin` | 4069120 | c89c7ec22b43a83c1b177506fdc8e1c3849acf2a2ecccd4ba85563610780491f | 2026-12-02 10:04 | `build/pl_blob.bin` |
| `assets/regression/pl_ops.bin` | 13756 | b8323a99005a972738d89b0cde7989746c3df24611f905a962bcab21429c7b64 | 2026-12-02 10:04 | `build/pl_ops.bin` |
| `assets/regression/engine_vectors.bin` | 125601040 | 10178303531c2d749425e098cfe3e60cc3e7c874e5a9fb7a71acc0d9456abfac | 2026-12-02 07:05 | `build/engine_vectors.bin` |
| `assets/regression/plfull_case/`（目录树） | 4131806 | （见各文件，33 个） | — | `build/plfull_case` |
| `data/m3fd_person/labels/`（目录树） | 1485874 | （见各文件，4202 个） | — | `data/m3fd_person/labels` |
| `data/visbench52/images/`（目录树） | 36571760 | （见各文件，52 个） | — | `data/pose_bench/images` |
| `data/visbench52/vis/`（目录树） | 57798683 | （见各文件，52 个） | — | `data/pose_bench/vis` |
