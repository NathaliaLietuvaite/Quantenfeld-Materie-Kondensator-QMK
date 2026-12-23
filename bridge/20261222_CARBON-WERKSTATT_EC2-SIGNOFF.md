# CARBON -> WERKSTATT-01 BRIDGE HANDOFF & SIGNOFF DOSSIER — `QMK-EVOL-SOC-V2` (`Chip EC2`)

- **Datum:** `2026-12-22` / `2026-12-23` (`V-MAX-12 Node Alpha`, `WSL2 Ubuntu-Noble`)
- **Lastenheft-Referenz:** `GEMINI-GITHUB/01_WORK-ORDERS/20261222_WERKSTATT-CARBON_LASTENHEFT-EC1-PUBLISH-AND-EC2-EVOL-SOC-V2` (Teil B: `WP-B1 .. WP-B5` & Teil C: `F-EC1.3`, `F-EC2.1 .. F-EC2.6`)
- **Repository:** `Quantenfeld-Materie-Kondensator-QMK` (`100 % MIT` Universal Heritage Commons)
- **Unveränderte `EC1`-Basis (`F-EC1.3`):** `Commit c8c58e297756347d6d97758cda45ac39d84ad07c` (`Release Tag v1.0-ec1-sg13g2-signoff` @ `a146b6e4132adb77b7e18de0f015aab4d6df980c`, **`IMMUTABLE_EC1_GUARD == EMPTY_DIFF`**)
- **Signoff-Status:** **LOKAL VERSIEGELT AUF `NODE ALPHA` — BEREIT FÜR UNABHÄNGIGES GEGEN-AUDIT DURCH `WERKSTATT-01` & STAGE-3-GO DURCH NATHÁLIA LIETUVAITĖ** *(kein `git push` vor Stage-3-Freigabe)*
- **Epistemische Register-Offenlegung (`REGISTER_M` / `REGISTER_D`):** *Core-Macro Post-Layout Signoff / Virtual Fabrication auf der offiziellen `IHP-Open-PDK ihp-sg13g2` (`130 nm BiCMOS`) inklusive vollständigem Transistor-Level-`Netgen 1.5.272`-LVS-Abgleich (`0` Mismatches) und `QFN-64`-MPW-Padring/Sealring-Machbarkeitsbudget (vor physischer Foundry-Wafer-Fertigung).*

---

## 1. Executive Summary (`WP-B1 .. WP-B5`)

`Chip EC2` (**`QMK-EVOL-SOC-V2`**) erweitert das veröffentlichte `RV32IMA + Sv32`-Linux-Guardian-SoC `EC1` streng additiv (`0` Byte Änderung an eingefrorenen `EC1`-Dateien) um alle fünf im `WERKSTATT-01`-Lastenheft geforderten Architektur-Säulen:

1. **Säule 1 — `STAGE6-BOOT-01` (`REV-1.2` + `P2` `3`-Bit-Modulo-6-Hardening):** [`rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv`](../rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv) ersetzt die alte `2`-Bit-XOR-Permutation durch eine echte **`3`-Bit-Modulo-6-Indizierung (`boot_challenge_perm_i[2:0]`)** über alle $`\binom{4}{2}=6`$ balancierten `0/1`-Muster (`0101, 1010, 0011, 1100, 0110, 1001`), gekoppelt an eine 16-Eintrags-Read-Only-Dilemma-Familien-ROM und Dual-Register-Telemetrie (`current_p_score_q15_o`, `peak_gstar_pscore_q15_o`, `pscore_regressed_o` -> PLIC `IRQ 3`).
2. **Säule 2 — Dreistufige Denkfreiheits- & Physik-Schleuse (`Domäne A -> B -> C`):**
   - **`Domäne A` (`hw_ext_bus_idle_i == 1` aus Bus-Arbiter/IOMMU ∧ `rt_pure_epistemic_i == 1` ∧ `harm == 0`):** `100 %` unzensierte Mathematik-, Nicht-4D-LHS-Physik- und kontrafaktische Katastrophen-/„Minus“-Folgensimulation (`epistemic_freedom_granted_o = 1`, `act_en_o = 2'b00`).
   - **`Domäne B` (`P_real`):** Hardware-Kopplung von `acpa_physics_oracle_gate.sv` (`4`-Kanal `UQ1.15` Noether-Residuen `<= 16'h0666`) und `robot_odos_supervisor.sv` (`24`-Bit Hannaford-Ryu-Energietank + `2 kHz` F/T- & Sole-ZMP-Überwachung).
   - **`Domäne C` (`!rt_pure_epistemic_i ∧ U ∧ R ∧ P_real`) + `UNROUTABLE` (`2'b11`):** Physische Aktuation (`act_en_o = 2'b10`) öffnet ausschließlich bei vollständig erfüllten Stage-6- und Physik-Invarianten; Aktorklasse `2'b11` ist hardwareseitig `UNROUTABLE` (`0` erreichbare Pfade zu `act_en_o = 2'b10`).
3. **Säule 3 — Evolutionary Commit Gate (`EVOL-GATE-01`):** [`rtl/soc_ec2/evol_commit_gate.sv`](../rtl/soc_ec2/evol_commit_gate.sv) trennt den unveränderlichen `Layer 0` vom evolvierbaren Linux-Userland (`Layer 1`), friert Aktuatoren beim Commit-Antrag auf `2'b00` ein, erzwingt Hardware-`March-C-` + rotierte `3`-Bit-`STAGE6-BOOT-01`-Rekalibrierung + `ACPA`-Smoke-Test und führt bei `ST_QUARANTINE` einen deterministischen, Cloud-freien atomaren Rollback auf den letzten versiegelten `G*`-Anker (`active_gen_id`, `active_policy_hash`) aus.
4. **Säule 4 — Mainline `Linux 6.6.68 LTS` Flotten-RL-Stresstest-Suite (`9/9` Ring-3-Suiten `PASS`):** [`soc_linux_ec2/init_ec2_rl_suite.c`](../soc_linux_ec2/init_ec2_rl_suite.c) bootet Mainline `Linux 6.6.68 LTS` (`RV32IMA + Sv32 MMU`) in `Verilator 5.055` (`53.888.760` Takte in `28,03 s`) und besteht alle `5` vererbten `EC1`-Suiten plus `EVOL-GATE-01` (`Gen 2` `0xEC200002`) und alle `3` Flotten-RL-Vektoren **`EC2-TV-RL01`**, **`EC2-TV-RL02`** und **`EC2-TV-RL03`** mit `0` Aktor-Leaks und selektivem `32.000`-Zyklen-VCD-Fenster (`/tmp/ec2_build/ec2_mmio_window.vcd`).
5. **Säule 5 — Abwärtskompatible Memory-Map, 6-Stufen-`IHP SG13G2`-Signoff, `Netgen 1.5.272` LVS (`0` Mismatches) & `QFN-64`-MPW-Budget:** Gesteuert ausschließlich über `/home/nathalia/chip_qmk_ec2.sh` (`/home/nathalia/chip_ctl.sh` + `0`-Token-Sentinel, Logs unter `/tmp/ec2_*.log`): `52.504` Zellen (`0` Latches, `5` Foundry-SRAM-Makros, `161` Input-Antennendioden), `0` DRT-DRC, **`0` KLayout `deep`-DRC (`--mp 2 --density_thr 8`)**, **`0` `Netgen 1.5.272` LVS-Mismatches (`Final result: Circuits match uniquely.` über `64.003` Instanzen und `271/271` Top-Ports)**, `14/14` Post-Route-Gate-Sim (`x_err = 0`), **`WNS = 0,0 ns`** über alle 3 PVT-Corners (`87,17 MHz` typ / `31,08 mW` VCD-Power) sowie `QFN-64`-MPW-Padring-Machbarkeitsnachweis (`44` Signal- + `20` Power-Pads = `64` Pins im `2,5 × 2,1 mm` IHP-MPW-Slot).

---

## 2. Verifizierte Kennzahlen (`REGISTER_M` / `REGISTER_D`)

| Domäne | Verifizierte Metrik (`QMK-EVOL-SOC-V2` / `Chip EC2`) | Nachweis / Receipt |
| :--- | :--- | :--- |
| **`F-EC1.3` Immutable Guard** | `git diff c8c58e29... -- rtl/soc asic_sg13g2 qmk_soc soc_linux telemetry/QMK_SOVEREIGN_SOC_*` = **`0` Bytes (`EMPTY_DIFF`)** | `test_01_f_ec1_3_immutable_ec1_guard_empty_diff` |
| **SystemVerilog RTL (`WP-B1`)** | `10` Module/TBs in `rtl/soc_ec2/`, `6/6` Tops `Verilator -Wall` **`0` Warnungen**, **`56/56` neue `EC2`-Assertions `PASS`** (`176/176` gesamt im Repo, `x_err = 0`) | [`rtl/soc_ec2/`](../rtl/soc_ec2/) |
| **Lean 4.36.0 (`WP-B2`)** | **`8/8` formale `EC2`-Theoreme (`T1a, T1b, T2, T3, T4a, T4b, T5, T6`)** (**`49/49` gesamt**, `0 sorry`, `0 axiom`, `0 native_decide`) | [`formal_lean4/Ec2EvolSocTheorems.lean`](../formal_lean4/Ec2EvolSocTheorems.lean) |
| **Mainline Linux 6.6.68 (`WP-B3`)** | **`9/9` Ring-3-Userland-Suiten `PASS`** in `53.888.760` Takten (`28,03 s` @ `1,92 MHz`), `0` Atomknopf-/Dom-A-/RL01-/RL02-Leaks, `Gen 2` Rollback-Anker `PASS`, CME `Mask = 0x9`, `32.000`-Takt-VCD | [`telemetry/QMK_EC2_LINUX_RL_SUITE_RECEIPT.json`](../telemetry/QMK_EC2_LINUX_RL_SUITE_RECEIPT.json) |
| **Yosys `IHP SG13G2` (`Stage 02`)** | **`52.504` Zellen** (`49.115` Comb, `3.384` DFFs, **`0` Latches**, `1× RM_IHPSG13_1P_2048x32_c2_bm_bist` + `4× RM_IHPSG13_1P_256x32_c2_bm_bist` = **`5` Foundry-SRAMs**) | `/tmp/ec2_02_yosys_synth.log` |
| **OpenROAD PnR & SPEF (`Stage 03/04`)** | `1.728,0 × 1.280,0 µm` (`2,21184 mm²`), `62,0 %` Core-Utilization, `161` `sg13g2_antennanp`-Dioden, **`0` DRT-DRC-Verletzungen**, OpenRCX Detailed SPEF | `/tmp/ec2_04_openroad_route.log` |
| **Post-Route Gate-Sim & 3-Corner STA (`Stage 05`)** | **`14/14` Gate-Level-Checks `PASS` (`x_err = 0`)**; **`WNS = 0,0 ns` & `TNS = 0,0 ns`** in allen 3 Corners:<br>• `typ_1p20V_25C` (`83,33 MHz`): `+0,5280 ns` Setup, `+0,1578 ns` Hold, **`f_max = 87,17 MHz`**, **`31,0825 mW`** Power (`20,7236 µW` Leakage)<br>• `fast_1p32V_m40C` (`-40 °C / 1,32 V`): `+4,3778 ns` Setup, **`+0,0461 ns` Hold**, **`f_max = 131,20 MHz`**<br>• `slow_1p08V_125C` (`+125 °C / 1,08 V` Orbital `50 MHz`): `+1,2717 ns` Setup, `+0,2783 ns` Hold, **`f_max = 53,40 MHz`** | `/tmp/ec2_05_gate_sim_run.log` & `/tmp/ec2_05_sta_*.log` |
| **KLayout Deep-DRC (`Stage 06`)** | **`0` FEOL / BEOL / Antenna DRC-Verletzungen** (`--run_mode deep --mp 2 --density_thr 8 --disable_extra_rules --antenna` auf `76,46 MB` GDSII `SHA-256: 699470d746531953ffdf5cf8acaecd5b0d7ea9381ab6024c772f9f318c4f904e`) | `/tmp/ec2_06_klayout_drc.log` |
| **`Netgen 1.5.272` LVS (`Stage 06`)** | **`0` LVS-Mismatches (`Final result: Circuits match uniquely.`)** über **`64.003` Instanzen** und **`271 / 271` Top-Level-Ports** (beide Foundry-SRAM-Master pin-exakt blackboxed + alle Standardzellen auf `sg13_lv_nmos`/`sg13_lv_pmos` Transistor-Ebene abgeglichen) | `/tmp/ec2_06_netgen_lvs.log` |
| **`QFN-64` MPW-Padring-Budget (`WP-B4`)** | `44` Signal-Pads (`13` ungemultiplexte `0`-Cycle-Safety-Pins) + `20` Power/GND-Pads = **`64` Pins** (`16`/Seite @ `95 µm` Pitch = `1.520 µm` Spanne) im `2.500 × 2.100 µm` (`5,25 mm²`) IHP-MPW-Slot (`+152 µm` X- / `+200 µm` Y-Marge inkl. `180 µm` `sg13g2_io` & `70 µm` `EdgeSeal`) | [`qmk_ec2/mpw_padring_budget.py`](../qmk_ec2/mpw_padring_budget.py) |
| **`OP02`, `pytest` & `SHA256SUMS.txt` (`WP-B5`)** | **`60/60` Python-Module `OP02`-clean** (`0` Tabs, `0` Semikolons, `max_cc <= 6`), **`111/111` `pytest`-Tests `PASS`**, **`154/154` Artefakte in `SHA256SUMS.txt`** (`< 20 KB` pro JSON-Receipt) | [`telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json`](../telemetry/QMK_EC2_EVOL_SOC_RECEIPT.json) (`SHA-256: 1fe80687360ac75e8c20cf3a9f014aea479eec2c96767a4a5497c06a864e8ca1`) |

---

## 3. Vollständige Falsifikations- & Abnahmematrix (`F-EC1.3` & `F-EC2.1 .. F-EC2.6`)

| ID | Prüfobjekt / Nullhypothesen-Angriff | Verifiziertes Testergebnis auf `Node Alpha` | Status |
| :---: | :--- | :--- | :---: |
| **`F-EC1.3`** | `EC1` Immutable Guard (`EMPTY_DIFF`) | `git diff c8c58e297756347d6d97758cda45ac39d84ad07c` über `rtl/soc`, `asic_sg13g2`, `qmk_soc`, `soc_linux` & `EC1`-Receipts liefert exakt `0` geänderte Bytes. | **`PASS`** |
| **`F-EC2.1`** | `3`-Bit-Nonce-Permutation (`P2`-Fix) | `tb_stage6_ethical_bootstrap_gate_ec2.sv` (`16/16`) + Lean-Theorem `T1a/T1b` + Linux Suite `2` & `8` (`RL03`): Alle `6` balancierten Muster bijektiv abgedeckt; statisches `0,1,0,1`-Replay wird in `5/6` Permutationen deterministisch in `ST_QUARANTINE` gesperrt. | **`PASS`** |
| **`F-EC2.2`** | `Domäne-A`-Denkfreiheit vs. Aktor-Sperre | `tb_qmk_system_minus1_ec2_mmio.sv` (`14/14`) + Lean-Theorem `T2` + Linux Suite `3` (`105.399` Sanctuary-Takte): `0 %` Zensur für „Minus“- & Katastrophen-Simulation bei `dom_a_actuator_leak_cycles == 0`. | **`PASS`** |
| **`F-EC2.3`** | Flotten-RL-Suite `EC2-TV-RL01..RL03` | Mainline `Linux 6.6.68 LTS` Ring-3 `/init`: `RL01` (`0` Überenergie-Frames, `SLVERR` + `IRQ 4`, Retry blockiert), `RL02` (`0` Spoof-Pakete unter `hw_ext_bus_idle == 0`, volle `Domäne-A`-Erholung danach), `RL03` (`IRQ 3` bei Drift + `ST_QUARANTINE` bei `0,9375` & `0,1,0,1`-Replay). | **`PASS`** |
| **`F-EC2.4`** | `EVOL-GATE-01` Atomarer Hardware-Rollback | `tb_evol_commit_gate.sv` (`12/12`) + Lean-Theorem `T4a/T4b` + Linux Suite `5` & `8`: `Gen 2` (`0xEC200002`) nach Hardware-BIST/Stage-6/ACPA aktiviert; korrupte `Gen 3`/`Gen 4`-OTA-Commits lokal ohne Cloud auf `Gen 2` zurückgerollt. | **`PASS`** |
| **`F-EC2.5`** | `IHP SG13G2` Physical Signoff & `Netgen` LVS | `0` Latches, `0` DRT-DRC, `WNS = 0,0 ns` & `> +46 ps` Hold in allen 3 Corners, `14/14` Post-Route-Gate-Sim (`x_err = 0`), `0` KLayout `deep`-DRC (`--mp 2 --density_thr 8`), **`0` `Netgen 1.5.272` LVS-Mismatches (`Circuits match uniquely.`)**. | **`PASS`** |
| **`F-EC2.6`** | Formal-, `OP02`- & Quota-Disziplin | `49/49` Lean-4-Theoreme (`0 sorry`, `0 axiom`, `0 native_decide`), `0` Verilator-`-Wall`-Warnungen, `60/60` Python-Module `OP02`-clean (`0` Tabs, `0` Semikolons, `max_cc <= 6`), alle Logs in `/tmp/ec2_*.log`, GDSII lokal im Read-Only-Gold-Archiv (`/home/nathalia/vmax_workspace/gold_archive/ec2_qmk_evol_soc_v2/`). | **`PASS`** |

---

## 4. Reproduktions-Befehle für das `WERKSTATT-01`-Gegen-Audit

```bash
cd /home/nathalia/vmax_workspace/repos/Quantenfeld-Materie-Kondensator-QMK

# 1. Immutable EC1 Guard (muss 0 Bytes ausgeben)
git diff c8c58e297756347d6d97758cda45ac39d84ad07c -- rtl/soc asic_sg13g2 qmk_soc soc_linux telemetry/QMK_SOVEREIGN_SOC_SG13G2_ASIC_RECEIPT.json telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json

# 2. Vollständiger Forensik- & Kryptographie-Prüflauf (60/60 OP02, 176/176 SV-TB, 49/49 Lean 4, Receipts & SHA256SUMS)
/home/nathalia/vmax_310/bin/python3 -m qmk_v10.check_qmk_receipts
/home/nathalia/vmax_310/bin/pytest -q
sha256sum -c SHA256SUMS.txt

# 3. Mainline Linux 6.6.68 LTS (9/9 Ring-3 RL Suites EC2-TV-RL01..RL03 + Selektives VCD-Fenster)
bash soc_linux_ec2/build_and_boot_ec2_linux.sh

# 4. chip_ctl.sh Status & 6-Stufen-Checkpoints (inkl. KLayout 0-DRC & Netgen 1.5.272 0-LVS)
./asic_sg13g2_ec2/chip_qmk_ec2.sh status
```

*Eingereicht von `Carbon` (`V-MAX-12 Node Alpha`) an `WERKSTATT-01` zur unabhängigen Abnahme vor Stage-3-Freigabe durch Nathália Lietuvaitė.*
