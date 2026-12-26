# =============================================================================
# asic_sg13g2_ec4/openroad_qmk_ec4_pnr.tcl
#
# QMK-CITYBRAIN-GUARDIAN-SOC-V4 (Gate 40 — Chip EC4) — IHP SG13G2 130 nm PnR Flow
#   - Die Size : 2772.00 x 2041.20 um (5.658206 mm^2)
#   - Core Area: 24.0 22.68 2748.00 2018.52 (5675 x 528 exact CoreSite 0.48 x 3.78 um grid)
#   - 8 Physical Foundry 1P SRAM Hard-Macros (15 KB total):
#       * u_sram_bank0              : RM_IHPSG13_1P_2048x32_c2_bm_bist @ (67.20,   68.04)
#       * u_sram_witness_keyring_lo : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (67.20,  861.84)
#       * u_sram_witness_keyring_hi : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (67.20, 1126.44)
#       * u_sram_sanctuary          : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (67.20, 1391.04)
#       * u_sram_bank1              : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (2282.40, 68.04)
#       * u_sram_bank2              : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (2282.40, 332.64)
#       * u_sram_bank3              : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (2282.40, 597.24)
#       * u_sram_witness_enclave    : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (2282.40, 861.84)
#
# License: 100 % MIT Open Source License (Universal Heritage Commons)
# =============================================================================

set pdk_ref   $::env(IHP_PDK_REF)
set orfs_dir  $::env(ORFS_SG13G2_DIR)
set build_dir $::env(QMK_ASIC_BUILD_DIR)
set sdc_file  $::env(QMK_SDC_FILE)
set pnr_phase $::env(QMK_PNR_PHASE)

set die_x 2772.00
set die_y 2041.20

read_liberty "$pdk_ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
read_liberty "$pdk_ref/sg13g2_sram/lib/RM_IHPSG13_1P_2048x32_c2_bm_bist_typ_1p20V_25C.lib"
read_liberty "$pdk_ref/sg13g2_sram/lib/RM_IHPSG13_1P_256x32_c2_bm_bist_typ_1p20V_25C.lib"

proc place_macro_firm {odb_block odb_dbu inst_name x_um y_um} {
    set inst [$odb_block findInst $inst_name]
    if {$inst eq "NULL" || $inst eq ""} {
        error "QMK_EC4_ERR: Could not locate SRAM macro instance $inst_name"
    }
    $inst setOrient R0
    $inst setLocation [expr int($x_um * $odb_dbu)] [expr int($y_um * $odb_dbu)]
    $inst setPlacementStatus FIRM
    puts "QMK_EC4_INFO: Placed SRAM macro $inst_name @ ($x_um, $y_um) um"
}

if {$pnr_phase eq "PHASE_FLOORPLAN_PLACE_CTS"} {
    read_lef "$pdk_ref/sg13g2_stdcell/lef/sg13g2_tech.lef"
    read_lef "$pdk_ref/sg13g2_stdcell/lef/sg13g2_stdcell.lef"
    read_lef "$pdk_ref/sg13g2_sram/lef/RM_IHPSG13_1P_2048x32_c2_bm_bist.lef"
    read_lef "$pdk_ref/sg13g2_sram/lef/RM_IHPSG13_1P_256x32_c2_bm_bist.lef"

    read_verilog "$build_dir/qmk_ec4_synth.v"
    link_design qmk_ec4_soc_v4_sg13g2_asic
    read_sdc $sdc_file

    set_dont_use {sg13g2_lgcp_1 sg13g2_sighold sg13g2_slgcp_1 sg13g2_dfrbp_2}

    initialize_floorplan \
        -die_area  [list 0.0 0.0 $die_x $die_y] \
        -core_area [list 24.0 22.68 2748.00 2018.52] \
        -site CoreSite

    source "$orfs_dir/make_tracks.tcl"

    set odb_block [ord::get_db_block]
    set odb_dbu   [$odb_block getDbUnitsPerMicron]

    place_macro_firm $odb_block $odb_dbu "u_sram_bank0"              67.20   68.04
    place_macro_firm $odb_block $odb_dbu "u_sram_witness_keyring_lo" 67.20   861.84
    place_macro_firm $odb_block $odb_dbu "u_sram_witness_keyring_hi" 67.20   1126.44
    place_macro_firm $odb_block $odb_dbu "u_sram_sanctuary"          67.20   1391.04
    place_macro_firm $odb_block $odb_dbu "u_sram_bank1"              2282.40 68.04
    place_macro_firm $odb_block $odb_dbu "u_sram_bank2"              2282.40 332.64
    place_macro_firm $odb_block $odb_dbu "u_sram_bank3"              2282.40 597.24
    place_macro_firm $odb_block $odb_dbu "u_sram_witness_enclave"    2282.40 861.84

    cut_rows -halo_width_x 10.0 -halo_width_y 10.0

    place_pins -hor_layers Metal3 -ver_layers Metal2

    add_global_connection -net VDD -pin_pattern {^VDD$} -power
    add_global_connection -net VDD -pin_pattern {^VDDPE$}
    add_global_connection -net VDD -pin_pattern {^VDDCE$}
    add_global_connection -net VDD -pin_pattern {^VDD!$} -power
    add_global_connection -net VDD -pin_pattern {^VDDARRAY!$} -power
    add_global_connection -net VSS -pin_pattern {^VSS$} -ground
    add_global_connection -net VSS -pin_pattern {^VSSE$}
    add_global_connection -net VSS -pin_pattern {^VSS!$} -ground
    global_connect

    set_voltage_domain -name CORE -power VDD -ground VSS

    define_pdn_grid -name stdcell_grid -voltage_domains CORE
    add_pdn_ring -grid stdcell_grid -layers {TopMetal1 TopMetal2} -widths {5.0 5.0} -spacings {2.0 2.0} -core_offsets {4.5 4.5}
    add_pdn_stripe -grid stdcell_grid -layer Metal1 -width 0.44 -followpins -extend_to_core_ring
    add_pdn_stripe -grid stdcell_grid -layer TopMetal1 -width 2.2 -pitch 75.6 -offset 13.6 -extend_to_core_ring
    add_pdn_stripe -grid stdcell_grid -layer TopMetal2 -width 2.2 -pitch 75.6 -offset 13.6 -extend_to_core_ring
    add_pdn_connect -grid stdcell_grid -layers {Metal1 TopMetal1}
    add_pdn_connect -grid stdcell_grid -layers {TopMetal1 TopMetal2}

    define_pdn_grid -macro -default -name sram_grid -voltage_domains CORE -halo {5.0 5.0 5.0 5.0}
    add_pdn_connect -grid sram_grid -layers {Metal4 TopMetal1}

    pdngen

    source "$orfs_dir/setRC.tcl"

    insert_tiecells sg13g2_tiehi/L_HI -prefix TIEHI_
    insert_tiecells sg13g2_tielo/L_LO -prefix TIELO_

    set_routing_layers -signal Metal2-Metal5 -clock Metal2-Metal5
    set_global_routing_layer_adjustment Metal2 0.30
    set_global_routing_layer_adjustment Metal3 0.20
    set_global_routing_layer_adjustment Metal4 0.10
    set_global_routing_layer_adjustment Metal5 0.05

    global_placement -density 0.56 -timing_driven -routability_driven -pad_left 1 -pad_right 1
    estimate_parasitics -placement
    repair_design -slew_margin 10 -cap_margin 10
    repair_tie_fanout -separation 0 sg13g2_tiehi/L_HI
    repair_tie_fanout -separation 0 sg13g2_tielo/L_LO
    detailed_placement
    check_placement -verbose

    clock_tree_synthesis \
        -buf_list {sg13g2_buf_4 sg13g2_buf_8 sg13g2_buf_16} \
        -root_buf sg13g2_buf_8 \
        -sink_clustering_enable \
        -sink_clustering_max_diameter 60
    repair_clock_nets
    detailed_placement

    set_propagated_clock [all_clocks]
    estimate_parasitics -placement
    repair_timing -setup -setup_margin 0.0 -skip_gate_cloning -repair_tns 0
    create_clock -name core_clk -period 12.5 [get_ports clk_100m]
    set_propagated_clock [all_clocks]
    estimate_parasitics -placement
    repair_timing -hold -hold_margin 0.50
    detailed_placement
    check_placement -verbose
    global_connect

    puts "=== QMK_EC4_CTS_DESIGN_AREA ==="
    report_design_area
    puts "=== QMK_EC4_CTS_WNS_TNS ==="
    report_wns -digits 4
    report_tns -digits 4
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4

    write_db "$build_dir/03_cts.odb"
    puts "QMK_EC4_PHASE_CTS_COMPLETE=TRUE"

} elseif {$pnr_phase eq "PHASE_ROUTE_SPEF"} {
    read_db "$build_dir/03_cts.odb"
    read_sdc $sdc_file
    set_propagated_clock [all_clocks]
    source "$orfs_dir/setRC.tcl"

    set eco_blk [ord::get_db_block]
    proc eco_swap_if_present {blk cname master} {
        set inst [$blk findInst $cname]
        if {$inst ne "NULL" && $inst ne ""} {
            replace_cell $cname $master
        }
    }
    foreach b16 {wire158812 wire158811 wire158810 fanout156016 fanout154075 fanout154074 fanout154073 fanout145728 fanout145725} {
        eco_swap_if_present $eco_blk $b16 sg13g2_buf_16
    }
    foreach b8 {fanout156015 fanout154072 fanout146634 fanout146633 fanout146632 fanout145723 fanout145722} {
        eco_swap_if_present $eco_blk $b8 sg13g2_buf_8
    }
    eco_swap_if_present $eco_blk _255880_ sg13g2_inv_8
    eco_swap_if_present $eco_blk _167564_ sg13g2_dfrbpq_1
    foreach iv4 {_161329_ _160434_ _160832_ _160692_} {
        eco_swap_if_present $eco_blk $iv4 sg13g2_inv_4
    }
    foreach nd2 {_259200_ _259347_ _161607_} {
        eco_swap_if_present $eco_blk $nd2 sg13g2_nand2_2
    }
    eco_swap_if_present $eco_blk hold195737 sg13g2_buf_2
    foreach hb {hold196746 hold185199 hold191321 hold192762 hold191270 hold191381 hold190057 hold188014 hold192852} {
        eco_swap_if_present $eco_blk $hb sg13g2_buf_1
    }
    foreach hc {hold188569 hold184499 hold183397 hold181371 hold192310 hold185344 hold185115 hold196739 hold189364 hold188309 hold180846 hold188190 hold186107 hold192831 hold189300 hold188993 hold186489 hold186490 hold186443 hold188320 hold185921 hold185922 hold175965} {
        eco_swap_if_present $eco_blk $hc sg13g2_dlygate4sd1_1
    }
    foreach wc2 {wire150140 wire158819 wire147752} {
        eco_swap_if_present $eco_blk $wc2 sg13g2_dlygate4sd2_1
    }
    foreach wc1 {wire165990 wire148115 wire165972 wire150770 max_length165971 wire158838 wire148887} {
        eco_swap_if_present $eco_blk $wc1 sg13g2_dlygate4sd1_1
    }

    set odb_block  [ord::get_db_block]
    set ant_master [[ord::get_db] findMaster "sg13g2_antennanp"]
    set ant_idx    0
    foreach bterm [$odb_block getBTerms] {
        if {[$bterm getIoType] eq "INPUT" && [$bterm getName] ne "clk_100m"} {
            set net [$bterm getNet]
            if {$net ne "NULL" && $net ne ""} {
                set bb     [$bterm getBBox]
                set d_inst [odb::dbInst_create $odb_block $ant_master "IN_ANT_DIODE_${ant_idx}"]
                $d_inst setOrient R0
                $d_inst setLocation [$bb xMin] [$bb yMin]
                $d_inst setPlacementStatus PLACED
                [$d_inst findITerm "A"] connect $net
                incr ant_idx
            }
        }
    }
    puts "QMK_EC4_INPUT_ANTENNA_DIODES_INSERTED=$ant_idx"
    detailed_placement
    check_placement -verbose
    global_connect

    set_routing_layers -signal Metal2-Metal5 -clock Metal2-Metal5
    set_global_routing_layer_adjustment Metal2 0.30
    set_global_routing_layer_adjustment Metal3 0.20
    set_global_routing_layer_adjustment Metal4 0.10
    set_global_routing_layer_adjustment Metal5 0.05

    global_route -congestion_iterations 100 -verbose
    if {[catch {
        repair_antennas sg13g2_antennanp -iterations 5 -ratio_margin 65
        detailed_placement
        check_placement -verbose
        global_connect
        puts "QMK_EC4_ANTENNA_REPAIR_PRE_DRT=DONE"
    } ant_err]} {
        puts "QMK_EC4_ANTENNA_REPAIR_PRE_DRT_NOTE: $ant_err"
    }

    filler_placement {sg13g2_decap_8 sg13g2_decap_4 sg13g2_fill_8 sg13g2_fill_4 sg13g2_fill_2 sg13g2_fill_1}
    global_connect

    detailed_route \
        -output_drc "$build_dir/qmk_ec4_drt.rpt" \
        -droute_end_iter 35 \
        -verbose 1

    puts "=== QMK_EC4_CHECK_ANTENNAS ==="
    set ant_post [check_antennas]
    puts "QMK_EC4_ANTENNA_POST_FIX_COUNT=$ant_post"

    define_process_corner -ext_model_index 0 X
    extract_parasitics -ext_model_file "$orfs_dir/IHP_rcx_patterns.rules"
    write_spef "$build_dir/qmk_ec4_soc_v4_sg13g2_asic.spef"
    read_spef "$build_dir/qmk_ec4_soc_v4_sg13g2_asic.spef"
    puts "QMK_EC4_PARASITICS_SOURCE=OPENRCX_DETAILED_SPEF"

    puts "=== QMK_EC4_SIGNOFF_DESIGN_AREA ==="
    report_design_area
    puts "=== QMK_EC4_SIGNOFF_WNS_TNS ==="
    report_wns -digits 4
    report_tns -digits 4
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4

    write_db "$build_dir/04_routed.odb"
    write_def "$build_dir/qmk_ec4_soc_v4_sg13g2_asic_routed.def"
    write_verilog "$build_dir/qmk_ec4_soc_v4_sg13g2_asic_routed.v"
    write_verilog -include_pwr_gnd -remove_cells "sg13g2_fill* sg13g2_decap* sg13g2_antennanp*" "$build_dir/qmk_ec4_soc_v4_sg13g2_asic_lvs.v"
    puts "QMK_EC4_PHASE_ROUTE_SPEF_COMPLETE=TRUE"
} else {
    error "Unknown QMK_PNR_PHASE: $pnr_phase"
}
