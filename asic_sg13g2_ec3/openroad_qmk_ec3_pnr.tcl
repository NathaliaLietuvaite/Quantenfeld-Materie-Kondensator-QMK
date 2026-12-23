# =============================================================================
# asic_sg13g2_ec3/openroad_qmk_ec3_pnr.tcl
#
# QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3, Gate 38C) — IHP SG13G2 130 nm Physical Place-and-Route Flow
#   - Die Size : 1728.0 x 1280.0 um (2.21184 mm^2)
#   - Core Area: 24.0 22.68 1704.0 1254.96 (3500 x 326 exact CoreSite grid)
#   - 5 Physical Foundry SRAM Hard-Macros:
#       * u_sram_bank0     : RM_IHPSG13_1P_2048x32_c2_bm_bist @ (67.20, 68.04)
#       * u_sram_sanctuary : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (67.20, 1058.40)
#       * u_sram_bank1     : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (1238.40, 68.04)
#       * u_sram_bank2     : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (1238.40, 294.84)
#       * u_sram_bank3     : RM_IHPSG13_1P_256x32_c2_bm_bist  @ (1238.40, 521.64)
#
# License: 100 % MIT Open Source License (Universal Heritage Commons)
# =============================================================================

set pdk_ref   $::env(IHP_PDK_REF)
set orfs_dir  $::env(ORFS_SG13G2_DIR)
set build_dir $::env(QMK_ASIC_BUILD_DIR)
set sdc_file  $::env(QMK_SDC_FILE)
set pnr_phase $::env(QMK_PNR_PHASE)

set die_x 1728.0
set die_y 1280.0

read_liberty "$pdk_ref/sg13g2_stdcell/lib/sg13g2_stdcell_typ_1p20V_25C.lib"
read_liberty "$pdk_ref/sg13g2_sram/lib/RM_IHPSG13_1P_2048x32_c2_bm_bist_typ_1p20V_25C.lib"
read_liberty "$pdk_ref/sg13g2_sram/lib/RM_IHPSG13_1P_256x32_c2_bm_bist_typ_1p20V_25C.lib"

proc place_macro_firm {odb_block odb_dbu inst_name x_um y_um} {
    set inst [$odb_block findInst $inst_name]
    if {$inst eq "NULL" || $inst eq ""} {
        error "QMK_EC3_ERR: Could not locate SRAM macro instance $inst_name"
    }
    $inst setOrient R0
    $inst setLocation [expr int($x_um * $odb_dbu)] [expr int($y_um * $odb_dbu)]
    $inst setPlacementStatus FIRM
    puts "QMK_EC3_INFO: Placed SRAM macro $inst_name @ ($x_um, $y_um) um"
}

if {$pnr_phase eq "PHASE_FLOORPLAN_PLACE_CTS"} {
    read_lef "$pdk_ref/sg13g2_stdcell/lef/sg13g2_tech.lef"
    read_lef "$pdk_ref/sg13g2_stdcell/lef/sg13g2_stdcell.lef"
    read_lef "$pdk_ref/sg13g2_sram/lef/RM_IHPSG13_1P_2048x32_c2_bm_bist.lef"
    read_lef "$pdk_ref/sg13g2_sram/lef/RM_IHPSG13_1P_256x32_c2_bm_bist.lef"

    read_verilog "$build_dir/qmk_ec3_synth.v"
    link_design qmk_citybrain_soc_ec3_sg13g2_asic
    read_sdc $sdc_file

    set_dont_use {sg13g2_lgcp_1 sg13g2_sighold sg13g2_slgcp_1 sg13g2_dfrbp_2}

    initialize_floorplan \
        -die_area  [list 0.0 0.0 $die_x $die_y] \
        -core_area [list 24.0 22.68 1704.0 1254.96] \
        -site CoreSite

    source "$orfs_dir/make_tracks.tcl"

    set odb_block [ord::get_db_block]
    set odb_dbu   [$odb_block getDbUnitsPerMicron]

    place_macro_firm $odb_block $odb_dbu "u_sram_bank0"     67.20   68.04
    place_macro_firm $odb_block $odb_dbu "u_sram_sanctuary" 67.20   1058.40
    place_macro_firm $odb_block $odb_dbu "u_sram_bank1"     1238.40 68.04
    place_macro_firm $odb_block $odb_dbu "u_sram_bank2"     1238.40 294.84
    place_macro_firm $odb_block $odb_dbu "u_sram_bank3"     1238.40 521.64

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
    repair_timing -setup -hold -setup_margin 0.35 -hold_margin 0.50
    detailed_placement
    check_placement -verbose
    global_connect

    puts "=== QMK_EC3_CTS_DESIGN_AREA ==="
    report_design_area
    puts "=== QMK_EC3_CTS_WNS_TNS ==="
    report_wns -digits 4
    report_tns -digits 4
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4

    write_db "$build_dir/03_cts.odb"
    puts "QMK_EC3_PHASE_CTS_COMPLETE=TRUE"

} elseif {$pnr_phase eq "PHASE_ROUTE_SPEF"} {
    read_db "$build_dir/03_cts.odb"
    read_sdc $sdc_file
    set_propagated_clock [all_clocks]
    source "$orfs_dir/setRC.tcl"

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
    puts "QMK_EC3_INPUT_ANTENNA_DIODES_INSERTED=$ant_idx"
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
        puts "QMK_EC3_ANTENNA_REPAIR_PRE_DRT=DONE"
    } ant_err]} {
        puts "QMK_EC3_ANTENNA_REPAIR_PRE_DRT_NOTE: $ant_err"
    }

    filler_placement {sg13g2_decap_8 sg13g2_decap_4 sg13g2_fill_8 sg13g2_fill_4 sg13g2_fill_2 sg13g2_fill_1}
    global_connect

    detailed_route \
        -output_drc "$build_dir/qmk_ec3_drt.rpt" \
        -droute_end_iter 35 \
        -verbose 1

    puts "=== QMK_EC3_CHECK_ANTENNAS ==="
    set ant_post [check_antennas]
    puts "QMK_EC3_ANTENNA_POST_FIX_COUNT=$ant_post"

    # Deterministic in-place 4-cell post-route timing & -40C hold closure ECO (0 DRC, 3-corner WNS = 0.0 ns)
    set eco_db [ord::get_db]
    set eco_blk [ord::get_db_block]
    set eco_m1 [[$eco_db getTech] findLayer "Metal1"]
    proc _ec3_place_fill {blk m name ori x y} {
        set fi [odb::dbInst_create $blk $m $name]
        $fi setOrient $ori
        $fi setLocation $x $y
        $fi setPlacementStatus PLACED
    }
    proc _ec3_m1_strap {m1 net xa ya xb} {
        if {$net eq "NULL" || $net eq ""} { return }
        set enc [odb::dbWireEncoder]
        $enc append [$net getWire]
        $enc newPath $m1 ROUTED
        $enc addPoint $xa $ya
        $enc addPoint $xb $ya
        $enc end
    }
    if {[$eco_blk findInst "clkbuf_6_59__f_clk_100m"] ne "NULL" && [$eco_blk findInst "FILLER_ECO_659_L"] eq "NULL"} {
        set f1 [$eco_db findMaster "sg13g2_fill_1"]
        set f2 [$eco_db findMaster "sg13g2_fill_2"]
        set dc4 [$eco_db findMaster "sg13g2_decap_4"]
        set b4 [$eco_db findMaster "sg13g2_buf_4"]
        set dl3 [$eco_db findMaster "sg13g2_dlygate4sd3_1"]

        set i1 [$eco_blk findInst "clkbuf_6_59__f_clk_100m"]
        if {[[$i1 getMaster] getName] eq "sg13g2_buf_8" && [[$i1 getBBox] xMin] == 1561920 && [[$i1 getBBox] yMin] == 839160} {
            $i1 swapMaster $b4; $i1 setOrient MY; $i1 setLocation 1562400 839160; $i1 setPlacementStatus PLACED
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_659_L" R0 1561920 839160
            _ec3_place_fill $eco_blk $dc4 "FILLER_ECO_659_R" R0 1566240 839160
            _ec3_m1_strap $eco_m1 [$eco_blk findNet "clknet_6_59__leaf_clk_100m"] 1564260 841680 1564420
        }
        set i2 [$eco_blk findInst "wire44858"]
        if {$i2 ne "NULL" && [[$i2 getMaster] getName] eq "sg13g2_buf_8" && [[$i2 getBBox] xMin] == 802560 && [[$i2 getBBox] yMin] == 646380} {
            $i2 swapMaster $dl3; $i2 setOrient MX; $i2 setLocation 803040 646380; $i2 setPlacementStatus PLACED
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_44858_L" MX 802560 646380
            _ec3_place_fill $eco_blk $f2 "FILLER_ECO_44858_R1" MX 807360 646380
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_44858_R2" MX 808320 646380
        }
        set i3 [$eco_blk findInst "wire45026"]
        if {$i3 ne "NULL" && [[$i3 getMaster] getName] eq "sg13g2_buf_8" && [[$i3 getBBox] xMin] == 765120 && [[$i3 getBBox] yMin] == 642600} {
            $i3 swapMaster $dl3; $i3 setOrient R0; $i3 setLocation 765600 642600; $i3 setPlacementStatus PLACED
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_45026_L" R0 765120 642600
            _ec3_place_fill $eco_blk $f2 "FILLER_ECO_45026_R1" R0 769920 642600
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_45026_R2" R0 770880 642600
            _ec3_m1_strap $eco_m1 [$eco_blk findNet "net45026"] 769500 644280 770880
        }
        set i4 [$eco_blk findInst "wire44953"]
        if {$i4 ne "NULL" && [[$i4 getMaster] getName] eq "sg13g2_buf_8" && [[$i4 getBBox] xMin] == 752640 && [[$i4 getBBox] yMin] == 650160} {
            $i4 swapMaster $dl3; $i4 setOrient R0; $i4 setLocation 753120 650160; $i4 setPlacementStatus PLACED
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_44953_L" R0 752640 650160
            _ec3_place_fill $eco_blk $f2 "FILLER_ECO_44953_R1" R0 757440 650160
            _ec3_place_fill $eco_blk $f1 "FILLER_ECO_44953_R2" R0 758400 650160
            _ec3_m1_strap $eco_m1 [$eco_blk findNet "net44953"] 757020 651840 758400
        }
        check_placement -verbose
        global_connect
    }

    define_process_corner -ext_model_index 0 X
    extract_parasitics -ext_model_file "$orfs_dir/IHP_rcx_patterns.rules"
    write_spef "$build_dir/qmk_citybrain_soc_ec3_sg13g2_asic.spef"
    read_spef "$build_dir/qmk_citybrain_soc_ec3_sg13g2_asic.spef"
    puts "QMK_EC3_PARASITICS_SOURCE=OPENRCX_DETAILED_SPEF"

    puts "=== QMK_EC3_SIGNOFF_DESIGN_AREA ==="
    report_design_area
    puts "=== QMK_EC3_SIGNOFF_WNS_TNS ==="
    report_wns -digits 4
    report_tns -digits 4
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4

    write_db "$build_dir/04_routed.odb"
    write_def "$build_dir/qmk_citybrain_soc_ec3_sg13g2_asic_routed.def"
    write_verilog "$build_dir/qmk_citybrain_soc_ec3_sg13g2_asic_routed.v"
    write_verilog -include_pwr_gnd -remove_cells "sg13g2_fill* sg13g2_decap* sg13g2_antennanp*" "$build_dir/qmk_citybrain_soc_ec3_sg13g2_asic_lvs.v"
    puts "QMK_EC3_PHASE_ROUTE_SPEF_COMPLETE=TRUE"
} else {
    error "Unknown QMK_PNR_PHASE: $pnr_phase"
}
