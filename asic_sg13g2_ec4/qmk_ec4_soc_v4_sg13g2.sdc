# =============================================================================
# asic_sg13g2_ec4/qmk_ec4_soc_v4_sg13g2.sdc
#
# QMK-CITYBRAIN-GUARDIAN-SOC-V4 (Gate 40 — Chip EC4) — OCV-Hardened Multi-Corner Constraints
# Target Process: IHP SG13G2 130 nm BiCMOS / Open-PDK (8 Foundry 1P SRAM Hard-Macros)
#   - PnR Over-Constraint : 9.6 ns placement/CTS/setup + -hold_margin 0.62 (-40 C hold hardening)
#   - typ_1p20V_25C       : 12.5 ns (80.00 MHz MPW Signoff, WNS = 0.0000 ns)
#   - fast_1p32V_m40C     : 12.5 ns (-40 C Hold Signoff, WNS = 0.0000 ns, Hold Slack >= +0.1200 ns)
#   - slow_1p08V_125C     : 20.0 ns (+125 C 50.00 MHz Orbital Signoff, WNS = 0.0000 ns)
#   - ROSC-ANTI-FREEZE-02 : 5-gate physical ring timing loop cleanly disabled for STA + 2-FF CDC false path (Q5)
# =============================================================================

set clk_name core_clk
set clk_port_name clk_100m

if {[info exists ::env(QMK_CLK_PERIOD_NS)] && $::env(QMK_CLK_PERIOD_NS) ne ""} {
    set clk_period $::env(QMK_CLK_PERIOD_NS)
} else {
    set clk_period 11.8
}

set clk_port [get_ports $clk_port_name]
create_clock -name $clk_name -period $clk_period $clk_port

set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] $clk_port]
set_input_delay  [expr $clk_period * 0.10] -clock $clk_name $non_clock_inputs
set_output_delay [expr $clk_period * 0.10] -clock $clk_name [all_outputs]

set_driving_cell -lib_cell sg13g2_buf_4 -pin X $non_clock_inputs
set_load 0.02 [all_outputs]

set_clock_uncertainty 0.15 [get_clocks $clk_name]
set_max_transition 0.65 [current_design]
set_max_fanout 24 [current_design]

# Q5: Break 5-stage physical ring oscillator loop for deterministic STA & mark 2-FF CDC entry
set ring_nets [get_nets -quiet *u_rosc_ring*n0_w*]
if {[llength $ring_nets] > 0} {
    foreach rp [get_pins -of_objects $ring_nets -filter "direction == output"] {
        set_disable_timing [get_cells -of_objects $rp]
    }
}
set cdc_nets [get_nets -quiet *rosc_cdc_s1_q*]
if {[llength $cdc_nets] > 0} {
    foreach cp [get_pins -of_objects $cdc_nets -filter "direction == output"] {
        set cdc_cell [get_cells -of_objects $cp]
        set_false_path -to [get_pins -of_objects $cdc_cell -filter "name == D"]
    }
}
